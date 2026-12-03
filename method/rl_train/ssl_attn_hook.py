#!/usr/bin/env python3
"""
实时逐-rollout TAD 提取 hook (verl GRPO 自监督 reward 用)。

在 Qwen2.5-VL 文本 decoder 的目标层(L28) self_attn 上挂 forward hook, 捕获该层
post-LN hidden + M-RoPE position_embeddings, 手动重算 q·k 注意力:
    query = 本条 rollout 的 response tokens; key = video tokens
    -> M-RoPE -> GQA repeat -> softmax over video -> 头/response 平均
    -> reshape [T, spatial] sum spatial -> [T] -> 丢首-bin sink -> 归一化 = TAD

数学口径与离线提取(extract_attention_aligned.py)/ tccg(modeling_tccg._compute_tad_from_hidden_states)
完全一致, 已 de-risk 验证(JS(GT,TAD)=0.40 < JS(GT,PTD)=0.59, 见记忆 ssl-realtime-tad-derisk)。

关键: 用 self_attn 级 hook 拿 post-LN hidden, 再 module.q_proj/k_proj 重算 —— 与模型真实
attention 同源; 不依赖 flash 返回 attn weights, 不物化 O(seq^2) 全矩阵(只切 response×video)。
"""
import math
import os

import numpy as np
import torch

DROP_SINK_BINS = 1  # 丢首-bin attention sink 再归一化 (de-risk: JS 0.397->0.366)

_PRIOR = None
_PRIOR_LOADED = False


def _get_prior():
    """懒加载全局位置先验 [GRID](env SSL_ATTN_PRIOR 指向 .npy)。用于 div-debias 去前重偏置。"""
    global _PRIOR, _PRIOR_LOADED
    if not _PRIOR_LOADED:
        _PRIOR_LOADED = True
        p = os.environ.get("SSL_ATTN_PRIOR", "")
        if p and os.path.exists(p):
            try:
                _PRIOR = np.asarray(np.load(p), dtype=np.float64)
                print(f"[SSL-HOOK] loaded attn position prior {p} shape={_PRIOR.shape}", flush=True)
            except Exception as e:
                print(f"[SSL-HOOK] failed to load prior {p}: {e}", flush=True)
    return _PRIOR


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def apply_multimodal_rotary_pos_emb(q, k, cos, sin, mrope_section, unsqueeze_dim=1):
    """与 Qwen2.5-VL 真实 attention 一致的 M-RoPE。cos/sin: [3, bsz, seq, head_dim]。"""
    mrope_section = mrope_section * 2
    cos = torch.cat([m[i % 3] for i, m in enumerate(cos.split(mrope_section, dim=-1))], dim=-1).unsqueeze(unsqueeze_dim)
    sin = torch.cat([m[i % 3] for i, m in enumerate(sin.split(mrope_section, dim=-1))], dim=-1).unsqueeze(unsqueeze_dim)
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


def get_text_layers(model):
    """定位文本 decoder layers, 兼容 transformers 新旧结构 (model.language_model.layers / model.layers)。"""
    m = getattr(model, "model", model)
    if hasattr(m, "language_model") and hasattr(m.language_model, "layers"):
        return m.language_model.layers
    if hasattr(m, "layers"):
        return m.layers
    # 再往里一层 (e.g. Qwen2_5_VLForConditionalGeneration.model.model)
    if hasattr(m, "model"):
        return get_text_layers(m)
    raise RuntimeError("Cannot locate text decoder layers")


class SSLTADHook:
    """挂在单个目标层 self_attn 上, 捕获 (query_positions -> key_positions) 的头平均注意力。

    只在 enabled=True 的手工前向期间工作 (避免 generate/其他前向误触发)。
    每次前向前设好 query_positions / key_positions, 前向后从 .attn 取 [n_query, n_key]。
    """

    def __init__(self, num_heads, num_kv_heads, head_dim, mrope_section):
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.mrope_section = list(mrope_section)
        self.query_positions = None   # LongTensor / list[int]
        self.key_positions = None     # LongTensor / list[int]
        self.attn = None              # [n_query, n_key] fp32 cpu, 头平均后
        self.enabled = False
        self._handle = None

    def _fn(self, module, args, kwargs, output):
        if not self.enabled or self.key_positions is None or self.query_positions is None:
            return
        hidden = kwargs.get("hidden_states", args[0] if args else None)
        pos_emb = kwargs.get("position_embeddings")
        if hidden is None or pos_emb is None or hidden.shape[1] <= 1:
            if hidden is not None:
                print(f"[SSL-HOOK] skipped: hidden.shape={hidden.shape} pos_emb={'yes' if pos_emb is not None else 'None'}", flush=True)
            else:
                print(f"[SSL-HOOK] skipped: hidden=None, args_len={len(args)}, kwargs_keys={list(kwargs.keys())}", flush=True)
            return
        bsz, seq_len, _ = hidden.shape
        cos, sin = pos_emb
        # post-LN hidden -> q/k (与模型真实 attention 同源)
        q = module.q_proj(hidden).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = module.k_proj(hidden).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q, k = apply_multimodal_rotary_pos_emb(q, k, cos, sin, self.mrope_section)
        qs = q[:, :, self.query_positions, :]        # [1, H, nq, d]
        ks = k[:, :, self.key_positions, :]          # [1, Hkv, nk, d]
        if self.num_kv_heads != self.num_heads:
            ks = ks.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1)
        scores = torch.matmul(qs, ks.transpose(-2, -1)) / math.sqrt(self.head_dim)  # [1,H,nq,nk]
        attn = torch.softmax(scores, dim=-1)[0].mean(0)  # 头平均 -> [nq, nk]
        self.attn = attn.float().cpu().numpy()

    def register(self, layer):
        self._handle = layer.self_attn.register_forward_hook(self._fn, with_kwargs=True)
        return self

    def remove(self):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


def _apply_prior(a, prior):
    """把 [T] 注意力除以位置先验(先验按归一化位置插值到 T), 再归一化前的除法。"""
    T = len(a); G = len(prior)
    pos = (np.arange(T) + 0.5) / T
    pri = np.interp(pos, (np.arange(G) + 0.5) / G, prior)
    pri = pri / (pri.sum() + 1e-12) * (a.sum() + 1e-12)
    return a / (pri + 1e-6)


def attn_to_tad(attn_qk, T, spatial, drop_sink=DROP_SINK_BINS, prior_grid="env"):
    """[nq, n_vid] -> 对 query 平均 -> [T] 去 sink 归一化。
    prior_grid: "env"=用 SSL_ATTN_PRIOR 固定先验; None=不去偏(原始); np数组=用该先验(实时)。"""
    row = np.asarray(attn_qk, dtype=np.float64)
    if row.ndim == 2:
        row = row.mean(0)                       # response-mean
    a = row.reshape(T, spatial).sum(-1)         # 空间聚合 -> [T]
    if drop_sink > 0 and T > drop_sink:
        a = a.copy()
        a[:drop_sink] = 0.0
    # div-debias: 除以位置先验(去"看开头"的前重偏置), 让注意力峰随内容移动
    p = _get_prior() if (isinstance(prior_grid, str) and prior_grid == "env") else prior_grid
    if p is not None and not isinstance(p, str):
        p = np.asarray(p, dtype=np.float64)
        if p.size >= 2 and T >= 2:
            a = _apply_prior(a, p)
    s = a.sum()
    return a / s if s > 0 else np.ones(T) / T


def raw_profile_grid(attn_qk, T, spatial, G=40, drop_sink=DROP_SINK_BINS):
    """原始 TAD(仅去 bin0, 不去偏)归一化后重采样到 G 格, 供实时先验估计。"""
    row = np.asarray(attn_qk, dtype=np.float64)
    if row.ndim == 2:
        row = row.mean(0)
    a = row.reshape(T, spatial).sum(-1)
    if drop_sink > 0 and T > drop_sink:
        a = a.copy(); a[:drop_sink] = 0.0
    s = a.sum(); a = a / s if s > 0 else np.ones(T) / T
    idx = np.floor(np.linspace(0, T - 1e-9, G)).astype(int)
    return a[idx]


if __name__ == "__main__":
    # 自检: 与存档 .pt 的 last-token TAD 口径对齐 (用一个已有样本)
    import json
    from pathlib import Path
    PROJ = Path(__file__).resolve().parent.parent.parent
    rows = [json.loads(l) for l in open(PROJ / "<TRAINSET_DIR>/charades_ssl_iou0to0.5.jsonl")]
    r = rows[0]
    T = r["video_grid_thw"][0]
    d = torch.load(r["pt_file"], map_location="cpu")
    li = d["layers"].index(28)
    n = d["attn_lasttoken_to_video"].shape[-1]
    sp = n // T
    row = d["attn_lasttoken_to_video"][li].float().mean(0)[0].numpy()  # [n]
    tad = attn_to_tad(row, T, sp, drop_sink=0)
    print(f"self-check {r['sample_id']}: T={T} sp={sp} tad.sum={tad.sum():.4f} argmax={tad.argmax()} "
          f"(sum≈1 且 argmax 合理 => reshape/归一化正确)")
    tad_ns = attn_to_tad(row, T, sp, drop_sink=1)
    print(f"  no-sink argmax={tad_ns.argmax()} bin0={tad_ns[0]:.4f} (应为0)")
