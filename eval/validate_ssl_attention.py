#!/usr/bin/env python3
"""
De-risk 验证: 实时 TAD 方案的效度前提检查。

问题: 逐-rollout reward 要用「本条 rollout 的 response tokens 对 video 的 L28 注意力」当 TAD。
      本脚本验证 base 模型这个注意力是否真的携带时序定位信号(峰值对齐 GT 窗口),
      并对比三种取法, 决定用 response-mean 还是 last-response-token。

对每个样本:
  1. 走 verl 完全相同的解码/processor 路径(qwen_vl_utils + sdpa)
  2. greedy generate 出 [s,e]
  3. 用 prompt+response 全序列做一次前向, L28 hook 抓
       (a) 最后一个 prompt token  (b) 各 response token  (c) response 平均   对 video 的注意力
  4. 每种 reshape [T,sp] sum sp -> [T] 归一化 = TAD
  5. 与 GT 高斯、与 PTD(解析出的[s,e]高斯) 比, 算 JS; 看 argmax bin 是否落在 GT 窗口内

用法:
  CUDA_VISIBLE_DEVICES=0 python validate_ssl_attention.py
输出: <OUT_DIR>/validate_ssl_attn/{summary.txt, tad_curves.png}
"""
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_DIR / "scripts" / "train"))
from reward_ssl_js import _gaussian, _js, _extract_time_span, _iou  # noqa: E402

VIDEO_KW = dict(fps=2.0, max_frames=120, max_pixels=50176, min_pixels=3136)
BEST_LAYER = 28
IM_END = 151645  # <|im_end|>
SAMPLE_IDS = ["DUZDL_2477", "HBL9L_3212", "XRG9K_1875", "XRG9K_1876",
              "GS3M4_3347", "KQDX6_3305", "RT1JY_2588"]


def build_prompt(duration, query):
    return (
        f"The video is {duration:.1f} seconds long. "
        f"Given the following event description, predict the start and end time (in seconds) when this event occurs in the video.\n\n"
        f"Event description: {query}\n\n"
        f"Please respond with ONLY the start and end time in the format: [start, end]\n"
        f"For example: [12.5, 25.3]"
    )


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def apply_multimodal_rotary_pos_emb(q, k, cos, sin, mrope_section, unsqueeze_dim=1):
    mrope_section = mrope_section * 2
    cos = torch.cat([m[i % 3] for i, m in enumerate(cos.split(mrope_section, dim=-1))], dim=-1).unsqueeze(unsqueeze_dim)
    sin = torch.cat([m[i % 3] for i, m in enumerate(sin.split(mrope_section, dim=-1))], dim=-1).unsqueeze(unsqueeze_dim)
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


def get_text_layers(model):
    m = model.model
    if hasattr(m, "language_model") and hasattr(m.language_model, "layers"):
        return m.language_model.layers
    if hasattr(m, "layers"):
        return m.layers
    raise RuntimeError("Cannot locate text decoder layers")


class MultiQueryAttnHook:
    """抓 layer 的 query_positions 对 key_positions 的注意力(头平均), softmax over keys。
    与 rollout 训练不同, 这里是 dense(非 rmpad) 全序列前向, 直接按序列下标切。"""

    def __init__(self, num_heads, num_kv_heads, head_dim, mrope_section):
        self.num_heads, self.num_kv_heads = num_heads, num_kv_heads
        self.head_dim, self.mrope_section = head_dim, mrope_section
        self.query_positions = None  # list[int]
        self.key_positions = None    # list[int]
        self.result = None           # [n_query, n_key] fp32, 头平均后
        self.handle = None
        self.enabled = False         # 只在手工全序列前向时开, generate 期间关

    def _fn(self, module, args, kwargs, output):
        if not self.enabled:
            return
        hidden = kwargs.get("hidden_states", args[0] if args else None)
        pos_emb = kwargs.get("position_embeddings")
        if hidden is None or pos_emb is None or hidden.shape[1] <= 1:
            return
        bsz, seq_len, _ = hidden.shape
        cos, sin = pos_emb
        q = module.q_proj(hidden).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = module.k_proj(hidden).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q, k = apply_multimodal_rotary_pos_emb(q, k, cos, sin, self.mrope_section)
        qs = q[:, :, self.query_positions, :]            # [1,H,nq,d]
        ks = k[:, :, self.key_positions, :]              # [1,Hkv,nk,d]
        if self.num_kv_heads != self.num_heads:
            ks = ks.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1)
        scores = torch.matmul(qs, ks.transpose(-2, -1)) / math.sqrt(self.head_dim)  # [1,H,nq,nk]
        attn = torch.softmax(scores, dim=-1)[0].mean(0)  # 头平均 -> [nq,nk]
        self.result = attn.float().cpu().numpy()

    def register(self, layer):
        self.handle = layer.self_attn.register_forward_hook(self._fn, with_kwargs=True)

    def remove(self):
        if self.handle:
            self.handle.remove()
            self.handle = None


def attn_to_tad(attn_row, T, sp):
    """[n_key]=[T*sp] -> [T] 归一化。"""
    a = np.asarray(attn_row, dtype=np.float64).reshape(T, sp).sum(-1)
    s = a.sum()
    return a / s if s > 0 else np.ones(T) / T


def main():
    os.environ.setdefault("FORCE_QWENVL_VIDEO_READER", "decord")
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    from verl.utils.dataset.vision_utils import process_video

    model_path = "<MODEL_ROOT>/Qwen2.5-VL-3B-Instruct"
    rows = {json.loads(l)["sample_id"]: json.loads(l)
            for l in open(PROJECT_DIR / "<TRAINSET_DIR>/charades_ssl_iou0to0.5.jsonl")}
    picks = [rows[s] for s in SAMPLE_IDS if s in rows]

    print(f"Loading {model_path} ...")
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    tok = processor.tokenizer
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa", low_cpu_mem_usage=True,
    ).to("cuda").eval()
    cfg = model.config
    tc = getattr(cfg, "text_config", cfg)
    nh, nkv = tc.num_attention_heads, tc.num_key_value_heads
    hd = tc.hidden_size // nh
    mrope = (getattr(tc, "rope_scaling", None) or getattr(cfg, "rope_scaling", {}))["mrope_section"]
    vtok, merge = cfg.video_token_id, cfg.vision_config.spatial_merge_size
    layers = get_text_layers(model)
    device = next(model.parameters()).device

    hook = MultiQueryAttnHook(nh, nkv, hd, mrope)
    hook.register(layers[BEST_LAYER])

    out_dir = PROJECT_DIR / "<OUT_DIR>/validate_ssl_attn"
    out_dir.mkdir(parents=True, exist_ok=True)
    lines, curves = [], []
    hdr = f"{'sample':14s} {'iou':>4s} {'T':>3s} | {'JS(PTD,TADlp)':>13s} {'JS(PTD,TADrm)':>13s} | {'JS(GT,TADlp)':>12s} {'JS(GT,TADrm)':>12s} | {'argmax_in_gt':>18s}"
    print(hdr); lines.append(hdr)

    for r in picks:
        dur = float(r["duration"])
        gs, ge = float(r["gt_start"]), float(r["gt_end"])
        try:
            video, vmeta = process_video(
                {"video": f"file://{os.path.abspath(r['video_path'])}", **VIDEO_KW},
                image_patch_size=14, return_video_metadata=True)
        except Exception as e:
            print(f"{r['sample_id']}: SKIP decode {e}"); continue

        messages = [{"role": "user", "content": [{"type": "video"},
                     {"type": "text", "text": build_prompt(dur, r["query"])}]}]
        text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        inputs = processor(text=[text], videos=[video],
                           videos_kwargs={"video_metadata": [vmeta], "do_sample_frames": False},
                           return_tensors="pt").to(device)
        ids = inputs["input_ids"][0].tolist()
        vpos = [i for i, t in enumerate(ids) if t == vtok]
        vgt = inputs["video_grid_thw"]
        T, H, W = [int(x) for x in vgt[0].tolist()]
        sp = (H // merge) * (W // merge)
        n_vid = T * sp
        if len(vpos) < n_vid:
            print(f"{r['sample_id']}: SKIP vtok {len(vpos)}<{n_vid}"); continue
        vpos = vpos[:n_vid]
        seq_len = len(ids)

        with torch.no_grad():
            gen = model.generate(**inputs, max_new_tokens=48, do_sample=False)
        gen_ids = gen[0].tolist()
        resp_ids = gen_ids[seq_len:]
        # 去掉尾部 im_end / pad
        resp_positions = [seq_len + i for i, t in enumerate(resp_ids) if t not in (IM_END, tok.pad_token_id)]
        out_text = tok.decode(resp_ids, skip_special_tokens=True)
        s, e = _extract_time_span(out_text, dur)
        iou = _iou(s, e, gs, ge) if s is not None else 0.0

        # 全序列前向, 抓 last-prompt + 各 response token 对 video 的注意力
        full = torch.tensor([gen_ids], device=device)
        q_positions = [seq_len - 1] + resp_positions
        hook.query_positions = q_positions
        hook.key_positions = vpos
        hook.result = None
        hook.enabled = True
        with torch.no_grad():
            model(input_ids=full, attention_mask=torch.ones_like(full),
                  pixel_values_videos=inputs["pixel_values_videos"], video_grid_thw=vgt)
        hook.enabled = False
        attn = hook.result  # [nq, n_vid]
        if attn is None:
            print(f"{r['sample_id']}: SKIP no attn"); continue

        tad_lp = attn_to_tad(attn[0], T, sp)                       # last prompt token
        tad_rm = attn_to_tad(attn[1:].mean(0), T, sp) if len(q_positions) > 1 else tad_lp  # response mean
        # PTD / GT 分布 (T bins)
        ptd = _gaussian(s, e, dur, T) if s is not None else np.ones(T) / T
        gt = _gaussian(gs, ge, dur, T)
        # argmax bin 时间中心是否落在 gt 窗口
        bd = dur / T
        amc = (int(np.argmax(tad_rm)) + 0.5) * bd
        in_gt = gs <= amc <= ge

        row = (f"{r['sample_id']:14s} {iou:4.2f} {T:3d} | {_js(ptd,tad_lp):13.3f} {_js(ptd,tad_rm):13.3f} | "
               f"{_js(gt,tad_lp):12.3f} {_js(gt,tad_rm):12.3f} | {str(in_gt)+' @%.1fs'%amc:>18s}")
        print(row); lines.append(row)
        curves.append((r["sample_id"], T, dur, gs, ge, s, e, tad_lp, tad_rm, gt, ptd))
        del inputs, gen, full
        torch.cuda.empty_cache()

    hook.remove()

    # 汇总解读
    if curves:
        js_gt_lp = np.mean([_js(c[9], c[7]) for c in curves])
        js_gt_rm = np.mean([_js(c[9], c[8]) for c in curves])
        in_gt_rate = np.mean([1.0 if c[3] <= (np.argmax(c[8]) + 0.5) * (c[2] / c[1]) <= c[4] else 0.0 for c in curves])
        summary = (f"\n均值: JS(GT,TAD_lastprompt)={js_gt_lp:.3f}  JS(GT,TAD_respmean)={js_gt_rm:.3f}  "
                   f"respmean argmax 落 GT 窗口率={in_gt_rate:.2f}\n"
                   f"解读: JS(GT,TAD) 越低=注意力越对齐事件; 若 respmean 显著优于 lastprompt 则用 response-mean, 否则回退 last-token。")
        print(summary); lines.append(summary)

    (out_dir / "summary.txt").write_text("\n".join(lines))

    # 画图
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        n = len(curves)
        fig, axes = plt.subplots(n, 1, figsize=(9, 2.2 * n))
        if n == 1:
            axes = [axes]
        for ax, (sid, T, dur, gs, ge, s, e, tlp, trm, gt, ptd) in zip(axes, curves):
            x = (np.arange(T) + 0.5) * (dur / T)
            ax.plot(x, gt, "k-", lw=2, label="GT gauss")
            ax.plot(x, trm, "r-o", ms=3, label="TAD resp-mean")
            ax.plot(x, tlp, "b--", label="TAD last-prompt")
            ax.plot(x, ptd, "g:", label="PTD(pred)")
            ax.axvspan(gs, ge, color="gray", alpha=0.2)
            ax.set_title(f"{sid}  gt=[{gs:.1f},{ge:.1f}] pred=[{s},{e}]", fontsize=8)
            ax.legend(fontsize=6, ncol=4)
        plt.tight_layout()
        plt.savefig(out_dir / "tad_curves.png", dpi=110)
        print(f"\n图 -> {out_dir/'tad_curves.png'}")
    except Exception as ex:
        print(f"plot skipped: {ex}")


if __name__ == "__main__":
    main()
