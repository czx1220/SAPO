#!/usr/bin/env python3
"""
SSL 版 actor worker: 重写 compute_log_prob 在同一次 dense forward 中同时提取 TAD。

关键设计:
  1. 使用原始 prompt input_ids (含展开的 video tokens) + response 做 forward
     - 原始 prompt 通过 orig_prompt_ids/mask/pos 传入 (ssl_ray_trainer 保存)
     - rollout 返回的 input_ids video tokens 被压缩, 不能用于视觉 forward
  2. 每条 sample bsz=1 forward + hook 抓 L28 attention → 同时产出 log_probs + TAD
  3. 从 TAD 直接计算 rm_scores (reward = -JS(PTD, TAD))
  4. 返回 {old_log_probs, entropys, rm_scores, ssl/* metrics}
"""
import os
import sys
import math
from contextlib import nullcontext

import numpy as np
import torch

from verl import DataProto
from verl.single_controller.base.decorator import make_nd_compute_dataproto_dispatch_fn, register
from verl.utils.fsdp_utils import fsdp_version, load_fsdp_model_to_gpu, offload_fsdp_model_to_cpu
from verl.utils.profiler import DistProfiler
from verl.utils.torch_functional import logprobs_from_logits

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ssl_attn_hook import SSLTADHook, attn_to_tad, raw_profile_grid, get_text_layers  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "reward"))
from reward_ssl_js import (  # noqa: E402
    _gaussian, _js, _w1, _extract_time_span, _iou, _tad_interval, LN2, PARSE_FAIL_REWARD,
)

EXTRA_KEYS = ["ssl/js", "ssl/iou", "ssl/width", "ssl/parse_ok",
              "ssl/pred_start", "ssl/pred_end", "ssl/base_iou", "ssl/iou_gain",
              # 复合 reward 分项 + 组内多样性惩罚(trainer 用 pred_center 分组)所需
              "ssl/r_align", "ssl/r_iou_a", "ssl/r_endpoint", "ssl/format", "ssl/iou_a", "ssl/pred_center",
              # 诚实指标: val R@k (vs GT), 用于识别"塌缩刷 mIoU"(塌缩时 R@.5/.7 会很低)
              "ssl/r0.3", "ssl/r0.5", "ssl/r0.7",
              # 每-prompt JS 权重 (case级注意力学习率, trainer 侧 reward-wrap 计算后覆盖; worker 占位0)
              "ssl/w_q", "ssl/js_group"]


class SSLRewardMixin:
    """给 ActorRolloutRefWorker 加 compute_log_prob_with_tad RPC 的 mixin。"""

    _ssl_hook = None
    _ssl_meta = None

    def _ssl_setup(self):
        if self._ssl_meta is not None:
            return
        print(f"[SSL-WORKER] _ssl_setup starting on rank={getattr(self, 'rank', '?')}...", flush=True)
        try:
            model = getattr(self.actor.actor_module, "_fsdp_wrapped_module", self.actor.actor_module)
            cfg = model.config
            tc = getattr(cfg, "text_config", cfg)
            nh = tc.num_attention_heads
            nkv = getattr(tc, "num_key_value_heads", nh)
            hd = tc.hidden_size // nh
            rope = (getattr(tc, "rope_scaling", None) or getattr(cfg, "rope_scaling", {}))
            mrope = rope["mrope_section"]
            layer_idx = int(os.environ.get("SSL_TAD_LAYER", "28"))
            self._ssl_meta = {
                "model": model, "video_token_id": cfg.video_token_id,
                "merge": cfg.vision_config.spatial_merge_size,
                "layer_idx": layer_idx, "device": next(model.parameters()).device,
            }
            layers = get_text_layers(model)
            print(f"[SSL-WORKER] model has {len(layers)} layers, hooking layer {layer_idx}", flush=True)
            hook = SSLTADHook(nh, nkv, hd, mrope)
            hook.register(layers[layer_idx])
            self._ssl_hook = hook
            print(f"[SSL-WORKER] _ssl_setup done: nh={nh} nkv={nkv} hd={hd} mrope={mrope} vtok={cfg.video_token_id}", flush=True)
        except Exception as e:
            import traceback as tb
            print(f"[SSL-WORKER] ERROR in _ssl_setup: {e}", flush=True)
            tb.print_exc()
            raise

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="actor"))
    @DistProfiler.annotate(color="blue", role="actor_compute_log_prob_with_tad")
    def compute_log_prob_with_tad(self, data: DataProto):
        """合并版 compute_log_prob: 同一 forward 产出 log_probs + TAD + rm_scores。

        使用原始 prompt (含展开 video tokens) + response 做 forward, 确保:
          - 模型看到真实视频特征 → log_probs 准确
          - 注意力反映视频内容 → TAD 有意义
        """
        assert self._is_actor
        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.actor_module_fsdp)

        try:
            self._ssl_setup()
        except Exception as e:
            import traceback as tb
            print(f"[SSL-WORKER] FATAL _ssl_setup failed: {e}", flush=True)
            tb.print_exc()
            raise

        m = self._ssl_meta
        hook = self._ssl_hook
        device = m["device"]
        vtok, merge = m["video_token_id"], m["merge"]
        dtype = self.actor.param_dtype
        temperature = data.meta_info.get("temperature", 1.0)
        lam = float(os.environ.get("SSL_WIDTH_LAMBDA", "0.5"))
        wmax = float(os.environ.get("SSL_WMAX", "0.5"))
        # ---- 复合 reward 超参 ----
        align_mode = os.environ.get("SSL_ALIGN", "js").lower()   # 主对齐: js | w1
        w_align = float(os.environ.get("SSL_W_ALIGN", "1.0"))    # 主对齐权重
        w_iou = float(os.environ.get("SSL_W_IOU", "0.5"))        # IoU(pred,I_a) 反常数项权重
        tau = float(os.environ.get("SSL_TAU", "0.5"))            # I_a τ 累计质量阈
        w_ep = float(os.environ.get("SSL_W_ENDPOINT", "0.0"))    # 端点L1惩罚: -w_ep*(|s-Ia_s|+|e-Ia_e|)/dur, 直接罚起/终点偏离I_a(治start-pin)
        format_bonus = float(os.environ.get("SSL_FORMAT_BONUS", "0.1"))  # 合法格式小正奖
        # teacher 分布: live(自身实时注意力,支持自举但会共塌) | frozen(base冻结注意力,稳但纯蒸馏)
        #             | blend(w_frozen*frozen + (1-w_frozen)*live, 锚住不塌+保留自举)
        teacher = os.environ.get("SSL_TEACHER", "live").lower()
        w_frozen = float(os.environ.get("SSL_W_FROZEN", "0.5"))  # blend 时冻结项占比 [0,1]
        # 实时先验: 每步从当批注意力估的前重先验(trainer 经 meta_info 注入, 跟着 policy 走)
        realtime_prior = os.environ.get("SSL_REALTIME_PRIOR", "0") == "1"
        step_prior = data.meta_info.get("attn_prior") if realtime_prior else None
        step_prior = np.asarray(step_prior, dtype=np.float64) if step_prior is not None else None
        RAW_G = 40

        bsz = len(data)
        responses = data.batch["responses"]        # [bsz, resp_len]
        resp_len = responses.size(-1)

        # 原始 prompt 数据 (含展开 video tokens) — 由 ssl_ray_trainer 保存并传入
        has_orig = "orig_prompt_ids" in data.batch
        orig_ids_all = data.batch.get("orig_prompt_ids")      # [bsz, prompt_padded_len]
        orig_mask_all = data.batch.get("orig_prompt_mask")     # [bsz, prompt_padded_len]
        orig_pos_all = data.batch.get("orig_prompt_pos")       # [bsz, 3, prompt_padded_len] or [bsz, prompt_padded_len]
        # Rollout 的 attention_mask (用于确定 response 有效长度)
        rollout_mask = data.batch["attention_mask"]            # [bsz, seq_len]

        has_mm = "multi_modal_inputs" in data.non_tensor_batch
        mm_list = data.non_tensor_batch.get("multi_modal_inputs") if has_mm else None
        extra = data.non_tensor_batch.get("extra_info")

        # Output tensors
        all_log_probs = torch.zeros((bsz, resp_len), dtype=torch.float32)
        all_entropy = torch.zeros((bsz, resp_len), dtype=torch.float32)
        rm_scores = torch.zeros((bsz, resp_len), dtype=torch.float32)
        all_raw40 = torch.zeros((bsz, RAW_G), dtype=torch.float32)  # 原始TAD剖面(实时先验估计用)
        logs = {k: np.zeros(bsz, dtype=np.float32) for k in EXTRA_KEYS}

        self.actor.actor_module.eval()
        n_err = 0
        n_tad_ok = 0

        with self.ulysses_sharding_manager:
            for i in range(bsz):
                try:
                    # ---- 1. 构造 bsz=1 输入: 原始 prompt + response ----
                    # Response 有效长度
                    v_resp_len = int(rollout_mask[i, -resp_len:].sum().item())
                    resp_ids = responses[i, :v_resp_len].to(device)

                    if has_orig and orig_ids_all is not None:
                        # 使用原始 prompt (含展开 video tokens)
                        omask = orig_mask_all[i].bool()
                        prompt_ids = orig_ids_all[i][omask].to(device)
                        v_prompt_len = prompt_ids.shape[0]

                        # Concatenate: prompt + response
                        ids_valid = torch.cat([prompt_ids, resp_ids])
                        valid_len = ids_valid.shape[0]

                        # Position IDs: 原始 prompt positions + response 接续
                        if orig_pos_all.dim() == 3:
                            # mrope: [bsz, D, seq_len] where D=3 or 4
                            prompt_pos = orig_pos_all[i][:, omask].to(device)  # [D, v_prompt_len]
                            n_pos_dims = prompt_pos.shape[0]
                            last_pos = prompt_pos[:, -1]  # [D]
                            resp_pos = torch.stack([
                                torch.arange(last_pos[d].item() + 1,
                                             last_pos[d].item() + 1 + v_resp_len,
                                             device=device)
                                for d in range(n_pos_dims)
                            ])  # [D, v_resp_len]
                            full_pos = torch.cat([prompt_pos, resp_pos], dim=1)  # [D, valid_len]
                            pos_i = full_pos.unsqueeze(1)  # [D, 1, valid_len]
                        else:
                            prompt_pos = orig_pos_all[i][omask].to(device)
                            last_pos = prompt_pos[-1].item()
                            resp_pos = torch.arange(last_pos + 1, last_pos + 1 + v_resp_len, device=device)
                            full_pos = torch.cat([prompt_pos, resp_pos])
                            pos_i = full_pos.unsqueeze(0)  # [1, valid_len]
                    else:
                        # Fallback: 用 rollout 的 input_ids (无 video data forward)
                        mask_i = rollout_mask[i].bool()
                        valid_len = mask_i.sum().item()
                        ids_valid = data.batch["input_ids"][i][mask_i].to(device)
                        v_prompt_len = valid_len - v_resp_len
                        pos_all = data.batch["position_ids"]
                        if pos_all.dim() == 3:
                            pos_i = pos_all[i][:, mask_i].to(device).unsqueeze(1)
                        else:
                            pos_i = pos_all[i][mask_i].to(device).unsqueeze(0)

                    # Multi-modal inputs for this sample
                    mm_kwargs = {}
                    if mm_list is not None and mm_list[i] is not None:
                        mmi = mm_list[i]
                        if isinstance(mmi, dict):
                            for k, v in mmi.items():
                                if v is not None:
                                    mm_kwargs[k] = torch.as_tensor(v, device=device) if not isinstance(v, torch.Tensor) else v.to(device)

                    # ---- 2. 设置 hook positions (last_prompt_token → video_tokens) ----
                    vpos = (ids_valid == vtok).nonzero(as_tuple=True)[0]
                    grid_t, spatial, n_vid = 0, 0, 0
                    tad = None

                    if "video_grid_thw" in mm_kwargs and vpos.numel() > 0:
                        vgt = mm_kwargs["video_grid_thw"]
                        if vgt.dim() == 2:
                            grid_t = int(vgt[0, 0].item())
                            spatial = (int(vgt[0, 1].item()) // merge) * (int(vgt[0, 2].item()) // merge)
                        elif vgt.dim() == 1:
                            grid_t = int(vgt[0].item())
                            spatial = (int(vgt[1].item()) // merge) * (int(vgt[2].item()) // merge)
                        n_vid = grid_t * spatial

                        if vpos.numel() >= n_vid and v_prompt_len > 0:
                            key_positions = vpos[:n_vid]
                            query_positions = torch.tensor([v_prompt_len - 1], device=device)
                            hook.query_positions = query_positions
                            hook.key_positions = key_positions
                            hook.attn = None
                            hook.enabled = True

                    # ---- 3. Model forward ----
                    ids_b = ids_valid.unsqueeze(0)  # [1, valid_len]
                    with torch.no_grad(), torch.autocast(device_type=self.actor.device_name, dtype=dtype):
                        output = self.actor.actor_module(
                            input_ids=ids_b,
                            attention_mask=None,
                            position_ids=pos_i,
                            **mm_kwargs,
                            use_cache=False,
                        )

                    hook.enabled = False

                    # ---- 4. Log probs + entropy ----
                    logits = output.logits[0]  # [valid_len, vocab]
                    logits_div = logits / temperature
                    logits_resp = logits_div[-(v_resp_len + 1):-1]  # [v_resp_len, vocab]
                    labels_resp = ids_valid[-v_resp_len:]  # [v_resp_len]
                    log_probs_resp = logprobs_from_logits(logits_resp, labels_resp)
                    entropy_resp = -(torch.softmax(logits_resp, dim=-1) * torch.log_softmax(logits_resp, dim=-1)).sum(-1)

                    if v_resp_len > 0:
                        all_log_probs[i, :v_resp_len] = log_probs_resp.float().cpu()
                        all_entropy[i, :v_resp_len] = entropy_resp.float().cpu()

                    # ---- 5. TAD extraction + reward ----
                    if hook.attn is not None and grid_t > 0:
                        # 实时先验: 用当前步注入的 step_prior 去偏; 否则走 env 固定先验("env")
                        pg = step_prior if realtime_prior else "env"
                        tad = attn_to_tad(hook.attn, grid_t, spatial, prior_grid=pg)
                        # 存原始(未去偏)剖面, 供 trainer 估下一步实时先验
                        if realtime_prior:
                            all_raw40[i] = torch.from_numpy(
                                raw_profile_grid(hook.attn, grid_t, spatial, RAW_G).astype(np.float32))
                        n_tad_ok += 1

                    ei = extra[i] if extra is not None else {}
                    dur = float(ei.get("duration", 0.0))
                    gs, ge = float(ei.get("gt_start", 0.0)), float(ei.get("gt_end", 0.0))
                    base_iou = float(ei.get("base_iou", 0.0))
                    tad_frozen = ei.get("tad_frozen")   # base 冻结注意力 TAD [T](prepare 时离线灌)
                    if tad_frozen is not None:
                        tad_frozen = np.asarray(tad_frozen, dtype=np.float64)
                        if tad_frozen.ndim != 1 or tad_frozen.size < 2 or not np.isfinite(tad_frozen).all():
                            tad_frozen = None

                    reward, js, iou, width, ok, s, e = PARSE_FAIL_REWARD, LN2, 0.0, 0.0, 0.0, -1.0, -1.0
                    r_align, r_iou_a, r_format, iou_a, pred_center = 0.0, 0.0, 0.0, 0.0, -1.0
                    r_endpoint = 0.0
                    if v_resp_len > 0:
                        resp_txt = self.tokenizer.decode(
                            responses[i, :v_resp_len], skip_special_tokens=True)
                        s, e = _extract_time_span(resp_txt, dur)
                        if s is not None:
                            # 格式合法(能解析出 [s,e]、s<=e、⊆[0,dur]) -> 拿格式奖
                            ok = 1.0
                            r_format = format_bonus
                            pred_center = ((s + e) / 2.0) / max(dur, 1e-6)
                            width = max(0.0, (e - s) / max(dur, 1e-6) - wmax)
                            iou = _iou(s, e, gs, ge)  # vs GT: 仅监控, 不进 reward

                            def _dist(tad_arr):
                                # -D(PTD,TAD) 的 D: JS 或 W1(线性不饱和), PTD 在该 TAD 的 T 上算
                                Tt = tad_arr.shape[0]
                                p = _gaussian(s, e, dur, Tt)
                                return _w1(p, tad_arr) if align_mode == "w1" else float(_js(p, tad_arr))

                            use_frozen = teacher in ("frozen", "blend") and tad_frozen is not None
                            use_live = teacher in ("live", "blend") and tad is not None
                            dist = None
                            if teacher == "blend" and use_frozen and use_live:
                                dist = w_frozen * _dist(tad_frozen) + (1.0 - w_frozen) * _dist(tad)
                            elif use_frozen:
                                dist = _dist(tad_frozen)      # frozen(纯) 或 blend 缺 live 时退化
                            elif use_live:
                                dist = _dist(tad)             # live(纯) 或 blend 缺 frozen 时退化
                            if dist is not None:
                                r_align = -w_align * dist
                                # js 监控: live 优先, 否则 frozen
                                mon = tad if tad is not None else tad_frozen
                                js = float(_js(_gaussian(s, e, dur, mon.shape[0]), mon))
                                # 反常数 IoU: 用锚(frozen 优先, 更多样稳定)的注意力区间 I_a
                                anchor = tad_frozen if use_frozen else tad
                                ia_s, ia_e = _tad_interval(anchor, dur, anchor.shape[0], topp=tau)
                                iou_a = _iou(s, e, ia_s, ia_e)
                                r_iou_a = w_iou * iou_a
                                # 端点 L1 惩罚: 直接罚 起点/终点 偏离注意力区间 I_a。
                                # 关键治 start-pin: [0,end] 型预测起点偏离 I_a_start 会被硬扣分,
                                # 不像 IoU 对"从头覆盖"宽容。归一化到时长比例。
                                r_endpoint = -w_ep * (abs(s - ia_s) + abs(e - ia_e)) / max(dur, 1e-6)
                            # 合成: 主对齐 + IoU反常数 + 端点惩罚 + 格式 - 宽度退化
                            reward = r_align + r_iou_a + r_endpoint + r_format - lam * width

                    if v_resp_len > 0:
                        rm_scores[i, v_resp_len - 1] = reward

                    logs["ssl/js"][i] = js
                    logs["ssl/iou"][i] = iou
                    logs["ssl/width"][i] = width
                    logs["ssl/parse_ok"][i] = ok
                    logs["ssl/pred_start"][i] = s if s is not None else -1.0
                    logs["ssl/pred_end"][i] = e if e is not None else -1.0
                    logs["ssl/base_iou"][i] = base_iou
                    logs["ssl/iou_gain"][i] = iou - base_iou
                    logs["ssl/r_align"][i] = r_align
                    logs["ssl/r_iou_a"][i] = r_iou_a
                    logs["ssl/r_endpoint"][i] = r_endpoint
                    logs["ssl/format"][i] = r_format
                    logs["ssl/iou_a"][i] = iou_a
                    logs["ssl/pred_center"][i] = pred_center
                    logs["ssl/r0.3"][i] = float(iou >= 0.3)
                    logs["ssl/r0.5"][i] = float(iou >= 0.5)
                    logs["ssl/r0.7"][i] = float(iou >= 0.7)

                    if i == 0:
                        pos_shape = orig_pos_all.shape if (has_orig and orig_pos_all is not None) else "N/A"
                        print(f"[SSL-LP+TAD] sample 0: resp='{resp_txt[:60] if v_resp_len > 0 else ''}' "
                              f"s={s} e={e} dur={dur:.1f} align={align_mode} js={js:.4f} "
                              f"r_align={r_align:.4f} iou_a={iou_a:.3f} r_iou_a={r_iou_a:.4f} "
                              f"fmt={r_format:.3f} reward={reward:.4f} "
                              f"tad_ok={tad is not None} query=last_prompt_tok({v_prompt_len-1}) "
                              f"v_resp={v_resp_len} v_prompt={v_prompt_len} n_vid={n_vid} "
                              f"mm_keys={list(mm_kwargs.keys())} has_orig={has_orig} "
                              f"pos_shape={pos_shape}", flush=True)

                except Exception as ex:
                    n_err += 1
                    hook.enabled = False
                    if n_err <= 3:
                        import traceback as tb
                        print(f"[SSL-LP+TAD] sample {i} failed: {ex}", flush=True)
                        tb.print_exc()

        if n_err > 0 or True:
            print(f"[SSL-LP+TAD] batch done: bsz={bsz} tad_ok={n_tad_ok}/{bsz} errors={n_err}", flush=True)

        # FSDP cleanup
        if self.world_size > 1 and fsdp_version(self.actor.actor_module) == 1:
            self.actor.actor_module._handle.reshard(True)
        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.actor_module_fsdp)

        out = DataProto.from_dict(
            tensors={
                "old_log_probs": all_log_probs,
                "entropys": all_entropy,
                "rm_scores": rm_scores,
                "raw_tad40": all_raw40,   # 实时先验: 原始TAD剖面, trainer 汇总估下一步先验
            },
            non_tensors={k: v for k, v in logs.items()},
        )
        return out.to("cpu")


def make_ssl_worker(base_cls):
    if base_cls.__name__ == "AsyncActorRolloutRefWorker":
        return SSLAsyncActorRolloutRefWorker
    return SSLActorRolloutRefWorker


from verl.workers.fsdp_workers import (  # noqa: E402
    ActorRolloutRefWorker as _ARRW,
    AsyncActorRolloutRefWorker as _AARRW,
)


class SSLActorRolloutRefWorker(SSLRewardMixin, _ARRW):
    pass


class SSLAsyncActorRolloutRefWorker(SSLRewardMixin, _AARRW):
    pass


# ---- 方案A: hf_model 落盘存 bf16 (训练仍 fp32 master 权重, 不影响收敛) ----
# verl 存 hf_model 时用 FSDP full state_dict (actor 以 fp32 load) -> ~16GB。这里 monkeypatch
# checkpoint manager 引用的 get_fsdp_full_state_dict, 在 rank0 拿到 full state_dict 后把浮点权重
# cast 成 bf16 再交给 save_pretrained (其 save_model 空壳本就是 bf16) -> 落盘 ~8GB。
# 只影响保存, 不动 actor 训练精度 (fsdp_workers.py:313 actor 仍 fp32 load)。
def _install_bf16_save_patch():
    import verl.utils.checkpoint.fsdp_checkpoint_manager as _ckpt
    if getattr(_ckpt, "_ssl_bf16_save_patched", False):
        return
    _orig_full_sd = _ckpt.get_fsdp_full_state_dict

    def _bf16_full_state_dict(*args, **kwargs):
        sd = _orig_full_sd(*args, **kwargs)
        if not sd:  # 非 rank0 返回 None / 空 dict
            return sd
        n = 0
        for k, v in sd.items():
            if isinstance(v, torch.Tensor) and v.is_floating_point() and v.dtype != torch.bfloat16:
                sd[k] = v.to(torch.bfloat16)
                n += 1
        print(f"[SSL-CKPT] hf_model state_dict cast -> bf16 ({n} tensors)", flush=True)
        return sd

    _ckpt.get_fsdp_full_state_dict = _bf16_full_state_dict
    _ckpt._ssl_bf16_save_patched = True
    print("[SSL-CKPT] bf16 save patch installed", flush=True)


_install_bf16_save_patch()
