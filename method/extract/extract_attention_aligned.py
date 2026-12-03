#!/usr/bin/env python3
"""
对齐版 TAD 提取: 视频解码走 verl 完全相同的 qwen_vl_utils.fetch_video 路径,
保证 TAD 的 grid T 与训练/评测时模型看到的一致(旧脚本用 cv2 自定义抽帧, T 差 0~1)。

- 只处理训练集 charades_ssl_iou0to0.5.jsonl 的 1059 条
- 只提 L28 (best layer), head 逐个保存(和旧口径一致, 聚合在 reward/prepare 里做)
- 输出 .pt (attn_lasttoken_to_video [1,H,1,n], layers=[28]) + 对齐后的 metadata jsonl(含 verl 口径 video_grid_thw)

用法:
    CUDA_VISIBLE_DEVICES=4 python extract_attention_aligned.py
    CUDA_VISIBLE_DEVICES=4 python extract_attention_aligned.py --resume
"""
import argparse
import json
import math
import os
import re
import time
from pathlib import Path

import torch

PROJECT_DIR = Path(__file__).resolve().parent.parent.parent


# ---- 以下 hook/prompt/工具与 extract_attention_vl_charades.py 完全一致(内联以避开 cv2 依赖) ----

def build_prompt(duration, query):
    return (
        f"The video is {duration:.1f} seconds long. "
        f"Given the following event description, predict the start and end time (in seconds) when this event occurs in the video.\n\n"
        f"Event description: {query}\n\n"
        f"Please respond with ONLY the start and end time in the format: [start, end]\n"
        f"For example: [12.5, 25.3]"
    )


def extract_time_span(output, duration):
    m = re.search(r'\[?\s*(\d+\.?\d*)\s*[,\s]+\s*(\d+\.?\d*)\s*\]?', output.strip())
    if not m:
        return None, None
    s, e = float(m.group(1)), float(m.group(2))
    s = max(0, min(s, duration)); e = max(0, min(e, duration))
    return (e, s) if s > e else (s, e)


def compute_iou(ps, pe, gs, ge):
    if ps is None or pe is None:
        return 0.0
    inter = max(0.0, min(pe, ge) - max(ps, gs))
    union = (pe - ps) + (ge - gs) - inter
    return inter / union if union > 0 else 0.0


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]; x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def apply_multimodal_rotary_pos_emb(q, k, cos, sin, mrope_section, unsqueeze_dim=1):
    mrope_section = mrope_section * 2
    cos = torch.cat([m[i % 3] for i, m in enumerate(cos.split(mrope_section, dim=-1))], dim=-1).unsqueeze(unsqueeze_dim)
    sin = torch.cat([m[i % 3] for i, m in enumerate(sin.split(mrope_section, dim=-1))], dim=-1).unsqueeze(unsqueeze_dim)
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


class AttentionHook:
    def __init__(self, target_layers, num_heads, num_kv_heads, head_dim, mrope_section):
        self.target_layers = set(target_layers)
        self.num_heads = num_heads; self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim; self.mrope_section = mrope_section
        self.query_pos = None; self.key_positions = None; self.scores = {}; self.handles = []

    def hook_fn(self, layer_idx):
        def fn(module, args, kwargs, output):
            hidden = kwargs.get('hidden_states', args[0] if args else None)
            pos_emb = kwargs.get('position_embeddings')
            if hidden is None or pos_emb is None:
                return
            bsz, seq_len, _ = hidden.shape
            if seq_len <= 1 or self.key_positions is None:
                return
            cos, sin = pos_emb
            q = module.q_proj(hidden).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            k = module.k_proj(hidden).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            q, k = apply_multimodal_rotary_pos_emb(q, k, cos, sin, self.mrope_section)
            q_slice = q[:, :, [self.query_pos], :]
            k_slice = k[:, :, self.key_positions, :]
            if self.num_kv_heads != self.num_heads:
                k_slice = k_slice.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1)
            scores = torch.matmul(q_slice, k_slice.transpose(-2, -1)) / math.sqrt(self.head_dim)
            self.scores[layer_idx] = torch.softmax(scores, dim=-1)[0].half().cpu()
        return fn

    def register(self, layers):
        for li in self.target_layers:
            self.handles.append(layers[li].self_attn.register_forward_hook(self.hook_fn(li), with_kwargs=True))

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()

    def reset(self):
        self.scores = {}

    def get_results(self):
        if not self.scores:
            return None
        ls = sorted(self.scores.keys())
        return torch.stack([self.scores[l] for l in ls]), ls


def get_text_layers(model):
    m = model.model
    if hasattr(m, 'language_model') and hasattr(m.language_model, 'layers'):
        return m.language_model.layers
    if hasattr(m, 'layers'):
        return m.layers
    raise RuntimeError("Cannot locate text decoder layers")

# 与 prepare_verl_data / verl parquet 完全一致的视频解码参数
VIDEO_KW = dict(fps=2.0, max_frames=120, max_pixels=50176, min_pixels=3136)
BEST_LAYER = 28


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default="<MODEL_ROOT>/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--jsonl", default=str(PROJECT_DIR / "<TRAINSET_DIR>/charades_ssl_iou0to0.5.jsonl"))
    ap.add_argument("--out_dir", default=str(PROJECT_DIR / "results/attention_vl_charades_aligned"))
    ap.add_argument("--max_new_tokens", type=int, default=48)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    os.environ.setdefault("FORCE_QWENVL_VIDEO_READER", "decord")  # 和 verl 同解码后端
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    from verl.utils.dataset.vision_utils import process_video  # = qwen_vl_utils.fetch_video

    rows = [json.loads(l) for l in open(args.jsonl)]
    out_dir = Path(args.out_dir); samples_dir = out_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    if args.resume:
        done = {p.stem for p in samples_dir.glob("*.pt")}
        rows = [r for r in rows if r["sample_id"] not in done]
        print(f"Resume: {len(done)} done, {len(rows)} remaining")

    print(f"Loading model {args.model_path} ...")
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    tokenizer = processor.tokenizer
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa", low_cpu_mem_usage=True,
    ).to("cuda").eval()
    cfg = model.config
    tc = getattr(cfg, "text_config", cfg)
    num_heads, num_kv_heads = tc.num_attention_heads, tc.num_key_value_heads
    head_dim = tc.hidden_size // num_heads
    rope = getattr(tc, "rope_scaling", None) or getattr(cfg, "rope_scaling", {})
    mrope_section = rope["mrope_section"]
    video_token_id = cfg.video_token_id
    merge = cfg.vision_config.spatial_merge_size
    layers = get_text_layers(model)
    device = next(model.parameters()).device

    hook = AttentionHook([BEST_LAYER], num_heads, num_kv_heads, head_dim, mrope_section)
    hook.register(layers)

    meta_out, t0, total = [], time.time(), len(rows)
    for idx, r in enumerate(rows):
        vp = r["video_path"]; dur = float(r["duration"])
        try:
            video, vmeta = process_video(
                {"video": f"file://{os.path.abspath(vp)}", **VIDEO_KW},
                image_patch_size=14, return_video_metadata=True)
        except Exception as e:
            print(f"[{idx+1}/{total}] SKIP decode {r['sample_id']}: {e}"); continue

        # 和 verl rl_dataset.__getitem__ 完全相同的 processor 调用
        messages = [{"role": "user", "content": [{"type": "video"},
                     {"type": "text", "text": build_prompt(dur, r["query"])}]}]
        text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        try:
            inputs = processor(text=[text], videos=[video],
                               videos_kwargs={"video_metadata": [vmeta], "do_sample_frames": False},
                               return_tensors="pt").to(device)
        except Exception as e:
            print(f"[{idx+1}/{total}] SKIP process {r['sample_id']}: {e}"); continue

        ids = inputs["input_ids"][0].tolist()
        video_positions = [i for i, t in enumerate(ids) if t == video_token_id]
        vgt = inputs.get("video_grid_thw")
        if not video_positions or vgt is None:
            print(f"[{idx+1}/{total}] SKIP no video tok {r['sample_id']}"); continue
        T, H, W = [int(x) for x in vgt[0].tolist()]
        n_vid = T * (H // merge) * (W // merge)
        if len(video_positions) < n_vid:
            print(f"[{idx+1}/{total}] SKIP tok {len(video_positions)}<{n_vid}"); continue

        seq_len = len(ids)
        hook.reset(); hook.query_pos = seq_len - 1; hook.key_positions = video_positions[:n_vid]
        try:
            with torch.no_grad():
                gen = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
        except Exception as e:
            print(f"[{idx+1}/{total}] SKIP gen {r['sample_id']}: {e}"); torch.cuda.empty_cache(); continue

        out_text = tokenizer.decode(gen[0][seq_len:], skip_special_tokens=True)
        ps, pe = extract_time_span(out_text, dur)
        iou = compute_iou(ps, pe, r["gt_start"], r["gt_end"])
        res = hook.get_results()
        if res is None:
            print(f"[{idx+1}/{total}] SKIP no attn {r['sample_id']}"); continue
        attn_tensor, kept = res  # [1,H,1,n]
        pt_path = samples_dir / f"{r['sample_id']}.pt"
        torch.save({"attn_lasttoken_to_video": attn_tensor, "layers": kept}, pt_path)

        meta_out.append({**r, "pred_start": ps, "pred_end": pe, "pred_iou": iou,
                         "raw_output": out_text.strip(), "seq_len": seq_len,
                         "video_grid_thw": [T, H, W], "n_video_tokens": n_vid,
                         "layers": kept, "pt_file": str(pt_path)})
        if (idx + 1) % 20 == 0 or idx == 0:
            eta = (time.time() - t0) / (idx + 1) * (total - idx - 1)
            print(f"[{idx+1}/{total}] {r['sample_id']} T={T} iou={iou:.2f} ETA={eta/60:.0f}min")
        del inputs, gen, attn_tensor; torch.cuda.empty_cache()

    hook.remove()
    meta_path = out_dir / "charades_ssl_iou0to0.5_aligned.jsonl"
    mode = "a" if args.resume and meta_path.exists() else "w"
    with open(meta_path, mode) as f:
        for m in meta_out:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    print(f"\nDone! {len(meta_out)} samples -> {meta_path}")


if __name__ == "__main__":
    main()
