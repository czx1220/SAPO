#!/usr/bin/env python3
"""
Qwen2.5-VL ActivityNet-Captions 注意力提取 (泛化验证用)。

复用 extract_attention_vl_charades 的 hook / M-RoPE / TAD 口径 (完全一致, 可比),
只改:
  - 数据: <TRAIN_ANNO> = 训练集标注 json (list, 每视频多 query, 展平)
  - 采样: 从全部 query 随机采 --limit, 固定 seed, 按 video_id 排序(缓存复用)
  - 视频路径: mp4/mkv/webm 兜底; duration ffprobe->json 兜底
  - 与 charades 唯一区别 = 视频源 + GT 标注; 解码/抽帧/生成逻辑完全一致

⚠️ 解码后端 = cv2 (opencv-python-headless==4.9.0.80) —— 与 charades gold 口径统一, 勿改!
   换 cv2 版本或改 decord 会导致 PTD 偏移。装环境: pip install "opencv-python-headless==4.9.0.80" "numpy<2"

用法 (5 卡分片):
  for i in 0 1 2 3 4; do CUDA_VISIBLE_DEVICES=$i python extract_attention_vl_activitynet.py \
      --limit 4000 --num_shards 5 --shard_id $i --resume & done
"""
import argparse
import json
import math
import os
import re
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent.parent.parent
FFPROBE = 'ffprobe'  # 须在 PATH, 否则改绝对路径


# ---- 解帧: cv2 (与 charades gold 口径完全一致: fps=2, max_frames=120, max_pixels=50176) ----
def load_video_frames(video_path, fps=2.0, max_frames=120, max_pixels=50176):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    native_fps = cap.get(cv2.CAP_PROP_FPS)
    if native_fps <= 0 or total_frames <= 0:
        cap.release()
        raise ValueError(f"Invalid video: {video_path}")
    num_frames = int(total_frames / native_fps * fps)
    num_frames = max(num_frames, 4)
    if num_frames <= 20:
        step = native_fps / fps
        indices = [int(i * step) for i in range(num_frames) if int(i * step) < total_frames]
    else:
        num_frames = min(num_frames, max_frames, total_frames)
        indices = np.linspace(0, total_frames - 1, num_frames, dtype=int).tolist()
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise ValueError(f"No frames extracted: {video_path}")
    h, w = frames[0].shape[:2]
    if h * w > max_pixels:
        scale = math.sqrt(max_pixels / (h * w))
        new_h = max(int(h * scale / 28) * 28, 28)
        new_w = max(int(w * scale / 28) * 28, 28)
        frames = [cv2.resize(f, (new_w, new_h)) for f in frames]
    return np.array(frames), native_fps


def get_video_duration(video_path, fallback=0.0):
    try:
        r = subprocess.run([FFPROBE, '-v', 'quiet', '-show_entries', 'format=duration',
                            '-of', 'default=noprint_wrappers=1:nokey=1', video_path],
                           capture_output=True, text=True, check=True)
        d = float(r.stdout.strip())
        return d if d > 0 else fallback
    except Exception:
        return fallback


def _flush_meta(out_dir, args, all_meta):
    """实时增量落盘 metadata (原子替换, 异常不影响主循环)。中途即可算 mIoU。
    直接写本次运行累积的 all_meta (不读回旧文件, 避免读到半截0字节而崩溃链)。"""
    meta_path = out_dir / (f'metadata_shard{args.shard_id}.json' if args.num_shards > 1 else 'metadata.json')
    tmp = meta_path.with_suffix('.json.tmp')
    try:
        with open(tmp, 'w') as fh:
            json.dump(all_meta, fh, indent=2, ensure_ascii=False)
        os.replace(tmp, meta_path)
    except Exception as e:
        print(f"[flush_meta warn] {e}", flush=True)


def resolve_video_path(video_dir, video_id):
    for ext in ('mp4', 'mkv', 'webm'):
        p = os.path.join(video_dir, f"{video_id}.{ext}")
        if os.path.exists(p):
            return p
    return os.path.join(video_dir, f"{video_id}.mp4")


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
    if s > e:
        s, e = e, s
    return s, e


def compute_iou(ps, pe, gs, ge):
    if ps is None or pe is None:
        return 0.0
    inter = max(0.0, min(pe, ge) - max(ps, gs))
    union = (pe - ps) + (ge - gs) - inter
    return inter / union if union > 0 else 0.0


# ---- M-RoPE + hook (与 charades 版逐字一致) ----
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
        self.query_pos = None; self.key_positions = None
        self.scores = {}; self.handles = []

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
            del q, k, q_slice, k_slice, scores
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_path', default='<MODEL_ROOT>/Qwen2.5-VL-3B-Instruct')
    ap.add_argument('--qa_json', default='<TRAIN_ANNO>')  # 训练集标注; 测试集仅评测, 勿在其上选样(泄漏)
    ap.add_argument('--video_dir', default='<TRAIN_VIDEO_DIR>')
    ap.add_argument('--output_dir', default='<ATTN_TRAIN_DIR>')
    ap.add_argument('--layers', default='14,18,22,26,28,31,35')
    ap.add_argument('--limit', type=int, default=4000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--max_new_tokens', type=int, default=64)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--num_shards', type=int, default=1)
    ap.add_argument('--shard_id', type=int, default=0)
    args = ap.parse_args()

    attn_layers = list(range(36)) if args.layers == 'all' else [int(x) for x in args.layers.split(',')]

    # 展平 + 采样 4000 (固定 seed, 全局采样后再分片, 保证各分片合起来=同一 4000)
    raw = json.load(open(args.qa_json))
    samples = []
    for v in raw:
        vid = v['video_id']; dj = float(v.get('duration', 0) or 0)
        for sent, (gs, ge) in zip(v['sentences'], v['timestamps']):
            samples.append({'video_id': vid, 'query': sent.strip(),
                            'start': float(gs), 'end': float(ge), 'duration_json': dj})
    for i, s in enumerate(samples):
        s['qa_id'] = f"{s['video_id']}_{i}"
    rng = np.random.default_rng(args.seed)
    if args.limit and args.limit < len(samples):
        idx = rng.choice(len(samples), size=args.limit, replace=False)
        samples = [samples[i] for i in sorted(idx.tolist())]
    samples.sort(key=lambda s: s['video_id'])          # 同视频相邻 -> 帧缓存复用
    for s in samples:
        s['video_full_path'] = resolve_video_path(args.video_dir, s['video_id'])
    if args.num_shards > 1:
        samples = [s for i, s in enumerate(samples) if i % args.num_shards == args.shard_id]
    print(f"Shard {args.shard_id}/{args.num_shards}: {len(samples)} samples (layers={attn_layers})", flush=True)

    out_dir = Path(args.output_dir); samples_dir = out_dir / 'samples'
    samples_dir.mkdir(parents=True, exist_ok=True)
    if args.resume:
        done = {p.stem for p in samples_dir.glob('*.pt')}
        remaining = [s for s in samples if s['qa_id'] not in done]
        print(f"Resume: {len(done)} done, {len(remaining)} remaining", flush=True)
    else:
        remaining = samples
    if not remaining:
        print("All done!"); return

    print(f"Loading Qwen2.5-VL from {args.model_path} ...", flush=True)
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    tokenizer = processor.tokenizer
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
        low_cpu_mem_usage=True).to("cuda").eval()

    cfg = model.config; tc = getattr(cfg, 'text_config', cfg)
    num_heads = tc.num_attention_heads; num_kv_heads = tc.num_key_value_heads
    head_dim = tc.hidden_size // num_heads
    rope = getattr(tc, 'rope_scaling', None) or getattr(cfg, 'rope_scaling', {})
    mrope_section = rope['mrope_section']; video_token_id = cfg.video_token_id
    merge = cfg.vision_config.spatial_merge_size
    layers = get_text_layers(model); device = next(model.parameters()).device
    hook = AttentionHook(attn_layers, num_heads, num_kv_heads, head_dim, mrope_section)
    hook.register(layers)

    all_meta = []; t0 = time.time(); total = len(remaining)
    cache_vid, cache_frames, cache_dur, cache_fps = None, None, None, None
    for idx, s in enumerate(remaining):
        vp = s['video_full_path']
        if not os.path.exists(vp):
            continue
        try:
            if s['video_id'] != cache_vid:
                cache_frames, cache_fps = load_video_frames(vp, fps=2.0, max_frames=120)
                cache_dur = get_video_duration(vp, fallback=s['duration_json'])
                cache_vid = s['video_id']
            frames, duration = cache_frames, cache_dur
            frames_pil = [Image.fromarray(f) for f in frames]
        except Exception as e:
            print(f"[{idx+1}/{total}] SKIP load: {e}", flush=True)
            continue
        if duration <= 0:
            continue

        prompt = build_prompt(duration, s['query'])
        conv = [{"role": "user", "content": [{"type": "video", "video": frames_pil},
                                             {"type": "text", "text": prompt}]}]
        try:
            text = processor.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[text], videos=[frames_pil], return_tensors="pt").to(device)
        except Exception as e:
            print(f"[{idx+1}/{total}] SKIP process: {e}", flush=True)
            continue

        ids = inputs['input_ids'][0].tolist()
        video_positions = [i for i, t in enumerate(ids) if t == video_token_id]
        vgt = inputs.get('video_grid_thw')
        if not video_positions or vgt is None:
            continue
        T, H, W = [int(x) for x in vgt[0].tolist()]
        n_vid = T * (H // merge) * (W // merge)
        if len(video_positions) < n_vid:
            continue
        seq_len = len(ids)
        hook.reset(); hook.query_pos = seq_len - 1; hook.key_positions = video_positions[:n_vid]
        try:
            with torch.no_grad():
                gen = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
        except Exception as e:
            print(f"[{idx+1}/{total}] SKIP generate: {e}", flush=True)
            torch.cuda.empty_cache(); continue
        out_text = tokenizer.decode(gen[0][seq_len:], skip_special_tokens=True)
        ps, pe = extract_time_span(out_text, duration)
        iou = compute_iou(ps, pe, s['start'], s['end'])
        res = hook.get_results()
        if res is None:
            torch.cuda.empty_cache(); continue
        attn_tensor, kept_layers = res
        qid = s['qa_id']
        torch.save({'attn_lasttoken_to_video': attn_tensor, 'layers': kept_layers},
                   samples_dir / f"{qid}.pt")
        all_meta.append({
            'sample_id': qid, 'source': 'activitynet_captions', 'video_id': s['video_id'],
            'video_path': vp, 'query': s['query'], 'duration': duration,
            'gt_start': s['start'], 'gt_end': s['end'],
            'pred_start': ps, 'pred_end': pe, 'pred_iou': iou, 'raw_output': out_text.strip(),
            'seq_len': seq_len, 'last_token_pos': seq_len - 1,
            'video_grid_thw': [T, H, W], 'n_video_tokens': n_vid,
            'layers': kept_layers, 'pt_file': str(samples_dir / f"{qid}.pt"),
        })
        del inputs, gen, attn_tensor
        torch.cuda.empty_cache()
        if (idx + 1) % 20 == 0 or idx == 0:
            eta = (time.time() - t0) / (idx + 1) * (total - idx - 1)
            print(f"[{idx+1}/{total}] {qid} iou={iou:.2f} grid=[{T},{H},{W}] nvid={n_vid} "
                  f"ETA={eta/60:.0f}min", flush=True)
            _flush_meta(out_dir, args, all_meta)   # 实时增量落盘: 中途即可算 mIoU
    hook.remove()
    _flush_meta(out_dir, args, all_meta)           # 收尾最终落盘
    print(f"\nShard {args.shard_id} done! {len(all_meta)} samples -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
    os._exit(0)
