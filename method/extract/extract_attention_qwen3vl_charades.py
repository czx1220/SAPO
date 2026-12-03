#!/usr/bin/env python3
"""
Qwen3-VL 注意力提取 (Charades-STA, 纯视觉)。基于 extract_attention_vl_charades.py 改造。

与 Qwen2.5-VL 的架构差异 (已核对 transformers 5.2 modeling_qwen3_vl):
  1. self_attn 有 q_norm/k_norm (RMSNorm over head_dim): q = q_norm(q_proj(h).view(...,head_dim))
  2. RoPE 用标准 apply_rotary_pos_emb(q,k,cos,sin) —— interleaved M-RoPE 已在 position_embeddings
     的 cos/sin 里算好, hook 里不需要再拆 mrope_section。
  3. head_dim=128 显式 (config.text_config.head_dim), heads=32, kv=8, 36 层, video_token_id=151656。

用法:
    CUDA_VISIBLE_DEVICES=0 python extract_attention_qwen3vl_charades.py \
        --model_path <MODEL_ROOT>/Qwen3-VL-4B-Instruct \
        --layers 20,24,26,28,30,32 --output_dir <ATTN_TEST_DIR> --limit 20
"""
import argparse, json, math, os, time
from pathlib import Path
import numpy as np, torch
from PIL import Image
from transformers.video_utils import VideoMetadata

PROJECT_DIR = Path(__file__).resolve().parent.parent.parent
# 复用现有脚本的 video/prompt/iou 函数
import importlib.util
_spec = importlib.util.spec_from_file_location(
    "ext_vl", str(PROJECT_DIR / "extract_attention_vl_charades.py"))
_ext = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_ext)
load_video_frames = _ext.load_video_frames
get_video_duration = _ext.get_video_duration
build_prompt = _ext.build_prompt
extract_time_span = _ext.extract_time_span
compute_iou = _ext.compute_iou


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]; x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    """标准 rotary (Qwen3-VL: interleaved mrope 已烘焙进 cos/sin)。"""
    cos = cos.unsqueeze(unsqueeze_dim); sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class Qwen3VLAttentionHook:
    """Qwen3-VL text decoder self_attn hook: 提 prefill last-token -> video 注意力。"""

    def __init__(self, target_layers, num_heads, num_kv_heads, head_dim):
        self.target_layers = set(target_layers)
        self.num_heads = num_heads; self.num_kv_heads = num_kv_heads; self.head_dim = head_dim
        self.query_pos = None; self.key_positions = None; self.scores = {}; self.handles = []
        self.ts_positions = None; self.ts_scores = {}      # 时间戳 token 全局位置 / 注意力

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
            hs = (bsz, seq_len, -1, self.head_dim)
            # Qwen3-VL: q_norm/k_norm over head_dim, 施加在 view 之后 transpose 之前
            q = module.q_norm(module.q_proj(hidden).view(hs)).transpose(1, 2)
            k = module.k_norm(module.k_proj(hidden).view(hs)).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            q_slice = q[:, :, [self.query_pos], :]           # [b, H, 1, d]
            if self.num_kv_heads != self.num_heads:
                k = k.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1)
            # 全序列 softmax(反映时间戳/视觉真实注意力占比), 再切视觉 + 时间戳
            full = torch.matmul(q_slice, k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # [b,H,1,S]
            full = torch.softmax(full, dim=-1)[0]            # [H,1,S]
            vid = full[:, :, self.key_positions]             # [H,1,n_video]
            self.scores[layer_idx] = vid.half().cpu()
            if self.ts_positions is not None:                # [H,1,n_ts_all] 时间戳 token 注意力
                self.ts_scores[layer_idx] = full[:, :, self.ts_positions].half().cpu()
            del q, k, q_slice, full, vid
        return fn

    def register(self, layers):
        for li in self.target_layers:
            self.handles.append(layers[li].self_attn.register_forward_hook(self.hook_fn(li), with_kwargs=True))

    def remove(self):
        for h in self.handles: h.remove()
        self.handles.clear()

    def reset(self): self.scores = {}; self.ts_scores = {}

    def get_results(self):
        if not self.scores: return None
        ls = sorted(self.scores.keys())
        vid = torch.stack([self.scores[l] for l in ls])
        ts = torch.stack([self.ts_scores[l] for l in ls]) if self.ts_scores else None
        return vid, ts, ls


def get_text_layers(model):
    m = model.model
    if hasattr(m, 'language_model') and hasattr(m.language_model, 'layers'):
        return m.language_model.layers
    if hasattr(m, 'layers'):
        return m.layers
    raise RuntimeError("Cannot locate text decoder layers")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_path', default='<MODEL_ROOT>/Qwen3-VL-4B-Instruct')
    ap.add_argument('--qa_json', default='<TEST_ANNO>')
    ap.add_argument('--video_dir', default='<TEST_VIDEO_DIR>')
    ap.add_argument('--output_dir', default='<ATTN_TEST_DIR>')
    ap.add_argument('--layers', default='20,24,26,28,30,32')
    ap.add_argument('--limit', type=int, default=300)
    ap.add_argument('--max_new_tokens', type=int, default=64)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--num_shards', type=int, default=1)
    ap.add_argument('--shard_id', type=int, default=0)
    args = ap.parse_args()

    attn_layers = [int(x) for x in args.layers.split(',')]
    samples = json.load(open(args.qa_json))
    for i, s in enumerate(samples):
        s['qa_id'] = f"{s['video_id']}_{i}"
        s['video_full_path'] = os.path.join(args.video_dir, s['video_path'])
    if args.limit: samples = samples[:args.limit]
    if args.num_shards > 1:
        samples = [s for i, s in enumerate(samples) if i % args.num_shards == args.shard_id]
        print(f"Shard {args.shard_id}/{args.num_shards}: {len(samples)} samples")
    print(f"Total samples: {len(samples)} (layers={attn_layers})")

    out_dir = Path(args.output_dir); samples_dir = out_dir / 'samples'
    samples_dir.mkdir(parents=True, exist_ok=True)
    if args.resume:
        done = {p.stem for p in samples_dir.glob('*.pt')}
        remaining = [s for s in samples if s['qa_id'] not in done]
        print(f"Resume: {len(done)} done, {len(remaining)} remaining")
    else:
        remaining = samples
    if not remaining:
        print("All done!"); return

    print(f"Loading Qwen3-VL from {args.model_path} ...")
    from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    tokenizer = processor.tokenizer
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa", low_cpu_mem_usage=True,
    ).to("cuda").eval()

    cfg = model.config
    tc = getattr(cfg, 'text_config', cfg)
    num_heads = tc.num_attention_heads
    num_kv_heads = tc.num_key_value_heads
    head_dim = getattr(tc, 'head_dim', None) or tc.hidden_size // num_heads
    video_token_id = cfg.video_token_id
    vision_start_id = cfg.vision_start_token_id
    vision_end_id = cfg.vision_end_token_id
    merge = cfg.vision_config.spatial_merge_size
    layers = get_text_layers(model)
    device = next(model.parameters()).device
    print(f"heads={num_heads} kv={num_kv_heads} head_dim={head_dim} "
          f"video_token_id={video_token_id} merge={merge} n_layers={len(layers)}")

    hook = Qwen3VLAttentionHook(attn_layers, num_heads, num_kv_heads, head_dim)
    hook.register(layers)

    all_meta = []; t0 = time.time(); total = len(remaining)
    for idx, s in enumerate(remaining):
        vp = s['video_full_path']
        if not os.path.exists(vp):
            print(f"[{idx+1}/{total}] SKIP no video: {vp}"); continue
        try:
            duration = get_video_duration(vp)
            frames = load_video_frames(vp, fps=2.0, max_frames=120)
            frames_pil = [Image.fromarray(f) for f in frames]
        except Exception as e:
            print(f"[{idx+1}/{total}] SKIP load: {e}"); continue

        prompt = build_prompt(duration, s['query'])
        conversation = [{"role": "user", "content": [
            {"type": "video", "video": frames_pil}, {"type": "text", "text": prompt}]}]
        try:
            text = processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
            # Qwen3-VL 是 timestamp-aware: 需正确 video_metadata 否则帧时间戳按默认 fps=24 错乱,
            # 导致预测钉在开头。我们 cv2 按 fps=2 抽了 Nf 帧均匀覆盖 duration,
            # 令 sampled_fps=Nf/duration, frames_indices=0..Nf-1 => timestamp[i]=i*duration/Nf。
            Nf = len(frames_pil)
            samp_fps = Nf / duration if duration > 0 else 2.0
            meta = VideoMetadata(total_num_frames=Nf, fps=samp_fps,
                                 frames_indices=list(range(Nf)), duration=duration)
            inputs = processor(text=[text], videos=[frames_pil], return_tensors="pt",
                               do_sample_frames=False, video_metadata=[meta]).to(device)
        except Exception as e:
            print(f"[{idx+1}/{total}] SKIP process: {e}"); continue

        ids = inputs['input_ids'][0].tolist()
        video_positions = [i for i, t in enumerate(ids) if t == video_token_id]
        vgt = inputs.get('video_grid_thw')
        if not video_positions or vgt is None:
            print(f"[{idx+1}/{total}] SKIP no video tokens"); continue
        T, H, W = [int(x) for x in vgt[0].tolist()]
        n_vid = T * (H // merge) * (W // merge)
        if len(video_positions) < n_vid:
            print(f"[{idx+1}/{total}] SKIP video tok {len(video_positions)}<{n_vid}"); continue

        # 时间戳 token 定位: 每帧 = 一个 vision_start..vision_end 块, 其前的文本(到上一个 vision_end+1)是该帧时间戳。
        # ts_positions: 所有时间戳 token 的平铺位置; ts_frame_map: 每个 ts token 属于第几帧(grid 时间 bin)
        vstart_pos = [i for i, t in enumerate(ids) if t == vision_start_id]
        vend_pos = [i for i, t in enumerate(ids) if t == vision_end_id]
        ts_positions, ts_frame_map = [], []
        if len(vstart_pos) == T and len(vend_pos) == T:
            prev_end = -1
            for fi in range(T):
                vs = vstart_pos[fi]
                # 该帧时间戳 = (上一个 vision_end, 本帧 vision_start) 之间的 token
                lo = (vend_pos[fi-1] + 1) if fi > 0 else 0
                for p in range(max(lo, prev_end + 1), vs):
                    ts_positions.append(p); ts_frame_map.append(fi)
                prev_end = vend_pos[fi]

        seq_len = len(ids)
        hook.reset(); hook.query_pos = seq_len - 1; hook.key_positions = video_positions[:n_vid]
        hook.ts_positions = ts_positions if ts_positions else None
        try:
            with torch.no_grad():
                gen = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
        except Exception as e:
            print(f"[{idx+1}/{total}] SKIP generate: {e}"); torch.cuda.empty_cache(); continue

        out_text = tokenizer.decode(gen[0][seq_len:], skip_special_tokens=True)
        ps, pe = extract_time_span(out_text, duration)
        iou = compute_iou(ps, pe, s['start'], s['end'])
        res = hook.get_results()
        if res is None:
            print(f"[{idx+1}/{total}] SKIP no attn"); torch.cuda.empty_cache(); continue
        attn_tensor, ts_tensor, kept_layers = res    # attn_tensor [L,H,1,n_vid]; ts_tensor [L,H,1,n_ts]

        # 时间戳注意力按帧聚合 -> [L,H,T] (每帧的时间戳 token 注意力求和)
        ts_by_frame = None
        if ts_tensor is not None and ts_frame_map:
            L, Hh = ts_tensor.shape[0], ts_tensor.shape[1]
            fmap = torch.tensor(ts_frame_map)
            agg = torch.zeros(L, Hh, T, dtype=torch.float32)
            tsf = ts_tensor[:, :, 0, :].float()      # [L,H,n_ts]
            for ti in range(T):
                mask = (fmap == ti)
                if mask.any():
                    agg[:, :, ti] = tsf[:, :, mask].sum(-1)
            ts_by_frame = agg.half()

        qid = s['qa_id']; pt_path = samples_dir / f"{qid}.pt"
        save_obj = {'attn_lasttoken_to_video': attn_tensor, 'layers': kept_layers}
        if ts_by_frame is not None:
            save_obj['attn_lasttoken_to_timestamp'] = ts_by_frame   # [L,H,T] 时间戳版 TAD
        torch.save(save_obj, pt_path)
        all_meta.append({
            'sample_id': qid, 'source': 'charades_sta', 'video_id': s['video_id'],
            'video_path': vp, 'query': s['query'], 'duration': duration,
            'gt_start': s['start'], 'gt_end': s['end'],
            'pred_start': ps, 'pred_end': pe, 'pred_iou': iou, 'raw_output': out_text.strip(),
            'seq_len': seq_len, 'last_token_pos': seq_len - 1,
            'video_grid_thw': [T, H, W], 'n_video_tokens': n_vid,
            'has_timestamp_tad': ts_by_frame is not None,
            'layers': kept_layers, 'pt_file': str(pt_path),
        })
        del inputs, gen, attn_tensor
        torch.cuda.empty_cache()
        if (idx + 1) % 10 == 0 or idx == 0:
            eta = (time.time() - t0) / (idx + 1) * (total - idx - 1)
            print(f"[{idx+1}/{total}] {qid} iou={iou:.2f} pred=[{ps},{pe}] grid=[{T},{H},{W}] nvid={n_vid} ETA={eta/60:.0f}min")

    hook.remove()
    meta_path = out_dir / ('metadata.json' if args.num_shards == 1 else f'metadata_shard{args.shard_id}.json')
    json.dump(all_meta, open(meta_path, 'w'), indent=2, ensure_ascii=False)
    print(f"\nDone! {len(all_meta)} samples -> {out_dir}")


if __name__ == "__main__":
    main()
    os._exit(0)
