#!/usr/bin/env python3
"""
Qwen3-VL 注意力提取 (ActivityNet Captions, 纯视觉)。
复用: activitynet 数据加载(decord/ffprobe/展平) + qwen3vl_charades 的 Qwen3-VL hook + video_metadata。

用法:
    CUDA_VISIBLE_DEVICES=0 python extract_attention_qwen3vl_activitynet.py \
        --layers 20,24,26,28,30,32 --limit 4000
"""
import argparse, json, os, time
from pathlib import Path
import numpy as np, torch
from PIL import Image
from transformers.video_utils import VideoMetadata

PROJECT_DIR = Path(__file__).resolve().parent.parent.parent
import importlib.util

def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, str(PROJECT_DIR / rel))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

_anet = _load("ext_anet", "extract_attention_vl_activitynet.py")
_q3 = _load("ext_q3", "extract_attention_qwen3vl_charades.py")
load_video_frames = _anet.load_video_frames          # decord, 返回 (frames[N,H,W,3], native_fps)
get_video_duration = _anet.get_video_duration
resolve_video_path = _anet.resolve_video_path
build_prompt = _anet.build_prompt
extract_time_span = _anet.extract_time_span
compute_iou = _anet.compute_iou
Qwen3VLAttentionHook = _q3.Qwen3VLAttentionHook
get_text_layers = _q3.get_text_layers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_path', default='<MODEL_ROOT>/Qwen3-VL-4B-Instruct')
    ap.add_argument('--qa_json', default='<TEST_ANNO>')
    ap.add_argument('--video_dir', default='<TEST_VIDEO_DIR>')
    ap.add_argument('--output_dir', default='<ATTN_TEST_DIR>')
    ap.add_argument('--layers', default='20,24,26,28,30,32')
    ap.add_argument('--limit', type=int, default=4000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--max_new_tokens', type=int, default=64)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--num_shards', type=int, default=1)
    ap.add_argument('--shard_id', type=int, default=0)
    args = ap.parse_args()

    attn_layers = [int(x) for x in args.layers.split(',')]
    # 展平 + 采样 (与 activitynet 脚本同口径, 同 seed => 同一 4000)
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
    samples.sort(key=lambda s: s['video_id'])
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
    else:
        remaining = samples
    if not remaining:
        print("All done!"); return

    print(f"Loading Qwen3-VL from {args.model_path} ...", flush=True)
    from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    tokenizer = processor.tokenizer
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa", low_cpu_mem_usage=True,
    ).to("cuda").eval()
    cfg = model.config; tc = getattr(cfg, 'text_config', cfg)
    num_heads = tc.num_attention_heads; num_kv_heads = tc.num_key_value_heads
    head_dim = getattr(tc, 'head_dim', None) or tc.hidden_size // num_heads
    video_token_id = cfg.video_token_id; merge = cfg.vision_config.spatial_merge_size
    layers = get_text_layers(model); device = next(model.parameters()).device
    print(f"heads={num_heads} kv={num_kv_heads} head_dim={head_dim} n_layers={len(layers)}", flush=True)

    hook = Qwen3VLAttentionHook(attn_layers, num_heads, num_kv_heads, head_dim)
    hook.register(layers)

    all_meta = []; t0 = time.time(); total = len(remaining)
    cache_vid = None; cache_frames = None; cache_dur = None
    for idx, s in enumerate(remaining):
        vp = s['video_full_path']
        if not vp or not os.path.exists(vp):
            continue
        try:
            if s['video_id'] != cache_vid:
                cache_frames, _ = load_video_frames(vp, fps=2.0, max_frames=120)
                cache_dur = get_video_duration(vp, fallback=s['duration_json'])
                cache_vid = s['video_id']
            frames, duration = cache_frames, cache_dur
            frames_pil = [Image.fromarray(f) for f in frames]
        except Exception as e:
            print(f"[{idx+1}/{total}] SKIP load: {e}", flush=True); continue
        if duration <= 0:
            continue

        prompt = build_prompt(duration, s['query'])
        conv = [{"role": "user", "content": [{"type": "video", "video": frames_pil},
                                             {"type": "text", "text": prompt}]}]
        try:
            text = processor.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
            Nf = len(frames_pil); samp_fps = Nf / duration if duration > 0 else 2.0
            meta = VideoMetadata(total_num_frames=Nf, fps=samp_fps,
                                 frames_indices=list(range(Nf)), duration=duration)
            inputs = processor(text=[text], videos=[frames_pil], return_tensors="pt",
                               do_sample_frames=False, video_metadata=[meta]).to(device)
        except Exception as e:
            print(f"[{idx+1}/{total}] SKIP process: {e}", flush=True); continue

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
            print(f"[{idx+1}/{total}] SKIP generate: {e}", flush=True); torch.cuda.empty_cache(); continue
        out_text = tokenizer.decode(gen[0][seq_len:], skip_special_tokens=True)
        ps, pe = extract_time_span(out_text, duration)
        iou = compute_iou(ps, pe, s['start'], s['end'])
        res = hook.get_results()
        if res is None:
            torch.cuda.empty_cache(); continue
        attn_tensor, ts_tensor, kept_layers = res    # Qwen3-VL get_results 返回 (vid, ts, layers)
        qid = s['qa_id']
        torch.save({'attn_lasttoken_to_video': attn_tensor, 'layers': kept_layers}, samples_dir / f"{qid}.pt")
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
            print(f"[{idx+1}/{total}] {qid} iou={iou:.2f} pred=[{ps},{pe}] grid=[{T},{H},{W}] ETA={eta/60:.0f}min", flush=True)

    hook.remove()
    meta_path = out_dir / ('metadata.json' if args.num_shards == 1 else f'metadata_shard{args.shard_id}.json')
    json.dump(all_meta, open(meta_path, 'w'), indent=2, ensure_ascii=False)
    print(f"\nDone! {len(all_meta)} samples -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
    os._exit(0)
