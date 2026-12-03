#!/usr/bin/env python3
"""
InternVL3 注意力提取 (ActivityNet Captions)。
复用: activitynet 数据加载(decord/ffprobe/展平) + internvl_charades 的 InternVL hook/prompt。
用独立 conda 环境 internvl (transformers 4.37) 跑:
  CUDA_VISIBLE_DEVICES=0 python  # 用 InternVL 专用 conda 环境 extract_attention_internvl_activitynet.py --limit 4000
"""
import argparse, json, os, time
from pathlib import Path
import numpy as np, torch
from PIL import Image
import importlib.util

PROJECT_DIR = Path(__file__).resolve().parent.parent.parent

def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, str(PROJECT_DIR / rel))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

_anet = _load("ext_anet", "extract_attention_vl_activitynet.py")
_iv = _load("ext_iv", "extract_attention_internvl_charades.py")
load_video_frames = _anet.load_video_frames          # decord, 返回 (frames, native_fps)
get_video_duration = _anet.get_video_duration
resolve_video_path = _anet.resolve_video_path
build_prompt = _anet.build_prompt
extract_time_span = _anet.extract_time_span
compute_iou = _anet.compute_iou
frames_to_pixel_values = _iv.frames_to_pixel_values
InternVLAttentionHook = _iv.InternVLAttentionHook
get_llm_layers = _iv.get_llm_layers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_path', default='<MODEL_ROOT>/InternVL3-2B')
    ap.add_argument('--qa_json', default='<TEST_ANNO>')
    ap.add_argument('--video_dir', default='<TEST_VIDEO_DIR>')
    ap.add_argument('--output_dir', default='<ATTN_TEST_DIR>')
    ap.add_argument('--layers', default='14,18,20,22,24,26')
    ap.add_argument('--limit', type=int, default=4000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--max_new_tokens', type=int, default=64)
    ap.add_argument('--max_frames', type=int, default=16)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--num_shards', type=int, default=1)
    ap.add_argument('--shard_id', type=int, default=0)
    args = ap.parse_args()

    attn_layers = [int(x) for x in args.layers.split(',')]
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

    print(f"Loading InternVL3 from {args.model_path} ...", flush=True)
    from transformers import AutoModel, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True, use_fast=False)
    model = AutoModel.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, trust_remote_code=True, low_cpu_mem_usage=True,
    ).to("cuda").eval()
    num_image_token = model.num_image_token
    img_context_id = tokenizer.convert_tokens_to_ids('<IMG_CONTEXT>')
    lc = model.config.llm_config
    num_heads = lc.num_attention_heads; num_kv_heads = lc.num_key_value_heads
    head_dim = lc.hidden_size // num_heads
    layers = get_llm_layers(model); device = next(model.parameters()).device
    print(f"heads={num_heads} kv={num_kv_heads} head_dim={head_dim} num_image_token={num_image_token} n_layers={len(layers)}", flush=True)

    hook = InternVLAttentionHook(attn_layers, num_heads, num_kv_heads, head_dim)
    hook.register(layers)

    IMG_START, IMG_END, IMG_CTX = '<img>', '</img>', '<IMG_CONTEXT>'
    all_meta = []; t0 = time.time(); total = len(remaining)
    cache_vid = None; cache_frames = None; cache_dur = None
    for idx, s in enumerate(remaining):
        vp = s['video_full_path']
        if not vp or not os.path.exists(vp):
            continue
        try:
            if s['video_id'] != cache_vid:
                fr, _ = load_video_frames(vp, fps=2.0, max_frames=args.max_frames)
                cache_frames = fr
                cache_dur = get_video_duration(vp, fallback=s['duration_json'])
                cache_vid = s['video_id']
            frames, duration = cache_frames, cache_dur
            pixel_values = frames_to_pixel_values(frames).to(device, dtype=torch.bfloat16)
        except Exception as e:
            print(f"[{idx+1}/{total}] SKIP load: {e}", flush=True); continue
        if duration <= 0:
            continue
        Tf = pixel_values.shape[0]

        prompt = build_prompt(duration, s['query'])
        frame_prefix = ''.join(f"Frame-{i+1}: {IMG_START}{IMG_CTX * num_image_token}{IMG_END}\n" for i in range(Tf))
        query = (f"<|im_start|>system\n你是一个有用的助手。<|im_end|>\n"
                 f"<|im_start|>user\n{frame_prefix}{prompt}<|im_end|>\n<|im_start|>assistant\n")
        model.img_context_token_id = img_context_id
        inputs = tokenizer(query, return_tensors='pt').to(device)
        ids = inputs['input_ids'][0].tolist()
        video_positions = [i for i, t in enumerate(ids) if t == img_context_id]
        n_vid = Tf * num_image_token
        if len(video_positions) != n_vid:
            print(f"[{idx+1}/{total}] SKIP ctx {len(video_positions)}!={n_vid}", flush=True); continue

        seq_len = len(ids)
        hook.reset(); hook.query_pos = seq_len - 1; hook.key_positions = video_positions
        try:
            with torch.no_grad():
                gen = model.generate(pixel_values=pixel_values, input_ids=inputs['input_ids'],
                                     attention_mask=inputs['attention_mask'],
                                     max_new_tokens=args.max_new_tokens, do_sample=False)
        except Exception as e:
            print(f"[{idx+1}/{total}] SKIP generate: {e}", flush=True); torch.cuda.empty_cache(); continue

        out_text = tokenizer.decode(gen[0], skip_special_tokens=True)
        if 'assistant' in out_text: out_text = out_text.split('assistant')[-1]
        ps, pe = extract_time_span(out_text, duration)
        iou = compute_iou(ps, pe, s['start'], s['end'])
        res = hook.get_results()
        if res is None:
            torch.cuda.empty_cache(); continue
        attn_tensor, kept_layers = res
        qid = s['qa_id']; pt_path = samples_dir / f"{qid}.pt"
        torch.save({'attn_lasttoken_to_video': attn_tensor, 'layers': kept_layers}, pt_path)
        all_meta.append({
            'sample_id': qid, 'source': 'activitynet_captions', 'video_id': s['video_id'],
            'video_path': vp, 'query': s['query'], 'duration': duration,
            'gt_start': s['start'], 'gt_end': s['end'],
            'pred_start': ps, 'pred_end': pe, 'pred_iou': iou, 'raw_output': out_text.strip()[:200],
            'seq_len': seq_len, 'last_token_pos': seq_len - 1,
            'video_grid_thw': [Tf, 16, 16], 'n_video_tokens': n_vid, 'spatial_per_frame': num_image_token,
            'layers': kept_layers, 'pt_file': str(pt_path),
        })
        del inputs, gen, attn_tensor, pixel_values
        torch.cuda.empty_cache()
        if (idx + 1) % 20 == 0 or idx == 0:
            eta = (time.time() - t0) / (idx + 1) * (total - idx - 1)
            print(f"[{idx+1}/{total}] {qid} iou={iou:.2f} pred=[{ps},{pe}] frames={Tf} ETA={eta/60:.0f}min", flush=True)

    hook.remove()
    meta_path = out_dir / ('metadata.json' if args.num_shards == 1 else f'metadata_shard{args.shard_id}.json')
    json.dump(all_meta, open(meta_path, 'w'), indent=2, ensure_ascii=False)
    print(f"\nDone! {len(all_meta)} samples -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
