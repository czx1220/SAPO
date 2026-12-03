#!/usr/bin/env python3
"""
Time-R1-7B 注意力/预测提取 —— 严格对齐官方 Time-R1 评测口径。

与旧版 (extract_attention_vl_*) 的差异, 全部改成官方:
  ① prompt: 官方 r1 TG prompt (含 <think> CoT), 不告诉时长
  ② 视频加载: 官方 process_vision_info_v3 (decord 带时间戳 + total_pixels 预算 + max_frames=768)
  ③ fps 传进 processor -> second_per_grid_ts -> 时间维 M-RoPE 编码真实秒 (timestamp-aware)
  ④ max_new_tokens=256 (装下思考)
  ⑤ 答案解析: 官方 "X to Y" / <answer>

TAD hook 不变 (prefill 最后 prompt token -> video 的注意力); 因为传了 fps, hook 读到的
position_embeddings 已是 timestamp-aware, 所以 TAD 也是官方口径。

用法:
  CUDA_VISIBLE_DEVICES=0 python extract_attention_timer1_official.py \
      --dataset charades --limit 60 --output_dir <OUT_DIR>/smoke   # 冒烟
"""
import argparse, json, math, os, re, sys, time
from pathlib import Path
import numpy as np, torch
import decord

PROJECT_DIR = Path(__file__).resolve().parent.parent.parent

# ---- 官方 smart_nframes + 每帧像素预算 (对齐 src/utils/vision_process.py) ----
FPS = 2.0; FPS_MIN_FRAMES = 4; FPS_MAX_FRAMES = 768; FRAME_FACTOR = 2
VIDEO_MAX_PIXELS = 768 * 28 * 28; VIDEO_MIN_PIXELS = 16 * 28 * 28
OFFICIAL_TOTAL_PIXELS = 3584 * 28 * 28

def official_nframes(total, vfps, fps=FPS):
    n = total / vfps * fps
    n = min(min(max(n, FPS_MIN_FRAMES), FPS_MAX_FRAMES), total)
    return max(int(n // FRAME_FACTOR * FRAME_FACTOR), FRAME_FACTOR)

def official_max_pixels(nframes):
    return int(max(min(VIDEO_MAX_PIXELS, OFFICIAL_TOTAL_PIXELS / nframes * FRAME_FACTOR),
                   int(VIDEO_MIN_PIXELS * 1.05)))

R1_TG_PROMPT = (
    'To accurately pinpoint the event "{}" in the video, determine the precise time period of the event.\n\n'
    'Output your thought process within the <think> </think> tags, including analysis with either specific '
    'time ranges (xx.xx to xx.xx) in <timestep> </timestep> tags.\n\n'
    'Then, provide the start and end times (in seconds, precise to two decimal places) in the format '
    '"start time to end time" within the <answer> </answer> tags. For example: "12.54 to 17.83".'
)
# ---- 官方答案解析 ----
def extract_answer(s):
    m = re.findall(r"(\d+\.?\d*) (to|and) (\d+\.?\d*)", s)
    if not m:
        am = re.search(r"<answer>(.*?)</answer>", s, re.S)
        if am:
            m2 = re.findall(r"(\d+\.?\d*) (to|and) (\d+\.?\d*)", am.group(1))
            if m2:
                return float(m2[-1][0]), float(m2[-1][2])
        return None, None
    last = m[-1]
    try:
        return float(last[0]), float(last[2])
    except ValueError:
        return None, None


def clip_span(ps, pe, dur):
    if ps is None or pe is None:
        return None, None
    ps = max(0, min(ps, dur)); pe = max(0, min(pe, dur))
    if ps > pe: ps, pe = pe, ps
    return ps, pe


def compute_iou(ps, pe, gs, ge):
    if ps is None or pe is None:
        return 0.0
    inter = max(0.0, min(pe, ge) - max(ps, gs)); union = (pe - ps) + (ge - gs) - inter
    return inter / union if union > 0 else 0.0


# ---- M-RoPE + 注意力 hook (与旧版一致) ----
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
            del q, k, q_slice, k_slice, scores
        return fn

    def register(self, layers):
        for li in self.target_layers:
            self.handles.append(layers[li].self_attn.register_forward_hook(self.hook_fn(li), with_kwargs=True))

    def remove(self):
        for h in self.handles: h.remove()
        self.handles.clear()

    def reset(self): self.scores = {}

    def get_results(self):
        if not self.scores: return None
        ls = sorted(self.scores.keys())
        return torch.stack([self.scores[l] for l in ls]), ls


def get_text_layers(model):
    m = model.model
    if hasattr(m, 'language_model') and hasattr(m.language_model, 'layers'):
        return m.language_model.layers
    if hasattr(m, 'layers'):
        return m.layers
    raise RuntimeError("no layers")


# ---- 数据加载 ----
def load_charades(qa_json, video_dir, limit):
    samples = json.load(open(qa_json))
    out = []
    for i, s in enumerate(samples):
        out.append({'qa_id': f"{s['video_id']}_{i}", 'video_id': s['video_id'],
                    'vp': os.path.join(video_dir, s['video_path']),
                    'query': s['query'], 'start': s['start'], 'end': s['end']})
    return out[:limit] if limit else out


def resolve_anet(video_dir, vid):
    for ext in ('mp4', 'mkv', 'webm'):
        p = os.path.join(video_dir, f"{vid}.{ext}")
        if os.path.exists(p): return p
    return os.path.join(video_dir, f"{vid}.mp4")


def load_activitynet(qa_json, video_dir, limit, seed=0):
    raw = json.load(open(qa_json))
    samples = []
    for v in raw:
        vid = v['video_id']; dj = float(v.get('duration', 0) or 0)
        for sent, (gs, ge) in zip(v['sentences'], v['timestamps']):
            samples.append({'video_id': vid, 'query': sent.strip(),
                            'start': float(gs), 'end': float(ge), 'duration_json': dj})
    for i, s in enumerate(samples):
        s['qa_id'] = f"{s['video_id']}_{i}"
    rng = np.random.default_rng(seed)
    if limit and limit < len(samples):
        idx = rng.choice(len(samples), size=limit, replace=False)
        samples = [samples[i] for i in sorted(idx.tolist())]
    samples.sort(key=lambda s: s['video_id'])
    for s in samples:
        s['vp'] = resolve_anet(video_dir, s['video_id'])
    return samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_path', default='<MODEL_ROOT>/Time-R1-7B')
    ap.add_argument('--dataset', choices=['charades', 'activitynet'], required=True)
    ap.add_argument('--qa_json', default=None)
    ap.add_argument('--video_dir', default=None)
    ap.add_argument('--output_dir', required=True)
    ap.add_argument('--layers', default='14,18,20,22,24,26')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--max_new_tokens', type=int, default=256)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--eval_only', action='store_true', help='只测mIoU: 跳过注意力hook和.pt, 只官方生成+算IoU')
    ap.add_argument('--num_shards', type=int, default=1)
    ap.add_argument('--shard_id', type=int, default=0)
    args = ap.parse_args()

    attn_layers = [int(x) for x in args.layers.split(',')]
    if args.dataset == 'charades':
        qa = args.qa_json or '<TEST_ANNO>'
        vd = args.video_dir or '<TEST_VIDEO_DIR>'
        samples = load_charades(qa, vd, args.limit)
    else:
        qa = args.qa_json or '<TEST_ANNO>'
        vd = args.video_dir or '<TEST_VIDEO_DIR>'
        samples = load_activitynet(qa, vd, args.limit, args.seed)

    if args.num_shards > 1:
        samples = [s for i, s in enumerate(samples) if i % args.num_shards == args.shard_id]
    print(f"[{args.dataset}] shard {args.shard_id}/{args.num_shards}: {len(samples)} samples (layers={attn_layers})", flush=True)

    out_dir = Path(args.output_dir); sdir = out_dir / 'samples'; sdir.mkdir(parents=True, exist_ok=True)
    if args.resume:
        done = {p.stem for p in sdir.glob('*.pt')}
        # eval_only 不写 .pt: 已完成样本看 results.jsonl 里的 qid -> 直接跳过
        rj = out_dir / 'results.jsonl'
        if rj.exists():
            with open(rj) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        done.add(json.loads(line)['qid'])
        samples = [s for s in samples if s['qa_id'] not in done]
        print(f"resume: {len(done)} done, {len(samples)} remaining", flush=True)
    if not samples:
        print("all done"); return

    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    processor = AutoProcessor.from_pretrained(args.model_path, use_fast=True)
    processor.tokenizer.padding_side = "left"
    tok = processor.tokenizer
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa", low_cpu_mem_usage=True
    ).to("cuda").eval()
    cfg = model.config; tc = getattr(cfg, 'text_config', cfg)
    num_heads = tc.num_attention_heads; num_kv = tc.num_key_value_heads
    head_dim = getattr(tc, 'head_dim', tc.hidden_size // num_heads)
    rope = getattr(tc, 'rope_scaling', None) or getattr(cfg, 'rope_scaling', {})
    mrope = rope['mrope_section']; vtid = cfg.video_token_id; merge = cfg.vision_config.spatial_merge_size
    layers = get_text_layers(model); device = next(model.parameters()).device
    print(f"heads={num_heads} kv={num_kv} head_dim={head_dim} mrope={mrope} vtid={vtid} merge={merge} nL={len(layers)}", flush=True)

    hook = AttentionHook(attn_layers, num_heads, num_kv, head_dim, mrope)
    if not args.eval_only:
        hook.register(layers)

    # 单卡时即时 append 每条结果到 results.jsonl (schema 与 build_timer1_summary 一致),
    # 断了也不丢; resume 已按 results.jsonl 的 qid 过滤, 不会重复. 分 shard 时不能同写一个文件.
    rj_live = open(out_dir / 'results.jsonl', 'a') if args.num_shards == 1 else None

    meta_all = []; t0 = time.time(); tot = len(samples); n_think = 0
    for idx, s in enumerate(samples):
        if not os.path.exists(s['vp']):
            print(f"[{idx+1}/{tot}] SKIP no video {s['vp']}", flush=True); continue
        vfps = None
        for _try in range(4):   # avcodec_open2 EAGAIN 瞬时错误(多任务并发解码), 重试; 真·坏视频立即跳
            try:
                vr = decord.VideoReader(s['vp']); total_f = len(vr); vfps = vr.get_avg_fps()
                del vr
                if vfps <= 0 or total_f <= 0:
                    raise ValueError("bad video meta")
                break
            except Exception as e:
                transient = 'temporarily unavailable' in str(e).lower()
                if _try == 3 or not transient:
                    print(f"[{idx+1}/{tot}] SKIP meta: {e}", flush=True); vfps = None; break
                time.sleep(0.5 + _try)
        if vfps is None:
            continue
        vid_dur = total_f / vfps
        nf = official_nframes(total_f, vfps)
        maxpx = official_max_pixels(nf)
        messages = [
            {"role": "system", "content": [{"type": "text", "text": "You are a helpful assistant."}]},
            {"role": "user", "content": [
                {"type": "video", "video": s['vp']},
                {"type": "text", "text": R1_TG_PROMPT.format(s['query'])}]},
        ]
        inputs = None
        for _try in range(4):   # swscaler EAGAIN 瞬时错误, 重试
            try:
                inputs = processor.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True, return_dict=True,
                    return_tensors="pt", num_frames=nf,
                    size={"shortest_edge": VIDEO_MIN_PIXELS, "longest_edge": maxpx},
                ).to(device)
                break
            except Exception as e:
                if _try == 3:
                    print(f"[{idx+1}/{tot}] SKIP proc(x4): {e}", flush=True); torch.cuda.empty_cache()
                else:
                    time.sleep(0.5 + _try)
        if inputs is None:
            continue

        ids = inputs['input_ids'][0].tolist()
        vgt = inputs.get('video_grid_thw')
        if vgt is None:
            print(f"[{idx+1}/{tot}] SKIP no vgt", flush=True); continue
        T, H, W = [int(x) for x in vgt[0].tolist()]
        n_vid = T * (H // merge) * (W // merge)
        if not args.eval_only:
            vpos = [i for i, t in enumerate(ids) if t == vtid]
            if not vpos or len(vpos) < n_vid:
                print(f"[{idx+1}/{tot}] SKIP vtok", flush=True); continue
            hook.reset(); hook.query_pos = len(ids) - 1; hook.key_positions = vpos[:n_vid]

        seq_len = len(ids)
        spg = inputs.get('second_per_grid_ts')
        try:
            with torch.no_grad():
                gen = model.generate(**inputs, max_new_tokens=args.max_new_tokens,
                                     do_sample=False, use_cache=True)
        except Exception as e:
            print(f"[{idx+1}/{tot}] SKIP gen: {e}", flush=True); torch.cuda.empty_cache(); continue

        out = tok.decode(gen[0][seq_len:], skip_special_tokens=True)
        dur = s.get('duration_json') or vid_dur   # charades 用 decord 真时长, anet 用 json 时长
        ps, pe = extract_answer(out); ps, pe = clip_span(ps, pe, dur)
        iou = compute_iou(ps, pe, s['start'], s['end'])
        if '</think>' in out or '<think>' in out: n_think += 1

        if not args.eval_only:
            res = hook.get_results()
            if res is None:
                print(f"[{idx+1}/{tot}] SKIP no attn", flush=True); torch.cuda.empty_cache(); continue
            attn_tensor, kept = res
            torch.save({'attn_lasttoken_to_video': attn_tensor, 'layers': kept}, sdir / f"{s['qa_id']}.pt")
        else:
            kept = attn_layers
        meta_all.append({
            'sample_id': s['qa_id'], 'source': args.dataset, 'video_id': s['video_id'],
            'video_path': s['vp'], 'query': s['query'],
            'duration': dur, 'gt_start': s['start'], 'gt_end': s['end'],
            'pred_start': ps, 'pred_end': pe, 'pred_iou': iou, 'raw_output': out[:600],
            'seq_len': seq_len, 'video_grid_thw': [T, H, W], 'n_video_tokens': n_vid,
            'second_per_grid_ts': (spg.tolist() if hasattr(spg, 'tolist') else spg),
            'n_frames': nf, 'layers': kept, 'pt_file': str(sdir / f"{s['qa_id']}.pt"),
        })
        del inputs, gen; torch.cuda.empty_cache()
        if rj_live is not None:
            rj_live.write(json.dumps({
                'qid': s['qa_id'], 'pred': [ps, pe], 'gt': [s['start'], s['end']],
                'iou': float(iou), 'raw_output': out[:600],
            }, ensure_ascii=False) + '\n')
            rj_live.flush()
        if idx < 5 or (idx + 1) % 10 == 0:
            eta = (time.time() - t0) / (idx + 1) * (tot - idx - 1)
            print(f"[{idx+1}/{tot}] {s['qa_id']} iou={iou:.2f} pred=[{ps},{pe}] gt=[{s['start']:.1f},{s['end']:.1f}] "
                  f"grid=[{T},{H},{W}] nvid={n_vid} spg={meta_all[-1]['second_per_grid_ts']} think={'Y' if ('think' in out) else 'N'} ETA={eta/60:.0f}m", flush=True)
            if idx < 3:
                print("   OUT:", repr(out[:220]), flush=True)
    hook.remove()
    if rj_live is not None:
        rj_live.close()

    mp = out_dir / ('metadata.json' if args.num_shards == 1 else f'metadata_shard{args.shard_id}.json')
    if args.resume and mp.exists():
        old = json.load(open(mp)); oid = {m['sample_id'] for m in old}
        old.extend(m for m in meta_all if m['sample_id'] not in oid); meta_all = old
    json.dump(meta_all, open(mp, 'w'), indent=2, ensure_ascii=False)
    ious = np.array([m['pred_iou'] for m in meta_all]) if meta_all else np.array([0.])
    print(f"\nDone! {len(meta_all)} samples -> {out_dir}", flush=True)
    print(f"含<think>={n_think}/{tot}  PTD mIoU(累计)={ious.mean():.3f} R@0.5={np.mean(ious>=0.5):.3f}", flush=True)


if __name__ == "__main__":
    main(); os._exit(0)
