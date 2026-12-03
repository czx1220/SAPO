#!/usr/bin/env python3
"""
InternVL3 注意力提取 (Charades-STA, 纯视觉)。

与 Qwen 系差异 (已核对 remote modeling_internvl_chat / config):
  1. LLM = Qwen2ForCausalLM (标准 1D RoPE, 无 M-RoPE, 无 q/k norm) —— hook 内核最简单。
  2. 视觉 token = <IMG_CONTEXT> (id via tokenizer), 非 video_token_id。
  3. 每帧 = 1 tile = num_image_token=256 token = 16x16 空间网格 (448/14*0.5)。
     视频 prompt: "Frame-1: <image>\nFrame-2: <image>...\n{question}",
     每个 <image> 展开成 256 个 <IMG_CONTEXT>。T 帧 -> key_positions reshape (T, 256)。
  4. 视频抽帧复用 cv2 (与 Qwen 系口径一致, 公平对比), 每帧 resize 448 + ImageNet 归一化。

用法:
    CUDA_VISIBLE_DEVICES=0 python extract_attention_internvl_charades.py \
        --layers 14,18,20,22,24,26 --limit 20
"""
import argparse, json, math, os, time
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F

PROJECT_DIR = Path(__file__).resolve().parent.parent.parent
import importlib.util
_spec = importlib.util.spec_from_file_location(
    "ext_vl", str(PROJECT_DIR / "extract_attention_vl_charades.py"))
_ext = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_ext)
load_video_frames = _ext.load_video_frames      # cv2 抽帧 (RGB np array [N,H,W,3])
get_video_duration = _ext.get_video_duration
build_prompt = _ext.build_prompt
extract_time_span = _ext.extract_time_span
compute_iou = _ext.compute_iou

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def frames_to_pixel_values(frames, size=448):
    """[N,H,W,3] uint8 RGB -> [N,3,448,448] normalized (ImageNet)。每帧 1 tile。"""
    t = torch.from_numpy(frames).float().permute(0, 3, 1, 2) / 255.0   # [N,3,H,W]
    t = F.interpolate(t, size=(size, size), mode='bicubic', align_corners=False)
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (t - mean) / std


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]; x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, position_ids, unsqueeze_dim=1):
    # transformers 4.37 口径: cos/sin 是 [max_seq, dim], 用 position_ids 索引
    cos = cos[position_ids].unsqueeze(unsqueeze_dim)
    sin = sin[position_ids].unsqueeze(unsqueeze_dim)
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


class InternVLAttentionHook:
    """InternVL(Qwen2 LLM, transformers 4.37) self_attn hook: prefill last-token -> IMG_CONTEXT 注意力。
    4.37 版 Qwen2Attention 无外部 position_embeddings, 内部用 module.rotary_emb + position_ids。"""

    def __init__(self, target_layers, num_heads, num_kv_heads, head_dim):
        self.target_layers = set(target_layers)
        self.num_heads = num_heads; self.num_kv_heads = num_kv_heads; self.head_dim = head_dim
        self.query_pos = None; self.key_positions = None; self.scores = {}; self.handles = []

    def hook_fn(self, layer_idx):
        def fn(module, args, kwargs, output):
            hidden = kwargs.get('hidden_states', args[0] if args else None)
            position_ids = kwargs.get('position_ids')
            if hidden is None:
                return
            bsz, seq_len, _ = hidden.shape
            if seq_len <= 1 or self.key_positions is None:
                return
            if position_ids is None:
                position_ids = torch.arange(seq_len, device=hidden.device).unsqueeze(0)
            q = module.q_proj(hidden).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            k = module.k_proj(hidden).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = module.v_proj(hidden).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            cos, sin = module.rotary_emb(v, seq_len=seq_len)
            q, k = apply_rotary_pos_emb(q, k, cos, sin, position_ids)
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


def get_llm_layers(model):
    # InternVLChatModel.language_model = Qwen2ForCausalLM; .model.layers
    lm = model.language_model
    m = getattr(lm, 'model', lm)
    return m.layers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_path', default='<MODEL_ROOT>/InternVL3-2B')
    ap.add_argument('--qa_json', default='<TEST_ANNO>')
    ap.add_argument('--video_dir', default='<TEST_VIDEO_DIR>')
    ap.add_argument('--output_dir', default='<ATTN_TEST_DIR>')
    ap.add_argument('--layers', default='14,18,20,22,24,26')
    ap.add_argument('--limit', type=int, default=300)
    ap.add_argument('--max_new_tokens', type=int, default=64)
    ap.add_argument('--max_frames', type=int, default=32)   # InternVL 视频帧数, 每帧256token, 控制序列长度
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

    print(f"Loading InternVL3 from {args.model_path} ...")
    from transformers import AutoModel, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True, use_fast=False)
    model = AutoModel.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, trust_remote_code=True, low_cpu_mem_usage=True,
    ).to("cuda").eval()

    num_image_token = model.num_image_token          # 256
    spatial = num_image_token                          # 每帧 token 数 = 16x16
    img_context_id = tokenizer.convert_tokens_to_ids('<IMG_CONTEXT>')
    lc = model.config.llm_config
    num_heads = lc.num_attention_heads
    num_kv_heads = lc.num_key_value_heads
    head_dim = lc.hidden_size // num_heads
    layers = get_llm_layers(model)
    device = next(model.parameters()).device
    print(f"heads={num_heads} kv={num_kv_heads} head_dim={head_dim} "
          f"num_image_token={num_image_token} img_context_id={img_context_id} n_layers={len(layers)}")

    hook = InternVLAttentionHook(attn_layers, num_heads, num_kv_heads, head_dim)
    hook.register(layers)

    IMG_START, IMG_END, IMG_CTX = '<img>', '</img>', '<IMG_CONTEXT>'
    all_meta = []; t0 = time.time(); total = len(remaining)
    for idx, s in enumerate(remaining):
        vp = s['video_full_path']
        if not os.path.exists(vp):
            print(f"[{idx+1}/{total}] SKIP no video: {vp}"); continue
        try:
            duration = get_video_duration(vp)
            frames = load_video_frames(vp, fps=2.0, max_frames=args.max_frames)
            pixel_values = frames_to_pixel_values(frames).to(device, dtype=torch.bfloat16)
        except Exception as e:
            print(f"[{idx+1}/{total}] SKIP load: {e}"); continue
        Tf = pixel_values.shape[0]                    # 帧数

        # 构造 InternVL 视频 prompt: Frame-i: <img>...ctx...</img>
        prompt = build_prompt(duration, s['query'])
        frame_prefix = ''.join(
            f"Frame-{i+1}: {IMG_START}{IMG_CTX * num_image_token}{IMG_END}\n" for i in range(Tf))
        # 用 internvl2_5 chat template 的 USER/ASSISTANT
        query = (f"<|im_start|>system\n你是一个有用的助手。<|im_end|>\n"
                 f"<|im_start|>user\n{frame_prefix}{prompt}<|im_end|>\n<|im_start|>assistant\n")
        model.img_context_token_id = img_context_id
        inputs = tokenizer(query, return_tensors='pt').to(device)

        ids = inputs['input_ids'][0].tolist()
        video_positions = [i for i, t in enumerate(ids) if t == img_context_id]
        n_vid = Tf * num_image_token
        if len(video_positions) != n_vid:
            print(f"[{idx+1}/{total}] SKIP ctx tok {len(video_positions)}!={n_vid}"); continue

        seq_len = len(ids)
        hook.reset(); hook.query_pos = seq_len - 1; hook.key_positions = video_positions
        try:
            with torch.no_grad():
                gen = model.generate(pixel_values=pixel_values, input_ids=inputs['input_ids'],
                                     attention_mask=inputs['attention_mask'],
                                     max_new_tokens=args.max_new_tokens, do_sample=False)
        except Exception as e:
            print(f"[{idx+1}/{total}] SKIP generate: {e}"); torch.cuda.empty_cache(); continue

        out_text = tokenizer.decode(gen[0], skip_special_tokens=True)
        # 取 assistant 之后
        if 'assistant' in out_text: out_text = out_text.split('assistant')[-1]
        ps, pe = extract_time_span(out_text, duration)
        iou = compute_iou(ps, pe, s['start'], s['end'])
        res = hook.get_results()
        if res is None:
            print(f"[{idx+1}/{total}] SKIP no attn"); torch.cuda.empty_cache(); continue
        attn_tensor, kept_layers = res

        qid = s['qa_id']; pt_path = samples_dir / f"{qid}.pt"
        torch.save({'attn_lasttoken_to_video': attn_tensor, 'layers': kept_layers}, pt_path)
        all_meta.append({
            'sample_id': qid, 'source': 'charades_sta', 'video_id': s['video_id'],
            'video_path': vp, 'query': s['query'], 'duration': duration,
            'gt_start': s['start'], 'gt_end': s['end'],
            'pred_start': ps, 'pred_end': pe, 'pred_iou': iou, 'raw_output': out_text.strip()[:200],
            'seq_len': seq_len, 'last_token_pos': seq_len - 1,
            'video_grid_thw': [Tf, 16, 16], 'n_video_tokens': n_vid, 'spatial_per_frame': spatial,
            'layers': kept_layers, 'pt_file': str(pt_path),
        })
        del inputs, gen, attn_tensor, pixel_values
        torch.cuda.empty_cache()
        if (idx + 1) % 10 == 0 or idx == 0:
            eta = (time.time() - t0) / (idx + 1) * (total - idx - 1)
            print(f"[{idx+1}/{total}] {qid} iou={iou:.2f} pred=[{ps},{pe}] frames={Tf} nvid={n_vid} ETA={eta/60:.0f}min")

    hook.remove()
    meta_path = out_dir / ('metadata.json' if args.num_shards == 1 else f'metadata_shard{args.shard_id}.json')
    json.dump(all_meta, open(meta_path, 'w'), indent=2, ensure_ascii=False)
    print(f"\nDone! {len(all_meta)} samples -> {out_dir}")


if __name__ == "__main__":
    main()
    os._exit(0)
