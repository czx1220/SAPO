#!/usr/bin/env python3
"""
Qwen2.5-Omni 评测 Charades-STA TVG (vLLM, 纯视频输入)
任务：给定视频和自然语言查询，定位对应的时间段

用法:
    python eval_qwen25omni_charades_sta_tvg_vllm_video_only.py                # 全量
    python eval_qwen25omni_charades_sta_tvg_vllm_video_only.py --limit 5      # 跑5条测试
"""

import argparse
import json
import math
import os
import re
import subprocess
import time
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from decord import VideoReader, cpu

os.environ["PATH"] = os.environ.get('PATH', '')  # 假定 ffprobe 已在 PATH


def load_video_frames(video_path, fps=2.0, max_frames=120, max_pixels=50176):
    # decord 帧精确解码 (对齐 extract 口径; cv2 的 POS_FRAMES seek 不准)
    vr = VideoReader(video_path, ctx=cpu(0), num_threads=2)
    total_frames = len(vr)
    native_fps = float(vr.get_avg_fps())
    if native_fps <= 0 or total_frames <= 0:
        raise ValueError(f"Invalid video: {video_path}")
    num_frames = int(total_frames / native_fps * fps)
    num_frames = max(num_frames, 4)
    if num_frames <= 20:
        step = native_fps / fps
        indices = [int(i * step) for i in range(num_frames) if int(i * step) < total_frames]
    else:
        num_frames = min(num_frames, max_frames, total_frames)
        indices = np.linspace(0, total_frames - 1, num_frames, dtype=int).tolist()
    frames = vr.get_batch(indices).asnumpy()   # [N,H,W,3] RGB
    h, w = frames.shape[1:3]
    if h * w > max_pixels:
        scale = math.sqrt(max_pixels / (h * w))
        new_h = max(int(h * scale / 28) * 28, 28)
        new_w = max(int(w * scale / 28) * 28, 28)
        frames = np.stack([
            np.asarray(Image.fromarray(f).resize((new_w, new_h), Image.BILINEAR))
            for f in frames])
    return np.array(frames)


def get_video_duration(video_path):
    try:
        result = subprocess.run(
            ['ffprobe', '-v', 'quiet', '-show_entries', 'format=duration',
             '-of', 'default=noprint_wrappers=1:nokey=1', video_path],
            capture_output=True, text=True, check=True)
        return float(result.stdout.strip())
    except Exception:
        return 0


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Qwen2.5-Omni on Charades-STA TVG (vLLM, video-only)")
    parser.add_argument('--model_path', type=str,
                        default='<MODEL_ROOT>/Qwen2.5-VL-3B-Instruct')
    parser.add_argument('--qa_json', type=str,
                        default='<TEST_ANNO>')
    parser.add_argument('--video_dir', type=str,
                        default='<TEST_VIDEO_DIR>')
    parser.add_argument('--output_dir', type=str,
                        default='<OUT_DIR>/charades_vl')
    parser.add_argument('--max_new_tokens', type=int, default=64)
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--tp', type=int, default=1)
    parser.add_argument('--gpu_memory_utilization', type=float, default=0.9)
    return parser.parse_args()


def build_prompt(duration, query):
    return (
        f"The video is {duration:.1f} seconds long. "
        f"Given the following event description, predict the start and end time (in seconds) when this event occurs in the video.\n\n"
        f"Event description: {query}\n\n"
        f"Please respond with ONLY the start and end time in the format: [start, end]\n"
        f"For example: [12.5, 25.3]"
    )


def extract_time_span(output, duration):
    output = output.strip()
    pattern = r'\[?\s*(\d+\.?\d*)\s*[,\s]+\s*(\d+\.?\d*)\s*\]?'
    match = re.search(pattern, output)
    if match:
        start = float(match.group(1))
        end = float(match.group(2))
        start = max(0, min(start, duration))
        end = max(0, min(end, duration))
        if start > end:
            start, end = end, start
        return start, end
    return None, None


def compute_iou(pred_start, pred_end, gt_start, gt_end):
    if pred_start is None or pred_end is None:
        return 0.0
    inter_start = max(pred_start, gt_start)
    inter_end = min(pred_end, gt_end)
    if inter_start >= inter_end:
        return 0.0
    intersection = inter_end - inter_start
    union = (pred_end - pred_start) + (gt_end - gt_start) - intersection
    if union <= 0:
        return 0.0
    return intersection / union


def main():
    args = parse_args()

    with open(args.qa_json, 'r') as f:
        samples = json.load(f)
    print(f"Loaded {len(samples)} TVG samples from Charades-STA")

    for i, s in enumerate(samples):
        s['qa_id'] = f"{s['video_id']}_{i}"
        s['video_full_path'] = os.path.join(args.video_dir, s['video_path'])

    if args.limit:
        samples = samples[:args.limit]
        print(f"Limited to {len(samples)} samples")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_file = output_dir / "results.jsonl"
    summary_file = output_dir / "summary.json"

    done_keys = set()
    if results_file.exists():
        with open(results_file, 'r') as f:
            for line in f:
                r = json.loads(line)
                done_keys.add(r['qa_id'])
        print(f"Found {len(done_keys)} existing results, will skip them")

    video_groups = OrderedDict()
    for sample in samples:
        if sample['qa_id'] not in done_keys:
            vid = sample['video_id']
            if vid not in video_groups:
                video_groups[vid] = []
            video_groups[vid].append(sample)

    total_remaining = sum(len(v) for v in video_groups.values())
    print(f"Remaining: {total_remaining} samples across {len(video_groups)} videos")

    if not total_remaining:
        print("All samples already processed!")
    else:
        print(f"Loading model from {args.model_path} with vLLM (tp={args.tp})...")
        llm = LLM(
            model=args.model_path,
            tensor_parallel_size=args.tp,
            gpu_memory_utilization=args.gpu_memory_utilization,
            trust_remote_code=True,
            limit_mm_per_prompt={"video": 1},
        )
        print("Model loaded!")

        sampling_params = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens)

        default_system = "You are a helpful assistant."

        results_fp = open(results_file, 'a')
        start_time = time.time()
        processed = 0

        def load_video_data(video_path):
            if not os.path.exists(video_path):
                return video_path, None, None, "Video not found"
            try:
                duration = get_video_duration(video_path)
                frames = load_video_frames(video_path, fps=2.0, max_frames=120)
                return video_path, duration, frames, None
            except Exception as e:
                return video_path, None, None, str(e)

        video_ids_list = list(video_groups.keys())
        prefetch_depth = 4
        prefetch_executor = ThreadPoolExecutor(max_workers=prefetch_depth)

        prefetch_queue = deque()
        for i in range(min(prefetch_depth, len(video_ids_list))):
            vpath = video_groups[video_ids_list[i]][0]['video_full_path']
            prefetch_queue.append(prefetch_executor.submit(load_video_data, vpath))
        next_prefetch_idx = min(prefetch_depth, len(video_ids_list))

        for vid_idx, video_id in enumerate(video_ids_list):
            group = video_groups[video_id]

            future = prefetch_queue.popleft()
            queue_ready = sum(1 for f in prefetch_queue if f.done())
            queue_wait = not future.done()
            _, duration, video_frames, load_error = future.result()

            if next_prefetch_idx < len(video_ids_list):
                vpath = video_groups[video_ids_list[next_prefetch_idx]][0]['video_full_path']
                prefetch_queue.append(prefetch_executor.submit(load_video_data, vpath))
                next_prefetch_idx += 1

            if load_error:
                print(f"[video {vid_idx+1}/{len(video_ids_list)}] LOAD ERROR: {load_error}")
                for sample in group:
                    result = {
                        "qa_id": sample['qa_id'], "video_id": video_id,
                        "query": sample['query'],
                        "duration": 0,
                        "gt_start": sample['start'], "gt_end": sample['end'],
                        "pred_start": None, "pred_end": None, "iou": 0.0,
                        "raw_output": load_error,
                    }
                    results_fp.write(json.dumps(result, ensure_ascii=False) + "\n")
                    processed += 1
                results_fp.flush()
                continue

            batch_inputs = []
            for sample in group:
                text = build_prompt(duration, sample['query'])
                prompt = (
                    f"<|im_start|>system\n{default_system}<|im_end|>\n"
                    "<|im_start|>user\n<|vision_start|><|video_pad|><|vision_end|>"
                    f"{text}<|im_end|>\n"
                    f"<|im_start|>assistant\n"
                )
                batch_inputs.append({
                    "prompt": prompt,
                    "multi_modal_data": {
                        "video": video_frames,
                    },
                    "mm_processor_kwargs": {
                        # 必须同时传 min_pixels + max_pixels: vLLM 会据此拼 size dict,
                        # 只传 max_pixels 会得到残缺的 size={'longest_edge':...},
                        # transformers 4.51.3 要求 shortest_edge/longest_edge 都在,否则报错。
                        "min_pixels": 3136,
                        "max_pixels": 50176,
                    },
                })

            try:
                outputs = llm.generate(batch_inputs, sampling_params=sampling_params)
            except Exception as e:
                print(f"[video {vid_idx+1}/{len(video_ids_list)}] BATCH ERROR: {e}")
                for sample in group:
                    result = {
                        "qa_id": sample['qa_id'], "video_id": video_id,
                        "query": sample['query'],
                        "duration": duration,
                        "gt_start": sample['start'], "gt_end": sample['end'],
                        "pred_start": None, "pred_end": None, "iou": 0.0,
                        "raw_output": str(e),
                    }
                    results_fp.write(json.dumps(result, ensure_ascii=False) + "\n")
                    processed += 1
                results_fp.flush()
                continue

            batch_ious = []
            for sample, output in zip(group, outputs):
                gt_start, gt_end = sample['start'], sample['end']
                raw_output = output.outputs[0].text.strip()
                pred_start, pred_end = extract_time_span(raw_output, duration)
                iou = compute_iou(pred_start, pred_end, gt_start, gt_end)
                batch_ious.append(iou)
                result = {
                    "qa_id": sample['qa_id'], "video_id": video_id,
                    "query": sample['query'],
                    "duration": duration,
                    "gt_start": gt_start, "gt_end": gt_end,
                    "pred_start": pred_start, "pred_end": pred_end,
                    "iou": iou, "raw_output": raw_output,
                }
                results_fp.write(json.dumps(result, ensure_ascii=False) + "\n")
                processed += 1

            results_fp.flush()
            elapsed = time.time() - start_time
            avg_time = elapsed / processed
            eta = avg_time * (total_remaining - processed)
            mean_batch_iou = sum(batch_ious) / len(batch_ious) if batch_ious else 0
            print(f"[video {vid_idx+1}/{len(video_ids_list)}] {video_id} "
                  f"batch={len(group)} mIoU={mean_batch_iou:.3f} "
                  f"done={processed}/{total_remaining} ETA={eta/60:.0f}min "
                  f"queue={queue_ready}/{len(prefetch_queue)}{' WAIT' if queue_wait else ''}")

        prefetch_executor.shutdown(wait=False)
        results_fp.close()

    all_results = []
    with open(results_file, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                all_results.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    total = len(all_results)
    ious = [r['iou'] for r in all_results]

    r_at_03 = sum(1 for iou in ious if iou >= 0.3) / total if total > 0 else 0
    r_at_05 = sum(1 for iou in ious if iou >= 0.5) / total if total > 0 else 0
    r_at_07 = sum(1 for iou in ious if iou >= 0.7) / total if total > 0 else 0
    mean_iou = sum(ious) / total if total > 0 else 0

    model_name = Path(args.model_path).name

    summary = {
        "model": model_name,
        "engine": "vLLM",
        "benchmark": "Charades-STA",
        "input_mode": "video-only",
        "total": total,
        "R@0.3": r_at_03,
        "R@0.5": r_at_05,
        "R@0.7": r_at_07,
        "mIoU": mean_iou,
    }

    with open(summary_file, 'w') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*60}")
    print(f"Charades-STA TVG Results ({model_name}, vLLM, video-only)")
    print(f"{'='*60}")
    print(f"Total: {total}")
    print(f"R@0.3: {r_at_03:.1%}")
    print(f"R@0.5: {r_at_05:.1%}")
    print(f"R@0.7: {r_at_07:.1%}")
    print(f"mIoU:  {mean_iou:.3f}")
    print(f"\nResults: {results_file}")
    print(f"Summary: {summary_file}")


if __name__ == "__main__":
    from vllm import LLM, SamplingParams
    main()
    os._exit(0)
