#!/usr/bin/env python3
"""
Qwen2.5-VL 评测 Video-MME (vLLM, 纯视频输入 video-only)
任务：给定视频 + 多选题(4 选项),让模型选出正确字母,算准确率。

骨架参考 eval_charades_vl_vllm.py:复用 vLLM 加载 / 抽帧 / 预取 / 断点续跑,
差异在:prompt(多选题)、解析(抽 A/B/C/D 字母)、指标(accuracy,按 duration/task_type 分组)。

用法:
    python eval_videomme_vl_vllm.py --model_path <ckpt> --output_dir results/<model>/videomme
    python eval_videomme_vl_vllm.py --limit 5      # 跑5条测试
"""

import argparse
import json
import os
import re
import subprocess
import time
from collections import OrderedDict, deque, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq  # 用 pyarrow 读 parquet, 绕开 numpy2.x 下坏掉的 pandas

os.environ["PATH"] = os.environ.get('PATH', '')  # 假定 ffprobe 已在 PATH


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
        # 长视频:截断到 max_frames 后均匀采样(Video-MME 长视频靠这里做固定帧覆盖)
        num_frames = min(num_frames, max_frames, total_frames)
        indices = np.linspace(0, total_frames - 1, num_frames, dtype=int).tolist()
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
    cap.release()
    if not frames:
        raise ValueError(f"No frames extracted: {video_path}")
    h, w = frames[0].shape[:2]
    if h * w > max_pixels:
        import math
        scale = math.sqrt(max_pixels / (h * w))
        new_h = max(int(h * scale / 28) * 28, 28)
        new_w = max(int(w * scale / 28) * 28, 28)
        frames = [cv2.resize(f, (new_w, new_h)) for f in frames]
    return np.array(frames)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Qwen2.5-VL on Video-MME (vLLM, video-only)")
    parser.add_argument('--model_path', type=str,
                        default='<MODEL_ROOT>/Qwen2.5-VL-3B-Instruct')
    parser.add_argument('--parquet', type=str,
                        default='<TEST_ANNO>')
    parser.add_argument('--video_dir', type=str,
                        default='<TEST_VIDEO_DIR>')
    parser.add_argument('--output_dir', type=str,
                        default='<OUT_DIR>/qwen25vl3b/videomme')
    parser.add_argument('--max_frames', type=int, default=120)
    parser.add_argument('--fps', type=float, default=2.0)
    parser.add_argument('--max_pixels', type=int, default=50176)
    parser.add_argument('--min_pixels', type=int, default=3136)
    parser.add_argument('--max_new_tokens', type=int, default=16)
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--tp', type=int, default=1)
    parser.add_argument('--gpu_memory_utilization', type=float, default=0.9)
    return parser.parse_args()


def build_prompt(question, options):
    """Video-MME 官方多选 prompt(video-only)。options 已自带 'A.' 'B.' 前缀。"""
    opt_text = "\n".join(options)
    return (
        "Select the best answer to the following multiple-choice question based on the video. "
        "Respond with only the letter (A, B, C, or D) of the correct option.\n\n"
        f"{question}\n{opt_text}\n"
        "The best answer is:"
    )


def extract_answer(output):
    """从模型输出里抽出 A/B/C/D。优先匹配 'answer is X'/'(X)'/开头字母,否则取首个孤立字母。"""
    if not output:
        return None
    s = output.strip()
    # "The best answer is C" / "answer: C" / "(C)"
    m = re.search(r'answer\s*(?:is|:)?\s*[\(\[]?\s*([ABCD])', s, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    # 开头就是字母,如 "C" / "C." / "C)"
    m = re.match(r'\s*[\(\[]?\s*([ABCD])\b', s)
    if m:
        return m.group(1).upper()
    # 兜底:首个孤立的 A-D
    m = re.search(r'\b([ABCD])\b', s)
    if m:
        return m.group(1).upper()
    return None


def main():
    args = parse_args()

    rows = pq.ParquetFile(args.parquet).read().to_pylist()  # 不走 ParquetDataset, 不触发 pandas-shim
    nvid = len({r['videoID'] for r in rows})
    print(f"Loaded {len(rows)} Video-MME QA samples ({nvid} videos)")

    samples = []
    for row in rows:
        samples.append({
            "question_id": str(row['question_id']),
            "videoID": str(row['videoID']),
            "duration": str(row['duration']),          # short/medium/long
            "domain": str(row['domain']),
            "sub_category": str(row['sub_category']),
            "task_type": str(row['task_type']),
            "question": str(row['question']),
            "options": list(row['options']),
            "answer": str(row['answer']).strip().upper(),
            "video_full_path": os.path.join(args.video_dir, f"{row['videoID']}.mp4"),
        })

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
                done_keys.add(r['question_id'])
        print(f"Found {len(done_keys)} existing results, will skip them")

    # 按视频分组(每个视频 3 道题,一起 batch)
    video_groups = OrderedDict()
    for sample in samples:
        if sample['question_id'] not in done_keys:
            vid = sample['videoID']
            video_groups.setdefault(vid, []).append(sample)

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
                return video_path, None, "Video not found"
            try:
                frames = load_video_frames(video_path, fps=args.fps,
                                           max_frames=args.max_frames, max_pixels=args.max_pixels)
                return video_path, frames, None
            except Exception as e:
                return video_path, None, str(e)

        video_ids_list = list(video_groups.keys())
        prefetch_depth = 4
        prefetch_executor = ThreadPoolExecutor(max_workers=prefetch_depth)

        prefetch_queue = deque()
        for i in range(min(prefetch_depth, len(video_ids_list))):
            vpath = video_groups[video_ids_list[i]][0]['video_full_path']
            prefetch_queue.append(prefetch_executor.submit(load_video_data, vpath))
        next_prefetch_idx = min(prefetch_depth, len(video_ids_list))

        def write_group_error(group, err):
            nonlocal processed
            for sample in group:
                result = {
                    "question_id": sample['question_id'], "videoID": sample['videoID'],
                    "duration": sample['duration'], "task_type": sample['task_type'],
                    "domain": sample['domain'],
                    "answer": sample['answer'], "pred": None, "correct": False,
                    "raw_output": err,
                }
                results_fp.write(json.dumps(result, ensure_ascii=False) + "\n")
                processed += 1
            results_fp.flush()

        for vid_idx, video_id in enumerate(video_ids_list):
            group = video_groups[video_id]

            future = prefetch_queue.popleft()
            queue_ready = sum(1 for f in prefetch_queue if f.done())
            queue_wait = not future.done()
            _, video_frames, load_error = future.result()

            if next_prefetch_idx < len(video_ids_list):
                vpath = video_groups[video_ids_list[next_prefetch_idx]][0]['video_full_path']
                prefetch_queue.append(prefetch_executor.submit(load_video_data, vpath))
                next_prefetch_idx += 1

            if load_error:
                print(f"[video {vid_idx+1}/{len(video_ids_list)}] LOAD ERROR: {load_error}")
                write_group_error(group, load_error)
                continue

            batch_inputs = []
            for sample in group:
                text = build_prompt(sample['question'], sample['options'])
                prompt = (
                    f"<|im_start|>system\n{default_system}<|im_end|>\n"
                    "<|im_start|>user\n<|vision_start|><|video_pad|><|vision_end|>"
                    f"{text}<|im_end|>\n"
                    f"<|im_start|>assistant\n"
                )
                batch_inputs.append({
                    "prompt": prompt,
                    "multi_modal_data": {"video": video_frames},
                    "mm_processor_kwargs": {
                        # 同时传 min/max_pixels,否则 vLLM 拼出残缺 size 触发 transformers 报错
                        # (详见 eval_charades_vl_vllm.py 注释 / patch_ckpt_config.py)
                        "min_pixels": args.min_pixels,
                        "max_pixels": args.max_pixels,
                    },
                })

            try:
                outputs = llm.generate(batch_inputs, sampling_params=sampling_params)
            except Exception as e:
                print(f"[video {vid_idx+1}/{len(video_ids_list)}] BATCH ERROR: {e}")
                write_group_error(group, str(e))
                continue

            batch_correct = 0
            for sample, output in zip(group, outputs):
                raw_output = output.outputs[0].text.strip()
                pred = extract_answer(raw_output)
                correct = (pred == sample['answer'])
                batch_correct += int(correct)
                result = {
                    "question_id": sample['question_id'], "videoID": sample['videoID'],
                    "duration": sample['duration'], "task_type": sample['task_type'],
                    "domain": sample['domain'],
                    "answer": sample['answer'], "pred": pred, "correct": correct,
                    "raw_output": raw_output,
                }
                results_fp.write(json.dumps(result, ensure_ascii=False) + "\n")
                processed += 1

            results_fp.flush()
            elapsed = time.time() - start_time
            avg_time = elapsed / processed
            eta = avg_time * (total_remaining - processed)
            print(f"[video {vid_idx+1}/{len(video_ids_list)}] {video_id} "
                  f"batch={len(group)} acc={batch_correct}/{len(group)} "
                  f"done={processed}/{total_remaining} ETA={eta/60:.0f}min "
                  f"queue={queue_ready}/{len(prefetch_queue)}{' WAIT' if queue_wait else ''}")

        prefetch_executor.shutdown(wait=False)
        results_fp.close()

    # ===== 汇总:总体 + 按 duration + 按 task_type =====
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
    n_correct = sum(1 for r in all_results if r['correct'])
    n_parse_fail = sum(1 for r in all_results if r['pred'] is None)
    overall_acc = n_correct / total if total else 0

    def group_acc(key):
        buckets = defaultdict(lambda: [0, 0])  # key -> [correct, total]
        for r in all_results:
            b = buckets[r[key]]
            b[1] += 1
            b[0] += int(r['correct'])
        return {k: {"acc": c / n if n else 0, "n": n} for k, (c, n) in sorted(buckets.items())}

    model_name = Path(args.model_path).name
    summary = {
        "model": model_name,
        "engine": "vLLM",
        "benchmark": "Video-MME",
        "input_mode": "video-only",
        "max_frames": args.max_frames,
        "total": total,
        "parse_fail": n_parse_fail,
        "overall_acc": overall_acc,
        "acc_by_duration": group_acc("duration"),
        "acc_by_task_type": group_acc("task_type"),
    }

    with open(summary_file, 'w') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*60}")
    print(f"Video-MME Results ({model_name}, vLLM, video-only, {args.max_frames}f)")
    print(f"{'='*60}")
    print(f"Total: {total}  (parse_fail={n_parse_fail})")
    print(f"Overall Acc: {overall_acc:.2%}")
    print("By duration:")
    for k, v in summary["acc_by_duration"].items():
        print(f"  {k:8s}: {v['acc']:.2%}  (n={v['n']})")
    print("By task_type:")
    for k, v in summary["acc_by_task_type"].items():
        print(f"  {k:24s}: {v['acc']:.2%}  (n={v['n']})")
    print(f"\nResults: {results_file}")
    print(f"Summary: {summary_file}")


if __name__ == "__main__":
    from vllm import LLM, SamplingParams
    main()
    os._exit(0)
