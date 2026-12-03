#!/usr/bin/env python3
"""
把自监督训练集 charades_ssl_iou0to0.5.jsonl 转成 verl GRPO 需要的 parquet。

每行输出:
  - data_source : "charades_ssl"  (reward_fn_key, 也用于 verl 分组打印)
  - prompt      : [{"role":"user","content":"<video>" + 定位指令}]  (与 extract/eval 同一 prompt)
  - videos      : [{"video":"file://<abspath>.mp4","fps":2.0,"max_frames":120,"max_pixels":50176}]
                  (对齐 extract_attention_vl_charades 的采样, 让 rollout 行为贴近导出 TAD 时的基座)
  - reward_model: {"style":"rule","ground_truth":"[gt_s,gt_e]"}  (naive manager 需要此字段; reward 不用它算分)
  - extra_info  : {sample_id, duration, T, gt_start, gt_end, base_iou, index}
                  (无 tad: 现流程 reward 用实时 TAD, worker 每 rollout 现抓 L28 attention 算,
                   见 ssl_actor_worker.compute_log_prob_with_tad; parquet 不再存离线 TAD)

用法:
  python prepare_verl_data.py            # 全量 1059, 切 val=50
  python prepare_verl_data.py --n_val 50
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent.parent


def frozen_tad_from_pt(pt_file, layer, T, drop_sink=1):
    """从离线 .pt 的 last-token attention 取指定层 TAD [T](去 bin0 sink 归一化)。
    口径与 ssl_attn_hook.attn_to_tad / analyze_attn_guides_pred.tad_from_layer 一致。
    失败(文件缺/层缺/维度不整)返回 None -> worker 退化成只用实时 TAD。"""
    import torch
    try:
        d = torch.load(pt_file, map_location="cpu", weights_only=True)
        layers = list(d["layers"])
        if layer not in layers:
            return None
        li = layers.index(layer)
        attn = d["attn_lasttoken_to_video"]      # [L,H,1,n]
        n = attn.shape[-1]
        if T <= 0 or n % T != 0:
            return None
        sp = n // T
        a = attn[li].float()[:, 0, :].reshape(-1, T, sp).sum(-1).mean(0).numpy()  # [T] 头平均
        if drop_sink > 0 and T > drop_sink:
            a = a.copy(); a[:drop_sink] = 0.0
        s = a.sum()
        return (a / s).tolist() if s > 0 else None
    except Exception:
        return None


def build_prompt(duration, query, pct=False):
    if pct:
        # 百分比输出: 不告诉绝对时长, 让模型吐"占视频比例[0-100]"(尺度不变, 对齐注意力相对本质)
        return (
            f"Given the following event description, predict when this event occurs in the video, "
            f"expressed as a percentage of the total video duration (0 to 100).\n\n"
            f"Event description: {query}\n\n"
            f"Please respond with ONLY the start and end position in the format: [start, end]\n"
            f"For example: [40.0, 70.0]"
        )
    # 与 extract_attention_vl_charades.build_prompt 完全一致
    return (
        f"The video is {duration:.1f} seconds long. "
        f"Given the following event description, predict the start and end time (in seconds) when this event occurs in the video.\n\n"
        f"Event description: {query}\n\n"
        f"Please respond with ONLY the start and end time in the format: [start, end]\n"
        f"For example: [12.5, 25.3]"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", default=str(PROJECT_DIR / "<TRAINSET_DIR>/charades_ssl_iou0to0.5.jsonl"))
    ap.add_argument("--out_dir", default=str(PROJECT_DIR / "<TRAINSET_DIR>/verl"))
    ap.add_argument("--n_val", type=int, default=100, help="切出的验证条数(仅供训练中实时IoU信号; 最终评测你另跑全1059)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--max_frames", type=int, default=120)
    ap.add_argument("--max_pixels", type=int, default=50176)
    ap.add_argument("--min_pixels", type=int, default=3136, help="=4*28*28; 须<=max_pixels 否则 qwen_vl_utils 断言失败")
    ap.add_argument("--add_frozen_tad", action="store_true", help="从每样本 pt_file 灌入 base 冻结注意力 TAD (blend teacher 用)")
    ap.add_argument("--tad_layer", type=int, default=28)
    ap.add_argument("--pt_dir", default=None, help="覆盖 pt_file 所在目录(jsonl 里路径可能失效); 用 basename 拼接")
    ap.add_argument("--pct", action="store_true", help="百分比输出模式: prompt 让模型吐占时长比例[0-100](训练时须配 SSL_OUTPUT_PCT=1)")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.jsonl)]
    print(f"读入 {len(rows)} 条")

    out = []
    n_frozen_ok = 0
    for i, r in enumerate(rows):
        # v0/v2(Charades)带 video_grid_thw; v1(ActivityNet)为 None ->
        # T 仅存档用, worker reward 用 live tad.shape[0], 故缺失时置 0 占位不影响训练。
        gt = r.get("video_grid_thw")
        T = int(gt[0]) if gt else 0
        vp = os.path.abspath(r["video_path"])
        prompt_text = build_prompt(r["duration"], r["query"], pct=args.pct)
        extra = {
            "sample_id": r["sample_id"],
            "duration": float(r["duration"]),
            "T": T,
            "gt_start": float(r["gt_start"]),
            "gt_end": float(r["gt_end"]),
            "base_iou": float(r["pred_iou"]),   # 训练前贪心预测 IoU, 供 val 算 iou_gain 对比
            "index": i,
        }
        if args.add_frozen_tad:
            ptf = r.get("pt_file")
            if ptf and args.pt_dir:
                ptf = os.path.join(args.pt_dir, os.path.basename(ptf))
            ftad = frozen_tad_from_pt(ptf, args.tad_layer, T) if ptf else None
            extra["tad_frozen"] = ftad
            n_frozen_ok += int(ftad is not None)
        out.append({
            "data_source": "charades_ssl",
            "prompt": [{"role": "user", "content": "<video>" + prompt_text}],
            "videos": [{
                "video": f"file://{vp}",
                "fps": args.fps,
                "max_frames": args.max_frames,
                "max_pixels": args.max_pixels,
                "min_pixels": args.min_pixels,
            }],
            "reward_model": {"style": "rule",
                             "ground_truth": f"[{r['gt_start']}, {r['gt_end']}]"},
            "extra_info": extra,
        })
    print(f"有效 {len(out)} 条" + (f"; frozen TAD 成功 {n_frozen_ok}/{len(out)}" if args.add_frozen_tad else ""))

    # 训练用全部 1059 (最终 bench 也是全 1059); val 只是其中一个采样子集, 作训练中实时 IoU 信号(可与 train 重叠)
    rng = np.random.default_rng(args.seed)
    n_val = min(args.n_val, len(out))
    val_idx = rng.choice(len(out), size=n_val, replace=False)
    train = out                              # 全量
    val = [out[i] for i in sorted(val_idx.tolist())]

    os.makedirs(args.out_dir, exist_ok=True)
    train_path = os.path.join(args.out_dir, "charades_ssl_train.parquet")
    val_path = os.path.join(args.out_dir, "charades_ssl_val.parquet")
    pd.DataFrame(train).to_parquet(train_path)
    pd.DataFrame(val).to_parquet(val_path)
    print(f"train {len(train)} -> {train_path}")
    print(f"val   {len(val)} -> {val_path}")


if __name__ == "__main__":
    main()
