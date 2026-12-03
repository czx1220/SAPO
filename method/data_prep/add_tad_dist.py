#!/usr/bin/env python3
"""给每条样本存**完整离线 debiased TAD 分布**(丢bin0+除先验的 T维向量)进 extra_info["tad"],
供"固定分布 + 散度(W1/JS)" reward 用(散度对完整 TAD 形状, 非区间)。
另存 pseudo_start/end(tad_interval, 仅供 IoU 辅助项/监控)。T 从离线 metadata 取真值。
读全集 verl parquet, 写带 tad 字段的 parquet(train/val)。

⚠️ 输入须为**训练集**构建的 verl 数据; 注意力提取也须来自训练集(勿用测试集, 泄漏)。

路径全为占位符, 按环境填写:
  <PRIOR_DIR>       位置先验 .npy 目录 (build_position_prior.py 生成)
  <ATTN_TRAIN_DIR>  训练集注意力提取目录 (metadata + samples/*.pt), 分数据集各一
  <TRAIN_DATA>      verl 数据根目录
"""
import sys, os, json, glob
from pathlib import Path
import pandas as pd, numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "extract"))
from analyze_tad_interval_iou import tad_from_attn, tad_interval  # noqa

# ---- 占位符: 按环境替换 ----
CHAR_PRIOR = np.load("<PRIOR_DIR>/charades_l28_prior_g40.npy")      # Charades 位置先验
ANET_PRIOR = np.load("<PRIOR_DIR>/activitynet_l28_prior_g40.npy")   # ActivityNet 位置先验
ATTN_CHAR = "<ATTN_TRAIN_DIR_CHARADES>"    # 训练集 Charades 注意力提取目录 (含 metadata.json + samples/)
ATTN_ANET = "<ATTN_TRAIN_DIR_ANET>"        # 训练集 ActivityNet 注意力提取目录 (含 metadata_shard*.json + samples/)
IN = "<TRAIN_DATA>/verl_full"              # 输入: 全集(训练集) verl 目录
OUT = "<TRAIN_DATA>/verl_taddist"          # 输出: 带 tad 字段的 verl 目录


def _load_T_map():
    m = {}
    cj = f"{ATTN_CHAR}/metadata.json"
    if os.path.exists(cj):
        for x in json.load(open(cj)):
            m[str(x["sample_id"])] = int(x["video_grid_thw"][0])
    for f in glob.glob(f"{ATTN_ANET}/metadata_shard*.json"):
        for x in json.load(open(f)):
            m[str(x["sample_id"])] = int(x["video_grid_thw"][0])
    return m
T_MAP = _load_T_map()


def compute_tad(sid, dur, T):
    T = T_MAP.get(sid, T)
    anet = sid.startswith("v_")
    attn_dir = ATTN_ANET if anet else ATTN_CHAR
    prior = ANET_PRIOR if anet else CHAR_PRIOR
    pt = f"{attn_dir}/samples/{sid}.pt"
    if not os.path.exists(pt) or T < 2 or dur <= 0:
        return None, None
    try:
        d = torch.load(pt, map_location="cpu")
        tad = tad_from_attn(d["attn_lasttoken_to_video"], list(d["layers"]), int(T), True, prior)  # 完整 debiased TAD [T]
        if tad is None:
            return None, None
        ia = tad_interval(tad, float(dur), int(T), 0.5)  # 仅辅助 IoU
        return tad.astype(np.float32), ia
    except Exception:
        return None, None


os.makedirs(OUT, exist_ok=True)
for split in ["train", "val"]:
    df = pd.read_parquet(f"{IN}/{split}.parquet")   # 输入 parquet 文件名以实际数据构建为准
    rows, ok, drop = [], 0, 0
    for i in range(len(df)):
        ei = dict(df.iloc[i]["extra_info"])
        tad, ia = compute_tad(str(ei["sample_id"]), ei.get("duration", 0), ei.get("T", 0))
        if tad is None:
            drop += 1; continue
        ei["tad"] = tad.tolist()                     # ← 完整分布(reward 主项对它算散度)
        ei["pseudo_start"], ei["pseudo_end"] = float(ia[0]), float(ia[1])  # 辅助 IoU
        ei["T"] = int(len(tad))
        r = df.iloc[i].to_dict(); r["extra_info"] = ei
        rows.append(r); ok += 1
    pd.DataFrame(rows).to_parquet(f"{OUT}/{split}.parquet")
    print(f"{split}: 保留 {ok} 丢 {drop}, tad 维度样例={len(rows[0]['extra_info']['tad']) if rows else '-'} -> {OUT}/{split}.parquet")
