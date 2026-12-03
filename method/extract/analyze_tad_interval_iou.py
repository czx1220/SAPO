#!/usr/bin/env python3
"""
TAD 区间定位质量: 固定区间提取方式(top-p 最小覆盖窗), 对比三种预处理下 TAD 区间 vs GT 的 IoU。

预处理三种:
  (A) raw       : 不丢 bin0, 不去先验
  (B) drop_bin0 : 丢首-bin attention sink 再归一化 (现用于 reward, DROP_SINK_BINS=1)
  (C) debias    : 丢 bin0 + 除以位置先验 (div-debias, 去"看开头"前重偏置)

区间提取: top-p 最小覆盖窗 (topp=0.5) —— 覆盖累计注意力质量 >= p 的最短连续帧窗 -> [s,e]秒。
口径与 ssl_attn_hook.attn_to_tad / reward_ssl_js._tad_interval 一致。

用法:
  python analyze_tad_interval_iou.py \
      --meta <ATTN_DIR>/metadata.json \
      --samples <ATTN_DIR>/samples \
      --prior <PRIOR_DIR>/charades_l28_prior_g40.npy --tag charades
"""
import argparse, glob, json
from pathlib import Path
import numpy as np, torch

TOPP = 0.5
BEST_LAYER = 28  # best layer, 单层不平均 (与 ssl_attn_hook / reward / extract_aligned 一致)


def tad_from_attn(attn, layers, T, drop_sink, prior):
    """attn [L,H,1,N], layers 层号列表 -> [T] 时间分布 (只用 BEST_LAYER=28, 不平均)。"""
    if BEST_LAYER in layers:
        li = layers.index(BEST_LAYER)
    else:
        li = min(range(len(layers)), key=lambda i: abs(layers[i] - BEST_LAYER))
    H = attn.shape[1]; N = attn.shape[-1]
    sp = N // T
    if sp == 0:
        return None
    a = attn.float()[li, :, 0, :sp * T].reshape(H, T, sp).sum(-1).mean(0).numpy()
    if drop_sink and T > 1:
        a = a.copy(); a[0] = 0.0
    if prior is not None and T >= 2:
        G = len(prior)
        pos = (np.arange(T) + 0.5) / T
        pri = np.interp(pos, (np.arange(G) + 0.5) / G, prior)
        pri = pri / (pri.sum() + 1e-12) * (a.sum() + 1e-12)
        a = a / (pri + 1e-6)
    s = a.sum()
    return a / s if s > 0 else np.ones(T) / T


def tad_interval(tad, dur, T, topp=TOPP):
    bd = dur / T; best = None
    for i in range(T):
        c = 0.0
        for j in range(i, T):
            c += tad[j]
            if c >= topp:
                w = j - i + 1
                if best is None or w < best[0]:
                    best = (w, i, j)
                break
    if best is None:
        return 0.0, dur
    _, i, j = best
    return i * bd, (j + 1) * bd


def iou(s, e, gs, ge):
    inter = max(0.0, min(e, ge) - max(s, gs))
    u = (e - s) + (ge - gs) - inter
    return inter / u if u > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True, help="metadata.json 或 shard glob")
    ap.add_argument("--samples", required=True)
    ap.add_argument("--prior", default=None)
    ap.add_argument("--tag", default="dataset")
    ap.add_argument("--topp", type=float, default=TOPP)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    if "*" in a.meta:
        meta = []
        for f in sorted(glob.glob(a.meta)): meta += json.load(open(f))
    else:
        meta = json.load(open(a.meta))
    prior = np.load(a.prior) if a.prior else None
    sdir = Path(a.samples)

    # 三种预处理: (drop_sink, use_prior)
    configs = [("A_raw", False, None),
               ("B_drop_bin0", True, None),
               ("C_debias", True, prior)]
    res = {k: {"iou": [], "pred_iou": []} for k, _, _ in configs}

    n_ok = 0
    for m in meta:
        T = m["video_grid_thw"][0]
        if T < 2 or m["duration"] <= 0:
            continue
        pt_path = sdir / (m["pt_file"].split("/")[-1])
        if not pt_path.exists():
            continue
        try:
            attn = torch.load(pt_path, map_location="cpu")["attn_lasttoken_to_video"]
        except Exception:
            continue
        layers = m["layers"]
        dur, gs, ge = m["duration"], m["gt_start"], m["gt_end"]
        for key, drop, pr in configs:
            tad = tad_from_attn(attn, layers, T, drop, pr)
            if tad is None:
                continue
            ts, te = tad_interval(tad, dur, T, a.topp)
            res[key]["iou"].append(iou(ts, te, gs, ge))
        res_key0 = configs[0][0]
        res[res_key0]["pred_iou"].append(m["pred_iou"])
        n_ok += 1

    lines = []
    lines.append(f"{'='*70}")
    lines.append(f"TAD 区间定位质量 [{a.tag}]  N={n_ok}  区间=top-p{a.topp}最小覆盖窗  层=L{BEST_LAYER}(best,单层)")
    lines.append(f"{'='*70}")
    # PTD (模型预测) 基线
    pv = np.array(res[configs[0][0]]["pred_iou"])
    lines.append(f"{'方法':<16}{'mIoU':>8}{'R@0.3':>8}{'R@0.5':>8}{'R@0.7':>8}")
    lines.append("-" * 70)
    lines.append(f"{'PTD(模型预测)':<16}{pv.mean():>8.3f}{np.mean(pv>=0.3):>8.3f}"
                 f"{np.mean(pv>=0.5):>8.3f}{np.mean(pv>=0.7):>8.3f}")
    lines.append("-" * 70)
    names = {"A_raw": "TAD-不丢bin0", "B_drop_bin0": "TAD-丢bin0", "C_debias": "TAD-丢bin0+去先验"}
    for key, _, _ in configs:
        v = np.array(res[key]["iou"])
        if len(v) == 0:
            continue
        lines.append(f"{names[key]:<16}{v.mean():>8.3f}{np.mean(v>=0.3):>8.3f}"
                     f"{np.mean(v>=0.5):>8.3f}{np.mean(v>=0.7):>8.3f}")
    lines.append("=" * 70)

    txt = "\n".join(lines)
    print(txt)
    out = a.out or f"<OUT_DIR>/tad_interval_iou_{a.tag}.txt"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(txt + "\n")
    print(f"\n保存: {out}")


if __name__ == "__main__":
    main()
