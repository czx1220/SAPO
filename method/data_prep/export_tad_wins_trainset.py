#!/usr/bin/env python3
"""
选出 TAD(注意力) 比 PTD(预测) 更准的样本, 用 TAD 区间当伪标签, 导成 Time-R1 训练集 jsonl。
口径: L22 单层 + 丢bin0 + 去先验 + top-p0.5 窗 (与 winrate 一致)。

用法:
  python export_tad_wins_trainset.py \
    --meta '<ATTN_TRAIN_DIR>/metadata_shard*.json' \
    --samples <ATTN_TRAIN_DIR>/samples \
    --prior <PRIOR_DIR>/timer1_official_charades_l22_prior_g40.npy --layer 22 \
    --source charades --out <OUT_DIR>/tad_wins/charades.jsonl
"""
import argparse, glob, json
from pathlib import Path
import numpy as np, torch

TOPP = 0.5

def tad_from_attn(attn, layers, T, layer, prior):
    li = layers.index(layer) if layer in layers else min(range(len(layers)), key=lambda i: abs(layers[i]-layer))
    H, N = attn.shape[1], attn.shape[-1]; sp = N // T
    if sp == 0: return None
    a = attn.float()[li, :, 0, :sp*T].reshape(H, T, sp).sum(-1).mean(0).numpy()
    if T > 1: a = a.copy(); a[0] = 0.0
    if prior is not None and T >= 2:
        G = len(prior); pos = (np.arange(T)+0.5)/T
        pri = np.interp(pos, (np.arange(G)+0.5)/G, prior); pri = pri/(pri.sum()+1e-12)*(a.sum()+1e-12)
        a = a/(pri+1e-6)
    s = a.sum(); return a/s if s > 0 else np.ones(T)/T

def tad_interval(tad, dur, T, topp=TOPP):
    bd = dur/T; best = None
    for i in range(T):
        c = 0.0
        for j in range(i, T):
            c += tad[j]
            if c >= topp:
                w = j-i+1
                if best is None or w < best[0]: best = (w, i, j)
                break
    if best is None: return 0.0, dur
    _, i, j = best; return i*bd, (j+1)*bd

def iou(s, e, gs, ge):
    inter = max(0.0, min(e,ge)-max(s,gs)); u = (e-s)+(ge-gs)-inter
    return inter/u if u > 0 else 0.0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True); ap.add_argument("--samples", required=True)
    ap.add_argument("--prior", required=True); ap.add_argument("--layer", type=int, default=22)
    ap.add_argument("--source", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--min_margin", type=float, default=0.0, help="TAD_iou-PTD_iou 至少领先多少才选")
    a = ap.parse_args()
    meta = []
    for f in sorted(glob.glob(a.meta)): meta += json.load(open(f))
    prior = np.load(a.prior); sdir = Path(a.samples)
    rows = []
    for m in meta:
        T = m["video_grid_thw"][0]
        if T < 2 or m["duration"] <= 0: continue
        pt = sdir / m["pt_file"].split("/")[-1]
        if not pt.exists(): continue
        try: attn = torch.load(pt, map_location="cpu")["attn_lasttoken_to_video"]
        except Exception: continue
        tad = tad_from_attn(attn, m["layers"], T, a.layer, prior)
        if tad is None: continue
        dur, gs, ge = m["duration"], m["gt_start"], m["gt_end"]
        ts, te = tad_interval(tad, dur, T)
        tio = iou(ts, te, gs, ge); pio = m["pred_iou"]
        rows.append((m, dur, gs, ge, ts, te, tio, pio))
    wins = [r for r in rows if r[6] > r[7] + a.min_margin]
    wins.sort(key=lambda r: -(r[6]-r[7]))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for (m, dur, gs, ge, ts, te, tio, pio) in wins:
            rec = {
                "source": a.source,
                "video_id": m["video_id"],
                "video_path": m["video_path"],
                "query": m["query"],
                "duration": round(dur, 2),
                "tad_pseudo_label": [round(ts, 2), round(te, 2)],   # 伪标签=注意力区间
                "gt": [round(gs, 2), round(ge, 2)],                 # 真值(仅参考/评估)
                "pred": [m["pred_start"], m["pred_end"]],
                "tad_iou": round(tio, 4), "pred_iou": round(pio, 4),
                "margin": round(tio - pio, 4),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tio_arr = np.array([r[6] for r in wins])
    strong = int((tio_arr >= 0.5).sum())
    print(f"[{a.source}] 总可用={len(rows)}  TAD胜(margin>{a.min_margin})={len(wins)}  "
          f"其中TAD_iou>=0.5={strong}  伪标签平均tad_iou={tio_arr.mean():.3f}")
    print(f"  -> {a.out}")

if __name__ == "__main__":
    main()
