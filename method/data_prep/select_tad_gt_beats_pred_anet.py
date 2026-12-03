#!/usr/bin/env python3
"""ActivityNet 版严格选样: 保留 IoU(TAD区间,GT) > IoU(PTD,GT) 的 case。
口径与 analyze_tad_interval_iou.py 一致 (C_debias: 丢bin0+除先验, top-p0.5窗, L28)。
从有注意力的**训练集**样本里选, 输出选中行 jsonl (供 prepare_verl_data.py 建 verl)。
⚠️ 必须训练集; 测试集选样=泄漏。对照无-GT 版见 select_js_topk_nogt.py。
"""
import argparse, json, glob, sys
from pathlib import Path
import numpy as np, torch

# analyze_tad_interval_iou.py 现位于同级 ../extract/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "extract"))
from analyze_tad_interval_iou import tad_from_attn, tad_interval, iou, TOPP


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", choices=["train", "test"])
    ap.add_argument("--meta_glob", default="<ATTN_TRAIN_DIR>/metadata_shard*.json")
    ap.add_argument("--samples", default="<ATTN_TRAIN_DIR>/samples")
    ap.add_argument("--prior", default="<PRIOR_DIR>/activitynet_l28_prior_g40.npy")
    ap.add_argument("--out_jsonl", default="<OUT_DIR>/selected.jsonl")
    ap.add_argument("--topp", type=float, default=TOPP)
    ap.add_argument("--margin", type=float, default=0.0)
    a = ap.parse_args()

    print(f"[SPLIT] {a.split.upper()}")
    if a.split == "test" or any("test" in str(p).lower() for p in (a.meta_glob, a.samples)):
        print("⚠️  test split / 路径含 'test' —— 会造成数据泄漏! release 只允许训练集选样。")
        if a.split == "test":
            sys.exit("拒绝: --split test。请用训练集重跑。")

    meta = []
    for f in sorted(glob.glob(a.meta_glob)):
        meta += json.load(open(f))
    prior = np.load(a.prior)
    sdir = Path(a.samples)

    rows, sel_rows = [], []
    n_ok = 0
    for m in meta:
        gt = m.get("video_grid_thw")
        T = int(gt[0]) if gt else 0
        if T < 2 or m["duration"] <= 0:
            continue
        pt = sdir / m["pt_file"].split("/")[-1]
        if not pt.exists():
            continue
        try:
            attn = torch.load(pt, map_location="cpu")["attn_lasttoken_to_video"]
        except Exception:
            continue
        tad = tad_from_attn(attn, m["layers"], T, True, prior)   # C_debias
        if tad is None:
            continue
        ts, te = tad_interval(tad, m["duration"], T, a.topp)
        tad_iou = iou(ts, te, m["gt_start"], m["gt_end"])
        pred_iou = float(m["pred_iou"])
        rows.append((tad_iou, pred_iou))
        n_ok += 1
        if tad_iou - pred_iou > a.margin:
            sel_rows.append(m)

    tv = np.array([r[0] for r in rows]); pv = np.array([r[1] for r in rows])
    st = np.array([r[0] for r in rows if r[0]-r[1] > a.margin])
    sp = np.array([r[1] for r in rows if r[0]-r[1] > a.margin])
    print(f"{'='*60}")
    print(f"ActivityNet 选样: IoU(TAD,GT) > IoU(PTD,GT)+{a.margin}  (C_debias, top-p{a.topp}, L28)")
    print(f"{'='*60}")
    print(f"可算: {n_ok}")
    print(f"选中(TAD>PTD): {len(sel_rows)}  ({len(sel_rows)/n_ok:.1%})")
    print(f"  选中集: TAD_IoU={st.mean():.3f}  PTD_IoU={sp.mean():.3f}  gap={(st-sp).mean():.3f}")
    print(f"  全量:   TAD_IoU={tv.mean():.3f}  PTD_IoU={pv.mean():.3f}")
    if len(st):
        g = st - sp
        print(f"  gap 分位: P25={np.percentile(g,25):.3f} P50={np.percentile(g,50):.3f} P75={np.percentile(g,75):.3f}")

    outp = Path(a.out_jsonl); outp.parent.mkdir(parents=True, exist_ok=True)
    with open(outp, "w") as f:
        for m in sel_rows:
            f.write(json.dumps(m) + "\n")
    print(f"\n选中 {len(sel_rows)} 行 -> {outp}")


if __name__ == "__main__":
    main()
