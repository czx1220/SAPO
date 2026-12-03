#!/usr/bin/env python3
"""严格选样: 保留 IoU(TAD_区间, GT) > IoU(PTD, GT) 的 case —— 即"注意力确实比预测更接近 GT"。
口径与 analyze_tad_interval_iou.py 完全一致 (C_debias: 丢bin0 + 除先验, top-p0.5 窗, L28)。
选样用 GT 验证"注意力更好"(离线 curation, GT 版); 训练奖励仍无-GT。
对照无-GT 版选样见 select_js_topk_nogt.py (按 JS(PTD,TAD) top-k, 部署口径)。

⚠️ 必须在【训练集】上运行, 测试集留作 held-out 评测; 在测试集上选样=数据泄漏。
输出: 选中 sample_id 列表 + 从全集过滤出的 verl **train** parquet (val 不动)。
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch, pandas as pd

# analyze_tad_interval_iou.py 现位于同级 ../extract/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "extract"))
from analyze_tad_interval_iou import tad_from_attn, tad_interval, iou, TOPP


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", choices=["train", "test"])
    ap.add_argument("--meta", default="<ATTN_TRAIN_DIR>/metadata.json")
    ap.add_argument("--samples", default="<ATTN_TRAIN_DIR>/samples")
    ap.add_argument("--prior", default="<PRIOR_DIR>/charades_l28_prior_g40.npy")
    ap.add_argument("--src_verl", default="<VERL_TRAIN_FULL>")     # 全集 train, 从中过滤
    ap.add_argument("--out_verl", default="<VERL_TRAIN_SELECTED>")  # 选样后
    ap.add_argument("--topp", type=float, default=TOPP)
    ap.add_argument("--margin", type=float, default=0.0)    # 严格>: tad_iou > pred_iou + margin
    a = ap.parse_args()

    # ---- split 护栏: release 必须训练集 ----
    print(f"[SPLIT] {a.split.upper()}")
    if a.split == "test" or any("test" in str(p).lower() for p in (a.meta, a.samples, a.src_verl)):
        print("⚠️  test split / 路径含 'test' —— 会造成数据泄漏! release 只允许训练集选样。")
        if a.split == "test":
            sys.exit("拒绝: --split test。请用训练集重跑。")

    meta = json.load(open(a.meta))

    prior = np.load(a.prior)
    sdir = Path(a.samples)

    rows = []
    n_ok = 0
    for m in meta:
        T = m["video_grid_thw"][0]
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
        rows.append({"sample_id": str(m["sample_id"]), "tad_iou": tad_iou,
                     "pred_iou": pred_iou, "gap": tad_iou - pred_iou})
        n_ok += 1

    df = pd.DataFrame(rows)
    sel = df[df["gap"] > a.margin]
    print(f"{'='*60}")
    print(f"选样: IoU(TAD,GT) > IoU(PTD,GT) + {a.margin}   (口径 C_debias, top-p{a.topp}, L28)")
    print(f"{'='*60}")
    print(f"全量可算: {n_ok}")
    print(f"选中(TAD>PTD): {len(sel)}  ({len(sel)/n_ok:.1%})")
    print(f"  选中集: mean TAD_IoU={sel['tad_iou'].mean():.3f}  PTD_IoU={sel['pred_iou'].mean():.3f}  gap={sel['gap'].mean():.3f}")
    print(f"  全量:   mean TAD_IoU={df['tad_iou'].mean():.3f}  PTD_IoU={df['pred_iou'].mean():.3f}")
    # 被淘汰的 (PTD>=TAD): 预测已不差, 学注意力反而可能变差
    rej = df[df["gap"] <= a.margin]
    print(f"淘汰(PTD>=TAD): {len(rej)}  其中 PTD 已很准(pred_iou>=0.5)的占: {np.mean(rej['pred_iou']>=0.5):.1%}")

    # 从全集 verl(train) 过滤 train; val 原样拷贝
    src = Path(a.src_verl); out = Path(a.out_verl); out.mkdir(parents=True, exist_ok=True)
    sel_ids = set(sel["sample_id"])
    df.to_csv(out / "tad_vs_pred_iou_full.csv", index=False)
    (out / "selected_sample_ids.txt").write_text("\n".join(sorted(sel_ids)))

    tr = pd.read_parquet(src / "charades_ssl_train.parquet")
    keep = tr["extra_info"].apply(lambda ei: str(ei.get("sample_id")) in sel_ids)
    tr_sel = tr[keep].reset_index(drop=True)
    tr_sel.to_parquet(out / "charades_ssl_train.parquet")
    import shutil
    shutil.copy(src / "charades_ssl_val.parquet", out / "charades_ssl_val.parquet")
    print(f"\n保存: {out}/charades_ssl_train.parquet  ({len(tr_sel)} 条, 从 {len(tr)} 过滤)")
    print(f"      val 原样拷贝 ({len(pd.read_parquet(out/'charades_ssl_val.parquet'))} 条)")


if __name__ == "__main__":
    main()
