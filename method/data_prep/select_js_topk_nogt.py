#!/usr/bin/env python3
"""无-GT 高价值选样: 按 JS(PTD, TAD) top-k 选, **完全不使用 GT**。

依据: 注意力(TAD)与模型预测(PTD)的分歧 JS(PTD,TAD) 越大, 越可能是"注意力领先
预测"的高价值样本 (JS 与 lead 率单调正相关, 见论文选择器分析)。因此按 JS 降序取
top-frac 作为训练样本 —— 部署时只看模型内部量, 不碰任何标注。

口径与 analyze_tad_interval_iou.py 完全一致 (C_debias: L28 + 丢bin0 + 除先验, top-p0.5 窗):
  TAD  -> [T] 时间分布 (tad_from_attn)
  PTD  -> 模型预测区间 [pred_start, pred_end] 转高斯 [T]
  score = JS(PTD, TAD)   (越大越优先)

╔══════════════════════════════════════════════════════════════════════════╗
║ ⚠️  必须在【训练集】上运行 (e.g. charades_sta_train)。                        ║
║     测试集留作 held-out 评测, 严禁在测试集上选样/训练 —— 会造成数据泄漏。      ║
║     本脚本默认 --split train, 并在检测到路径含 'test' 时报警。                 ║
╚══════════════════════════════════════════════════════════════════════════╝

输出: 选中 sample_id 列表 + 从全集 verl **train** parquet 过滤出的子集 (val 不动)。

用法:
  python select_js_topk_nogt.py --split train \
      --meta     <ATTN_TRAIN_DIR>/metadata.json \
      --samples  <ATTN_TRAIN_DIR>/samples \
      --prior    <PRIOR_DIR>/charades_l28_prior_g40.npy \
      --src_verl <VERL_TRAIN_FULL> \
      --out_verl <VERL_TRAIN_SELECTED> \
      --train_parquet charades_ssl_train.parquet \
      --frac 0.5
"""
import argparse, glob, json, sys, shutil
from pathlib import Path
import numpy as np, torch, pandas as pd

# analyze_tad_interval_iou.py 现位于同级 ../extract/, 复用其固定口径 (L28 / top-p0.5 窗)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "extract"))
from analyze_tad_interval_iou import tad_from_attn, TOPP  # noqa: E402


def gaussian(s, e, dur, T, sr=0.15):
    """预测区间 [s,e] -> [T] 高斯分布 (PTD)。口径同 ablation/reward。"""
    bd = dur / T
    c = (np.arange(T) + 0.5) * bd
    center = (s + e) / 2.0
    w = max(e - s, bd)
    sig = w * sr + 1e-4
    d = np.exp(-0.5 * ((c - center) / sig) ** 2)
    return d / d.sum() if d.sum() > 0 else np.ones(T) / T


def js(p, q, eps=1e-8):
    p = np.asarray(p) + eps; q = np.asarray(q) + eps
    p /= p.sum(); q /= q.sum(); m = 0.5 * (p + q)
    kl = lambda a, b: float(np.sum(a * np.log(a / b)))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", choices=["train", "test"],
                    help="仅用于标注/护栏; release 必须 train")
    ap.add_argument("--meta", required=True, help="训练集注意力 metadata.json 或 shard glob")
    ap.add_argument("--samples", required=True)
    ap.add_argument("--prior", default=None, help="位置先验 .npy (去先验用, 由 build_position_prior.py 生成)")
    ap.add_argument("--src_verl", required=True, help="全集 verl 目录 (含 train/val parquet)")
    ap.add_argument("--out_verl", required=True, help="选样后 verl 输出目录")
    ap.add_argument("--train_parquet", default="charades_ssl_train.parquet")
    ap.add_argument("--val_parquet", default="charades_ssl_val.parquet")
    ap.add_argument("--frac", type=float, default=0.5, help="按 JS 降序取的比例 (top-k%)")
    a = ap.parse_args()

    # ---- split 护栏: release 必须训练集, 检测测试集路径直接拒绝 ----
    print("=" * 60)
    print(f"[SPLIT] 选样 split = {a.split.upper()}")
    leak = any("test" in str(p).lower() for p in (a.meta, a.samples, a.src_verl))
    if a.split == "test" or leak:
        print("⚠️  检测到 test split / 路径含 'test' —— 这会造成数据泄漏!")
        print("    AAAI release 只允许在训练集选样, 测试集留作 held-out 评测。")
        if a.split == "test":
            sys.exit("拒绝: --split test。请用训练集重跑。")
    print("=" * 60)

    meta = []
    if "*" in a.meta:
        for f in sorted(glob.glob(a.meta)): meta += json.load(open(f))
    else:
        meta = json.load(open(a.meta))
    prior = np.load(a.prior) if a.prior else None
    sdir = Path(a.samples)

    rows = []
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
        ps, pe = m.get("pred_start"), m.get("pred_end")
        if ps is None or pe is None:
            continue
        ptd = gaussian(float(ps), float(pe), m["duration"], T)
        rows.append({"sample_id": str(m["sample_id"]),
                     "js_ptd_tad": js(ptd, tad)})              # 无 GT

    df = pd.DataFrame(rows).sort_values("js_ptd_tad", ascending=False).reset_index(drop=True)
    k = max(1, int(round(len(df) * a.frac)))
    sel = df.iloc[:k]
    sel_ids = set(sel["sample_id"])
    print(f"无-GT 选样: JS(PTD,TAD) top-{a.frac:.0%}   N={len(df)} -> 选中 {k}")
    print(f"  选中集 mean JS={sel['js_ptd_tad'].mean():.4f}   全量 mean JS={df['js_ptd_tad'].mean():.4f}")

    # ---- 从全集 verl(train) 过滤; val 原样拷贝 ----
    src, out = Path(a.src_verl), Path(a.out_verl)
    out.mkdir(parents=True, exist_ok=True)
    tr = pd.read_parquet(src / a.train_parquet)
    id_col = "sample_id" if "sample_id" in tr.columns else tr.columns[0]
    tr_sel = tr[tr[id_col].astype(str).isin(sel_ids)]
    tr_sel.to_parquet(out / a.train_parquet)
    if (src / a.val_parquet).exists():
        shutil.copy(src / a.val_parquet, out / a.val_parquet)
    sel.to_csv(out / "selected_js_topk.csv", index=False)
    print(f"\n保存: {out}/{a.train_parquet}  ({len(tr_sel)} 条, 从 {len(tr)} 过滤)")
    print(f"      {out}/selected_js_topk.csv  (选中 id + JS)")


if __name__ == "__main__":
    main()
