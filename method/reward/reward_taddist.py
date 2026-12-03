#!/usr/bin/env python3
"""固定**完整 TAD 分布** + 散度 reward(正确口径, 承接用户修正):
reward = -w_align*W1(PTD, TAD_full) + w_iou*IoU(pred, I_a) + format - lam*width
  * TAD_full: 离线 debiased(丢bin0+去先验)完整分布, 存在 extra_info["tad"](固定, 不漂移)
  * PTD: 预测区间 -> 高斯(bin 数 = len(tad), 用视频原生 T)
  * 散度对**完整形状**算(W1 主, 或 js); IoU(pred, I_a) 辅助, I_a=tad top-p0.5 窗(存 pseudo_start/end)
  * GT 仅 val 监控, 不进 reward
解析复用 reward_ssl_js._extract_time_span(支持 SSL_OUTPUT_PCT 百分比)。
"""
import os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from reward_ssl_js import _gaussian, _js, _w1, _iou, _extract_time_span  # noqa

PARSE_FAIL_REWARD = -1.0


def compute_score(data_source=None, solution_str=None, ground_truth=None, extra_info=None, **kwargs):
    ei = extra_info or {}
    dur = float(ei.get("duration", 0.0))
    tad = ei.get("tad")
    ps, pe = float(ei.get("pseudo_start", 0.0)), float(ei.get("pseudo_end", 0.0))
    gs, ge = float(ei.get("gt_start", 0.0)), float(ei.get("gt_end", 0.0))
    base_iou = float(ei.get("base_iou", 0.0))
    align = os.environ.get("SSL_ALIGN", "w1").lower()
    w_align = float(os.environ.get("SSL_W_ALIGN", "1.0"))
    w_iou = float(os.environ.get("SSL_W_IOU", "0.5"))
    fmt_bonus = float(os.environ.get("SSL_FORMAT_BONUS", "0.1"))
    lam = float(os.environ.get("SSL_WIDTH_LAMBDA", "0.5"))
    wmax = float(os.environ.get("SSL_WMAX", "0.5"))

    s, e = _extract_time_span(solution_str or "", dur if dur > 0 else 1e9)
    if s is None or tad is None:
        score, ok, ps_, pe_, iou_ia, iou_gt = PARSE_FAIL_REWARD, 0.0, -1.0, -1.0, 0.0, 0.0
    else:
        tad = np.asarray(tad, dtype=np.float64)
        T = tad.shape[0]
        ptd = _gaussian(s, e, dur, T)
        dist = _w1(ptd, tad) if align == "w1" else float(_js(ptd, tad))   # ← 对完整分布算散度
        iou_ia = _iou(s, e, ps, pe)      # 辅助: pred vs 注意力区间 I_a
        iou_gt = _iou(s, e, gs, ge)      # 监控: pred vs GT
        width = max(0.0, (e - s) / max(dur, 1e-6) - wmax)
        score = -w_align * dist + w_iou * iou_ia + fmt_bonus - lam * width
        ok, ps_, pe_ = 1.0, float(s), float(e)
    return {"score": float(score), "parse_ok": ok, "pred_start": ps_, "pred_end": pe_,
            "iou_ia": float(iou_ia), "iou": float(iou_gt), "base_iou": base_iou,
            "r0.3": float(iou_gt >= 0.3), "r0.5": float(iou_gt >= 0.5), "r0.7": float(iou_gt >= 0.7)}


if __name__ == "__main__":
    import pandas as pd
    d = pd.read_parquet("<TRAIN_DATA>/verl_taddist/val.parquet")  # 带 tad 字段的训练集 verl (add_tad_dist.py 产物)
    ei = dict(d.iloc[0]["extra_info"])
    print("dur=%.1f pseudo=[%.1f,%.1f] gt=[%.1f,%.1f] tadlen=%d" % (
        ei["duration"], ei["pseudo_start"], ei["pseudo_end"], ei["gt_start"], ei["gt_end"], len(ei["tad"])))
    for name, r in [("对齐I_a", "[%.0f, %.0f]" % (ei["pseudo_start"], ei["pseudo_end"])),
                    ("偏前", "[0, 3]"), ("废话", "x")]:
        o = compute_score(solution_str=r, extra_info=ei)
        print(f"{name:8s} out={r:12s} score={o['score']:.3f} iou_ia={o['iou_ia']:.2f} iou_gt={o['iou']:.2f} ok={o['parse_ok']}")
