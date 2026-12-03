#!/usr/bin/env python3
"""Qwen 版固定伪标签 reward (option B, 像 Timer1): 用离线 TAD 区间当固定目标, 不实时抽注意力。
解析 "[s,e]" 格式(复用 reward_ssl_js._extract_time_span, 支持 SSL_OUTPUT_PCT 百分比)。
reward = -w_align*D(PTD,PSEUDO) + w_iou*IoU(pred,pseudo) + format - lam*width
GT 仅 val 监控(iou/R@k), 不进 reward。verl naive manager 调 compute_score -> dict。
"""
import os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from reward_ssl_js import _gaussian, _js, _w1, _iou, _extract_time_span  # noqa

PARSE_FAIL_REWARD = -1.0
T_GRID = 64


def compute_score(data_source=None, solution_str=None, ground_truth=None, extra_info=None, **kwargs):
    ei = extra_info or {}
    dur = float(ei.get("duration", 0.0))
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
    if s is None:
        score, ok, ps_, pe_, iou_ps, iou_gt = PARSE_FAIL_REWARD, 0.0, -1.0, -1.0, 0.0, 0.0
    else:
        T = T_GRID
        ptd = _gaussian(s, e, dur, T); pseudo = _gaussian(ps, pe, dur, T)
        dist = _w1(ptd, pseudo) if align == "w1" else float(_js(ptd, pseudo))
        iou_ps = _iou(s, e, ps, pe); iou_gt = _iou(s, e, gs, ge)
        width = max(0.0, (e - s) / max(dur, 1e-6) - wmax)
        score = -w_align * dist + w_iou * iou_ps + fmt_bonus - lam * width
        ok, ps_, pe_ = 1.0, float(s), float(e)
    # 固定 key 顺序(verl async concat 需两分支一致)
    return {"score": float(score), "parse_ok": ok, "pred_start": ps_, "pred_end": pe_,
            "iou_pseudo": float(iou_ps), "iou": float(iou_gt), "base_iou": base_iou,
            "r0.3": float(iou_gt >= 0.3), "r0.5": float(iou_gt >= 0.5), "r0.7": float(iou_gt >= 0.7)}


if __name__ == "__main__":
    ei = {"duration": 31.1, "pseudo_start": 19.0, "pseudo_end": 31.1, "gt_start": 24.3, "gt_end": 30.4}
    for name, r in [("对齐伪标签", "[19, 31]"), ("偏前", "[0, 10]"), ("废话", "no")]:
        o = compute_score(solution_str=r, extra_info=ei)
        print(f"{name:10s} score={o['score']:.3f} iou_pseudo={o['iou_pseudo']:.2f} iou_gt={o['iou']:.2f} ok={o['parse_ok']}")
