#!/usr/bin/env python3
"""Time-R1 伪标签 reward (option B): 用预存 tad_pseudo_label 当对齐目标, 不实时抽注意力。

reward = -w_align*D(PTD, PSEUDO) + w_iou*IoU(pred, pseudo) + format - lam*width
  * PTD/PSEUDO: 预测/伪标签区间各转高斯时间分布, D=W1(默认,不饱和)或JS
  * IoU(pred, pseudo): 区间重叠(贴 eval 语义)
  * reward 只对齐伪标签, 不碰 GT; GT 仅用于 val 监控 iou/R@k(best-ckpt 用)

答案解析用 Time-R1 官方口径: findall "(x) (to|and) (y)" 取最后一个, fallback <answer>。
verl naive manager 调 compute_score(solution_str, extra_info) -> dict{score, ...}。
"""
import os, re, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reward_ssl_js import _gaussian, _js, _w1, _iou, LN2  # noqa: E402

PARSE_FAIL_REWARD = -1.0
T_GRID = 64  # 高斯分布的时间 bin 数(固定, 仅用于 W1/JS 计算)

_ANS = re.compile(r"(\d+\.?\d*)\s+(?:to|and)\s+(\d+\.?\d*)")


def _parse_timer1(text, dur):
    """Time-R1 官方: 找所有 'x to/and y', 取最后一个; 否则从 <answer>...</answer> 里找。"""
    s = text or ""
    ms = _ANS.findall(s)
    if not ms:
        am = re.search(r"<answer>(.*?)</answer>", s, re.S)
        if am:
            ms = _ANS.findall(am.group(1))
    if not ms:
        return None, None
    a, b = float(ms[-1][0]), float(ms[-1][1])
    a = max(0.0, min(a, dur)); b = max(0.0, min(b, dur))
    if a > b:
        a, b = b, a
    return a, b


def compute_score(data_source=None, solution_str=None, ground_truth=None, extra_info=None, **kwargs):
    ei = extra_info or {}
    dur = float(ei.get("duration", 0.0))
    ps, pe = float(ei.get("pseudo_start", 0.0)), float(ei.get("pseudo_end", 0.0))
    gs, ge = float(ei.get("gt_start", 0.0)), float(ei.get("gt_end", 0.0))
    base_iou = float(ei.get("base_pred_iou", 0.0))

    align = os.environ.get("SSL_ALIGN", "w1").lower()
    w_align = float(os.environ.get("SSL_W_ALIGN", "1.0"))
    w_iou = float(os.environ.get("SSL_W_IOU", "0.5"))
    fmt_bonus = float(os.environ.get("SSL_FORMAT_BONUS", "0.1"))
    lam = float(os.environ.get("SSL_WIDTH_LAMBDA", "0.5"))
    wmax = float(os.environ.get("SSL_WMAX", "0.5"))

    s, e = _parse_timer1(solution_str or "", dur if dur > 0 else 1e9)
    if s is None:
        # ⚠️ 返回 key 顺序必须和成功分支**完全一致**: verl async agent_loop 用第一个样本的
        # keys 当 reward_extra_keys, 不同 chunk 的 keys 列表不一致会在 DataProto.concat 报冲突。
        score, ok, ps_, pe_, iou_ps, iou_gt = PARSE_FAIL_REWARD, 0.0, -1.0, -1.0, 0.0, 0.0
    else:
        T = T_GRID
        ptd = _gaussian(s, e, dur, T)
        pseudo = _gaussian(ps, pe, dur, T)
        dist = _w1(ptd, pseudo) if align == "w1" else float(_js(ptd, pseudo))
        iou_ps = _iou(s, e, ps, pe)              # vs 伪标签(reward)
        iou_gt = _iou(s, e, gs, ge)              # vs GT(监控)
        width = max(0.0, (e - s) / max(dur, 1e-6) - wmax)
        score = -w_align * dist + w_iou * iou_ps + fmt_bonus - lam * width
        ok, ps_, pe_ = 1.0, float(s), float(e)
    # 固定 key 顺序(两分支一致)
    return {"score": float(score), "parse_ok": ok,
            "pred_start": ps_, "pred_end": pe_,
            "iou_pseudo": float(iou_ps),
            "iou": float(iou_gt), "base_iou": base_iou,   # iou = vs GT, best-ckpt keeper 读它
            "r0.3": float(iou_gt >= 0.3), "r0.5": float(iou_gt >= 0.5), "r0.7": float(iou_gt >= 0.7)}


if __name__ == "__main__":
    # 自检
    ei = {"duration": 30.0, "pseudo_start": 18.0, "pseudo_end": 30.0, "gt_start": 18.3, "gt_end": 30.4}
    for name, resp in [("对齐伪标签", "<think>...</think><answer>18.0 to 30.0</answer>"),
                       ("偏前", "the event is 0.0 to 12.0"),
                       ("and格式", "answer: 17.5 and 29.0"),
                       ("废话", "no numbers")]:
        r = compute_score(solution_str=resp, extra_info=ei)
        print(f"{name:10s} score={r['score']:.3f} iou_pseudo={r['iou_pseudo']:.2f} iou_gt={r['iou']:.2f} ok={r['parse_ok']}")
