#!/usr/bin/env python3
"""
自监督 RL reward 的 helper 库 + verl 名义入口。

现流程 (实时 TAD): reward 实际由 ssl_actor_worker.compute_log_prob_with_tad 计算 ——
每个 rollout 用当前 policy 的 forward + hook 现抓 L28 attention 得 TAD, 算 rm_scores 直接
塞进 batch; naive manager 见 rm_scores 即透传。因此本文件的 compute_score 实际不参与打分,
仅作 verl custom_reward_function 的名义入口 (+ 意外 fallback)。

真正被 worker import 复用的是下面的 helper: _gaussian / _js / _extract_time_span / _iou / LN2。
reward = -JS(PTD, TAD):
  * PTD: rollout 输出的 [start, end] -> 高斯分布 over T bins (sigma_ratio=0.15)
  * TAD: 实时从当前 policy L28 attention 提取的时间分布 (在 worker 内)
  * JS 与 analyze_vl_charades.py / TCCG 口径一致; 同时惩罚太宽/太窄
  * reward 全程不碰 GT (extra_info 里带 gt 只为日志核对)
"""
import os
import re
import numpy as np

SIGMA_RATIO = 0.15
LN2 = float(np.log(2.0))          # JS 上界; 未解析出区间时给的最差分 (reward 下界)
PARSE_FAIL_REWARD = -1.0          # 比任何合法输出都差, 强惩罚 malformed


def _gaussian(s, e, dur, T, sr=SIGMA_RATIO):
    """[s,e](秒) -> 归一化高斯时间分布 [T]。与 analyze_vl_charades.gaussian 一致。"""
    bd = dur / T
    c = (np.arange(T) + 0.5) * bd
    center = (s + e) / 2.0
    w = max(e - s, bd)
    sig = w * sr + 1e-4
    d = np.exp(-0.5 * ((c - center) / sig) ** 2)
    ss = d.sum()
    return d / ss if ss > 0 else np.ones(T) / T


def _js(p, q, eps=1e-8):
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1)
    q = np.clip(np.asarray(q, dtype=np.float64), eps, 1)
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)
    return 0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m))


def _extract_time_span(output, duration):
    """从 response 里 parse [s,e]。与 extract_attention_vl_charades.extract_time_span 一致。
    SSL_OUTPUT_PCT=1 时: 解析出的两个数当作**占时长的百分比[0-100]**, ×dur/100 转成秒
    (尺度不变, 与注意力的相对本质对齐; 对 ActivityNet 长短混合尤其有用)。"""
    pattern = r'\[?\s*(\d+\.?\d*)\s*[,\s]+\s*(\d+\.?\d*)\s*\]?'
    m = re.search(pattern, output.strip())
    if not m:
        return None, None
    s, e = float(m.group(1)), float(m.group(2))
    if os.environ.get("SSL_OUTPUT_PCT", "0") == "1":
        s = s / 100.0 * duration
        e = e / 100.0 * duration
    s = max(0.0, min(s, duration))
    e = max(0.0, min(e, duration))
    if s > e:
        s, e = e, s
    return s, e


def _iou(s, e, gs, ge):
    inter = max(0.0, min(e, ge) - max(s, gs))
    union = (e - s) + (ge - gs) - inter
    return inter / union if union > 0 else 0.0


def _w1(p, q):
    """1D Wasserstein-1 距离(over 均匀时间 bin), 归一化到 [0,1](= 占时长比例的质量搬运)。
    = Σ_i |CDF_p[i]-CDF_q[i]| / T。JS 对不相交分布饱和到 ln2(平, 无方向); W1 线性不饱和,
    即使 PTD 与 TAD 完全不重叠也给出"该往哪挪"的梯度方向。"""
    p = np.clip(np.asarray(p, dtype=np.float64), 0, None)
    q = np.clip(np.asarray(q, dtype=np.float64), 0, None)
    p = p / (p.sum() + 1e-12)
    q = q / (q.sum() + 1e-12)
    cp = np.cumsum(p)
    cq = np.cumsum(q)
    T = len(p)
    return float(np.abs(cp - cq).sum() / T)


def _tad_interval(tad, dur, T, topp=0.5):
    """覆盖 top-p 累计质量的最小连续窗 -> (start_s, end_s)。
    口径与 analyze_attn_guides_pred.tad_interval / baseline I_a 定义一致。"""
    bd = dur / T
    best = None
    for i in range(T):
        cum = 0.0
        for j in range(i, T):
            cum += tad[j]
            if cum >= topp:
                w = j - i + 1
                if best is None or w < best[0]:
                    best = (w, i, j)
                break
    if best is None:
        return 0.0, dur
    _, i, j = best
    return i * bd, (j + 1) * bd


def compute_score(data_source=None, solution_str=None, ground_truth=None, extra_info=None, **kwargs):
    extra_info = extra_info or {}
    duration = float(extra_info["duration"])
    T = int(extra_info["T"])
    # 现流程 reward 由 worker 实时 TAD 算; 这里仅名义入口。parquet 已不存离线 tad,
    # 若真被 fallback 调用且无 tad, 退化成中性分, 不 KeyError。
    tad = extra_info.get("tad")
    tad = np.asarray(tad, dtype=np.float64) if tad is not None else None

    # ---- 监控用 (不进 reward): 当前预测 vs GT 的 IoU/R@k, 以及相对训练前基线的增益 ----
    # score 只由 -JS(PTD,TAD) 决定; GT / base_iou 仅作日志, 不影响梯度 -> GT 不泄漏进训练
    gs = float(extra_info.get("gt_start", 0.0))
    ge = float(extra_info.get("gt_end", 0.0))
    base_iou = float(extra_info.get("base_iou", 0.0))  # 训练前贪心预测的 IoU (基线)

    s, e = _extract_time_span(solution_str or "", duration)
    if s is None:
        return {"score": PARSE_FAIL_REWARD, "js": LN2, "parse_ok": 0.0,
                "pred_start": -1.0, "pred_end": -1.0,
                "iou": 0.0, "base_iou": base_iou, "iou_gain": -base_iou,
                "r0.3": 0.0, "r0.5": 0.0, "r0.7": 0.0,
                "base_r0.3": float(base_iou >= 0.3), "base_r0.5": float(base_iou >= 0.5),
                "base_r0.7": float(base_iou >= 0.7)}

    ptd = _gaussian(s, e, duration, T)
    js = float(_js(ptd, tad)) if tad is not None else 0.0
    iou = _iou(s, e, gs, ge)
    return {"score": -js, "js": js, "parse_ok": 1.0,
            "pred_start": float(s), "pred_end": float(e),
            # 监控: 当前 vs 基线, 看 iou_gain>0 / r@k 是否较 base_r@k 提升
            "iou": iou, "base_iou": base_iou, "iou_gain": iou - base_iou,
            "r0.3": float(iou >= 0.3), "r0.5": float(iou >= 0.5), "r0.7": float(iou >= 0.7),
            "base_r0.3": float(base_iou >= 0.3), "base_r0.5": float(base_iou >= 0.5),
            "base_r0.7": float(base_iou >= 0.7)}


if __name__ == "__main__":
    # 快速自检: 构造一个 TAD 峰在中段的样本, 看不同预测的 reward 排序是否合理
    T, dur = 20, 20.0
    tad = _gaussian(8.0, 12.0, dur, T)  # 假装 TAD 集中在 8-12s
    for name, resp in [("对齐TAD [8,12]", "[8.0, 12.0]"),
                       ("偏移 [0,4]", "[0.0, 4.0]"),
                       ("过宽 [0,20]", "[0.0, 20.0]"),
                       ("malformed", "no numbers here")]:
        r = compute_score(solution_str=resp,
                          extra_info={"duration": dur, "T": T, "tad": tad.tolist()})
        print(f"{name:16s} -> score={r['score']:.4f} js={r['js']:.4f} ok={r['parse_ok']}")
