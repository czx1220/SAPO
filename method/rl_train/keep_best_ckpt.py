#!/usr/bin/env python3
"""
best-ckpt keeper: 监控 tensorboard 的 val mIoU, 自动把 mIoU 最高的 step 对应 ckpt
拷到 <run>/best_miou/(不受 verl max_actor_ckpt_to_keep 删除影响)。

- 与 verl 保存逻辑解耦: 只读 tensorboard + 现有 ckpt 目录, 不动训练进程。
- best step 变化时: 先拷新 best, 成功后删旧 best 拷贝(避免瞬时缺失)。
- 若 best step 的 ckpt 尚未落盘(save_freq 未到)则等待, 不误拷。

用法:
    python keep_best_ckpt.py --run <RUN_DIR> --watch 60
"""
import argparse
import os
import shutil
import time

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

IOU_TAG = "val-aux/charades_ssl/ssl/iou/mean@1"  # 老 SSL 口径; 找不到则自动探测


def _find_iou_tag(scalar_tags):
    """自动探测 val iou tag: 优先老口径; 否则任意结尾 '/iou/mean@1' 的(排除 iou_pseudo/base_iou)。"""
    if IOU_TAG in scalar_tags:
        return IOU_TAG
    cands = [t for t in scalar_tags if t.endswith("/iou/mean@1")
             and "iou_pseudo" not in t and "base_iou" not in t]
    return cands[0] if cands else None


def best_step(tb_dir):
    ea = EventAccumulator(tb_dir, size_guidance={"scalars": 0})
    ea.Reload()
    tag = _find_iou_tag(ea.Tags()["scalars"])
    if tag is None:
        return None, None
    best_s, best_v = None, -1.0
    for e in ea.Scalars(tag):
        if e.step > 0 and e.value > best_v:   # step0 是训练前基线, 不算
            best_v, best_s = e.value, e.step
    return best_s, best_v


def _val_map(tb_dir):
    """返回 {step: iou}(step>0)。用于给盘上现存 ckpt 查其 val。"""
    ea = EventAccumulator(tb_dir, size_guidance={"scalars": 0}); ea.Reload()
    tag = _find_iou_tag(ea.Tags()["scalars"])
    if tag is None:
        return {}
    return {e.step: e.value for e in ea.Scalars(tag) if e.step > 0}


def sync(run_dir):
    """在**盘上出现过**的 ckpt 里, 保留 val-iou 最高的到 best_miou(单调)。
    兼容 CKPT_KEEP=1(verl 只留最新 ckpt): 每轮把当前在盘 ckpt 的 val 和已存 best 比, 更高才替换。"""
    tb = os.path.join(run_dir, "tensorboard")
    out = os.path.join(run_dir, "best_miou")
    vmap = _val_map(tb)
    if not vmap:
        return "no val yet"
    # 当前已保留的 best 及其 val(从目录名解析)
    kept_v = -1.0
    if os.path.isdir(out):
        for d in os.listdir(out):
            if "_miou" in d:
                try: kept_v = max(kept_v, float(d.split("_miou")[1]))
                except Exception: pass
    # 盘上现存的 global_step ckpt 里, 找 val 最高且 > 已保留的
    best_s, best_v = None, kept_v
    for d in os.listdir(run_dir):
        if d.startswith("global_step_") and os.path.isdir(os.path.join(run_dir, d)):
            try: s = int(d.split("global_step_")[1])
            except Exception: continue
            if s in vmap and vmap[s] > best_v:
                best_v, best_s = vmap[s], s
    if best_s is None:
        return f"kept best mIoU={kept_v:.4f}(盘上无更优)"
    src = os.path.join(run_dir, f"global_step_{best_s}")
    tag = f"global_step_{best_s}_miou{best_v:.4f}"
    dst = os.path.join(out, tag)
    os.makedirs(out, exist_ok=True)
    tmp = dst + ".tmp"
    if os.path.isdir(tmp): shutil.rmtree(tmp)
    shutil.copytree(src, tmp)
    os.rename(tmp, dst)
    for d in os.listdir(out):
        if d != tag and d.startswith("global_step_"):
            shutil.rmtree(os.path.join(out, d), ignore_errors=True)
    return f"KEPT best step{best_s} mIoU={best_v:.4f} -> {dst}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="训练输出目录(含 tensorboard/ 和 global_step_*)")
    ap.add_argument("--watch", type=int, default=60)
    args = ap.parse_args()
    while True:
        try:
            msg = sync(args.run)
        except Exception as e:
            msg = f"ERR: {e}"
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
        if args.watch <= 0:
            break
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
