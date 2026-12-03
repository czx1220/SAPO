#!/usr/bin/env python3
"""通用位置先验生成: 全量样本 raw TAD 剖面(丢bin0,归一化)重采样到 G 格取均值。
口径与 ssl_attn_hook.raw_profile_grid 一致。用于 div-debias 去先验。"""
import argparse, glob, json
from pathlib import Path
import numpy as np, torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True)
    ap.add_argument("--samples", required=True)
    ap.add_argument("--layer", type=int, required=True, help="best layer")
    ap.add_argument("--G", type=int, default=40)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    meta = []
    if "*" in a.meta:
        for f in sorted(glob.glob(a.meta)): meta += json.load(open(f))
    else: meta = json.load(open(a.meta))
    sdir = Path(a.samples)

    profiles = []
    for m in meta:
        T = m["video_grid_thw"][0]
        if T < 2: continue
        pt = sdir / m["pt_file"].split("/")[-1]
        if not pt.exists(): continue
        try:
            attn = torch.load(pt, map_location="cpu")["attn_lasttoken_to_video"]
            layers = m["layers"]
        except Exception: continue
        li = layers.index(a.layer) if a.layer in layers else \
            min(range(len(layers)), key=lambda i: abs(layers[i] - a.layer))
        H, N = attn.shape[1], attn.shape[-1]; sp = N // T
        if sp == 0: continue
        prof = attn.float()[li, :, 0, :sp * T].reshape(H, T, sp).sum(-1).mean(0).numpy()
        if T > 1: prof = prof.copy(); prof[0] = 0.0     # drop bin0
        s = prof.sum(); prof = prof / s if s > 0 else np.ones(T) / T
        idx = np.floor(np.linspace(0, T - 1e-9, a.G)).astype(int)
        profiles.append(prof[idx])

    prior = np.mean(profiles, axis=0)
    prior = prior / prior.sum()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.save(a.out, prior)
    print(f"prior from {len(profiles)} samples (layer L{a.layer}, G={a.G}) -> {a.out}")
    print(f"  argmax bin={prior.argmax()} max={prior.max():.4f} (前重={prior[:5].sum():.3f} 后={prior[-5:].sum():.3f})")


if __name__ == "__main__":
    main()
