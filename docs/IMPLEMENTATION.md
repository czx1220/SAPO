# SAPO — Self-Supervised Attention Policy Optimization for Improving Temporal Video Grounding in Vision-Language Models

Code accompanying the AAAI 2027 paper. This folder contains the **key
methods** and **key analyses** only; exploratory one-off scripts, logs, and result
artifacts are intentionally left out.

## Core idea

A video-LLM's internal attention over frames — the **Temporal Attention
Distribution (TAD)** extracted at the prefill last prompt token — localizes the
queried moment *better than the model's own text prediction* (PTD).
Empirically `JS(TAD, GT) < JS(PTD, GT)`. SAPO turns this gap into a
**self-supervised RL reward**: GRPO pulls the model's predicted interval toward
this attention distribution, needing **no ground-truth timestamps**.

**The reward is static.** The TAD is extracted offline once (de-biased: drop
`bin0` sink + divide out the position prior), **frozen** in `extra_info["tad"]`,
and never drifts during training. The reward is a divergence between the model's
predicted interval distribution (PTD) and this fixed TAD:
`reward = −w·D(PTD, TAD_frozen) + w_iou·IoU(pred, I_a) + format − λ·width`
(`reward_taddist.py`; `D` = W1 or JS). This is what the final runs use
(`launch_sapo.sh` → `train_grpo.sh`, static TAD).

> An earlier **online/live** variant recomputed the TAD per-rollout from the
> policy's *current* attention (`ssl_attn_hook.py` + live-teacher path in
> `ssl_actor_worker.py`). Using the policy as its own moving teacher caused
> **student–teacher co-collapse**, so it was dropped in favor of the static
> reward. It is kept here only as an ablation / historical control.

## Paths & data split (READ THIS)

This folder is **sanitized**: there are **no real filesystem paths, no API keys,
and no version-numbered dataset names**. Every external path is a `<PLACEHOLDER>`
with an inline comment; fill them in for your environment.

The placeholders also make the **train / test split explicit** — this matters:
the RL pipeline (extract → select → train) runs **only on the training split**;
the test split is touched **only at evaluation**. Training on the test split
would be leakage.

| Placeholder | Split | Used by | Meaning |
| --- | --- | --- | --- |
| `<TRAIN_ANNO>`, `<TRAIN_VIDEO_DIR>` | **train** | `extract/extract_attention_vl_*` | training-split annotations / videos → feeds selection + RL |
| `<ATTN_TRAIN_DIR>` | **train** | data_prep selectors, `add_tad_dist.py` | attention extracted on the **train** split (metadata + `samples/*.pt`) |
| `<VERL_TRAIN_FULL>` → `<VERL_TRAIN_SELECTED>`, `<TRAIN_DATA>` | **train** | selectors, `train_grpo.sh` | verl datasets built from the train split |
| `<TEST_ANNO>`, `<TEST_VIDEO_DIR>` | **test** | `eval/*` (and cross-model analysis extractors) | test-split annotations / videos — **evaluation only** |
| `<ATTN_TEST_DIR>` | test | cross-model extractors | attention on the test/eval split (phenomenon analysis, never trained on) |
| `<MODEL_ROOT>` · `<PRIOR_DIR>` · `<OUT_DIR>` · `<CKPT>`/`<RUN_DIR>` | — | everywhere | model weights · position priors · outputs · checkpoint/run dir |

Selectors default to `--split train` and reject explicit `--split test`. Path-based checks vary between scripts; see [release notes](RELEASE_NOTES.md).

## Layout

```
sapo_aaai27_code/
├── method/
│   ├── extract/     # attention extraction + attention→interval extraction
│   ├── reward/      # self-supervised attention reward functions (static TAD)
│   ├── rl_train/    # GRPO SSL trainer (verl integration)
│   └── data_prep/   # verl data prep + high-value selection (no-GT JS-topk & GT-verified), train split only
└── eval/            # inference / metrics (vLLM), ckpt patching
```

## `method/extract` — attention extraction & interval

Offline TAD extraction: hook the target text-decoder layer (Qwen2.5-VL L28),
take the **prefill last-token → video** attention, reshape to frames, drop the
`bin0` attention-sink, divide out the position prior → TAD; then take the top-p
minimum-coverage window → the localized interval `[s, e]`.

- `extract_attention_vl_charades.py`, `extract_attention_vl_activitynet.py` — main Qwen2.5-VL extractor (**train split** → RL pipeline).
- `extract_attention_aligned.py` — verl-aligned grid/`video_grid_thw`口径; produces the **frozen TAD** the static reward consumes.
- `extract_attention_qwen3vl_*`, `extract_attention_internvl_*`, `extract_attention_timer1_official.py` — cross-model extractors (Qwen3-VL, InternVL3, Time-R1) for the phenomenon analysis (**test/eval split**, not trained on).
- `analyze_tad_interval_iou.py` — **attention → interval extraction** (top-p min-coverage window) + IoU vs GT under raw / drop-bin0 / debias preprocessing. Defines the fixed口径 used everywhere.
- `build_position_prior.py` — position prior for the div-debias step above.

## `method/reward` — self-supervised rewards (static TAD)

The reward compares the model's predicted interval to the **offline-precomputed,
frozen** TAD in `extra_info["tad"]` — no live attention, no teacher drift.

- `reward_taddist.py` — **main SAPO reward**: `−w·D(PTD, TAD_frozen) + w_iou·IoU(pred, I_a) + format − λ·width`, `D` = W1 (default) or JS (ablation). TAD_frozen fixed in `extra_info["tad"]`.
- `reward_ssl_js.py` — shared reward utils (`_gaussian`, `_js`, `_w1`, `_iou`, time-span parsing) imported by `reward_taddist.py`.
- `reward_pseudo.py`, `reward_timer1_pseudo.py` — fixed single-pseudo-label variants (ablation controls).

## `method/rl_train` — GRPO trainer (verl)

- `main_grpo_ssl.py` — entrypoint.
- `ssl_ray_trainer.py`, `ssl_actor_worker.py` — verl Ray trainer / actor overrides (also host the EMA `SSL_REALTIME_PRIOR` de-bias knob and the abandoned live-teacher path).
- `ssl_attn_hook.py` — **online per-rollout TAD hook** (earlier live variant, *not* used by the final static-reward runs). Recomputes q·k on post-LN hidden with M-RoPE + GQA at L28, sliced to `response×video` only; kept as ablation/history since it co-collapsed.
- `keep_best_ckpt.py` — best-mIoU checkpoint keeper.
- `train_grpo.sh` — the verl launcher (self-locating; reads env, defaults reward → `../reward/reward_taddist.py`, static TAD).
- `launch_sapo.sh` — thin wrapper that sets the common hyper-params and calls `train_grpo.sh`.

## `method/data_prep`

> **All selection runs on the *train* split.** The test set is held out for eval;
> selecting/training on it is data leakage. Selection scripts default to
> `--split train`; inspect path-based checks as described in the release notes. Extraction that feeds this stage also uses the train split.

- `prepare_verl_data.py`, `add_tad_dist.py` — build the verl dataset and attach the frozen `tad` field the static reward reads.

Two high-value sample selectors (SAPO trains on the high-value subset):

- `select_js_topk_nogt.py` — **no-GT, deployment selector**: rank by `JS(PTD, TAD)` (attention–prediction disagreement) and keep the top-`frac`. Uses no labels at all.
- `select_tad_gt_beats_pred.py` / `…_anet.py` — **GT-verified curation** (analysis/oracle): keep samples where `IoU(TAD, GT) > IoU(PTD, GT)`. GT is used only to *validate* that attention is better; the training reward itself stays label-free.
- `export_tad_wins_trainset.py` — export TAD-wins samples with the TAD interval as pseudo-label (Time-R1 jsonl format).

## `eval`

Runs on the **test split** only (`<TEST_ANNO>` / `<TEST_VIDEO_DIR>`).

- `eval_charades_vl_vllm.py`, `eval_activitynet_vl_vllm.py`, `eval_videomme_vl_vllm.py` — vLLM inference + mIoU / R@k.
- `patch_ckpt_config.py` — patch verl-saved ckpt config for the eval environment.
- `validate_ssl_attention.py` — sanity-check the online TAD hook against the offline extractor.
