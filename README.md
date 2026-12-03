<div align="center">

# SAPO

### Self-Supervised Attention Policy Optimization for Improving Temporal Video Grounding in Vision-Language Models

[![arXiv](https://img.shields.io/badge/arXiv-2610.25923-b31b1b.svg)](https://arxiv.org/abs/2610.25923)
[![AAAI 2027](https://img.shields.io/badge/AAAI-2027-blue.svg)](https://arxiv.org/abs/2610.25923)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

**Zixuan Chen**, Depeng Wang, Wei Chen, Ke Xu, Ya Guo, Huijia Zhu*, Tanfeng Sun, Xinghao Jiang*

(* Corresponding authors)

[Paper](https://arxiv.org/abs/2610.25923) · [PDF](https://arxiv.org/pdf/2610.25923) · [Citation](#citation)

</div>

## Overview

**SAPO** improves temporal video grounding using a model's own internal attention as supervision. Video-language models often encode better temporal locations in their attention than they express in generated timestamps. SAPO uses this **temporal generation gap** to guide Group Relative Policy Optimization (GRPO), with a ground-truth-free criterion for selecting high-value video-query pairs.

<p align="center">
  <a href="assets/figures/overview.pdf"><img src="assets/figures/overview.png" alt="SAPO overview" width="720"></a>
</p>

*Internal attention can localize events more accurately than generated timestamps. SAPO turns this temporal evidence into self-supervision.*

### Highlights

- **Self-supervised temporal reward:** align generated intervals with an offline, frozen Temporal Attention Distribution (TAD).
- **Ground-truth-free sample selection:** rank examples by disagreement between attention and predicted temporal distributions.
- **Consistent grounding improvements:** the paper reports relative mIoU gains of **33.7% on Qwen2.5-VL-3B** and **5.4% on Time-R1-7B**.
- **Transferability:** improve temporal grounding across datasets while preserving general video understanding.

## News

- **[2026/12/03]** Code is now publicly available.
- **[2026/12/01]** 🎉 Congratulations! **SAPO** has been accepted to **AAAI 2027**!
- **[2026/10]** Paper released on arXiv.

## Method

<p align="center">
  <a href="assets/figures/method.pdf"><img src="assets/figures/method.png" alt="SAPO method" width="100%"></a>
</p>

*SAPO selects informative video-query pairs and optimizes temporal grounding with attention-derived rewards, without ground-truth temporal boundaries during training.*

1. **Extract:** compute temporal attention from the base model on training video-query pairs and apply attention-sink / position-prior correction.
2. **Select:** use attention–prediction disagreement to identify informative training examples.
3. **Optimize:** run GRPO with a frozen attention-based reward. Ground-truth timestamps do not enter the main reward score.
4. **Evaluate:** measure temporal localization and general video understanding on separate test data.

The main implementation uses **static, offline TADs**, stored in `extra_info["tad"]`. The online/live-teacher path is retained only as an experimental comparison, not the default method.

## Release Contents

Included: attention extraction, position-prior construction, sample selection, frozen-TAD rewards, verl training integration, and evaluation scripts. Datasets, pretrained weights, trained checkpoints, and experiment outputs are not included.

See [implementation details](docs/IMPLEMENTATION.md) and [release notes](docs/RELEASE_NOTES.md) for the exact scope. The paper's results are reported results, not a new benchmark run for this release.

## Getting Started

### 1. Environment

Use a **Linux CUDA server** and a dedicated Python environment:

```bash
git clone https://github.com/czx1220/SAPO.git
cd SAPO
python -m pip install -r requirements.txt
```

Install a CUDA-compatible PyTorch build and a compatible [verl](https://github.com/volcengine/verl) checkout with its **SGLang** rollout dependencies. The trainer imports verl internal APIs, and the supplied archive does not identify its exact verl commit or dependency versions. `requirements.txt` lists supporting Python packages; it is **not a complete or verified training lockfile**. Use a separate vLLM environment for evaluation.

### 2. Prepare training data

Use **training-split** video-query pairs for attention extraction, sample selection, and RL. Configure `<TRAIN_ANNO>`, `<TRAIN_VIDEO_DIR>`, `<ATTN_TRAIN_DIR>`, and model/prior paths in the supplied scripts. Do not use evaluation data to construct the training set.

The preparation pipeline is:

```text
Training video-query pairs
    → method/extract/extract_attention_vl_*.py
    → method/extract/build_position_prior.py
    → method/data_prep/prepare_verl_data.py
    → method/data_prep/add_tad_dist.py
    → method/data_prep/select_js_topk_nogt.py
    → selected training parquet + monitoring parquet
```

These are research scripts, not a single automatic download pipeline. Some expose CLI arguments; others have configuration constants at the top. Configure them before use. `prepare_verl_data.py` writes `charades_ssl_train.parquet` / `charades_ssl_val.parquet`, while `add_tad_dist.py` expects `train.parquet` / `val.parquet`; explicitly rename or configure filenames between stages.

Before running the selector, ensure the training parquet has a top-level `sample_id` column matching `extra_info["sample_id"]`; the preparation script only writes the nested field. See [release notes](docs/RELEASE_NOTES.md).

The main reward requires `extra_info` fields `duration`, `tad`, `pseudo_start`, and `pseudo_end`. `tad_frozen` alone is **not** a substitute for `tad`. Ground-truth fields are used for monitoring metrics only.

The preparation script's `val` subset overlaps the training set and is intended for **in-training monitoring**, not held-out validation or final evaluation. Final results require separate test data. GT-assisted selectors are analysis/oracle controls; use `select_js_topk_nogt.py` for the ground-truth-free route.

### 3. Train

After preparing the selected data and installing the compatible training stack:

```bash
export MODEL=/path/to/Qwen2.5-VL-3B-Instruct
export DATA_DIR=/path/to/selected_training_data
export OUT_DIR=/path/to/server/outputs
export TRAIN_FILE="$DATA_DIR/train.parquet"
export VAL_FILE="$DATA_DIR/val.parquet"
bash method/rl_train/launch_sapo.sh
```

The supplied launcher uses five GPUs, eight rollouts per prompt, and the frozen-TAD reward in `method/reward/reward_taddist.py`. Inspect `launch_sapo.sh` for hyperparameters, or invoke `train_grpo.sh` directly with environment overrides. Use `SSL_ALIGN=js` for the divergence ablation; the default is `w1`.

`keep_best_ckpt.py` performs checkpoint retention within the selected run directory. Use a dedicated output directory.

## Evaluation

```bash
python eval/eval_charades_vl_vllm.py     --model_path /path/to/trained_checkpoint     --qa_json /path/to/charades_sta_test.json     --video_dir /path/to/Charades-STA     --output_dir /path/to/results/charades
```

Additional evaluators cover ActivityNet-Captions and Video-MME. `eval/patch_ckpt_config.py` adapts saved checkpoint configuration for inference; inspect it before applying it to a checkpoint.

## Repository Structure

```text
SAPO/
├── method/
│   ├── extract/      # Attention and position-prior extraction
│   ├── data_prep/    # Data conversion and sample selection
│   ├── reward/       # Frozen-TAD reward and comparison rewards
│   └── rl_train/     # verl integration and launchers
├── eval/             # Grounding and general-video evaluation
├── docs/             # Implementation details and release scope
├── requirements.txt
└── CITATION.bib
```

## Citation

If you use this code or build on this work, please cite our **AAAI 2027** paper. This is an accepted, forthcoming conference citation; volume, pages, and the proceedings DOI will be added when published. The linked arXiv version is available for reading.

```bibtex
@inproceedings{chen2027sapo,
  title={SAPO: Self-Supervised Attention Policy Optimization for Improving Temporal Video Grounding in Vision-Language Models},
  author={Chen, Zixuan and Wang, Depeng and Chen, Wei and Xu, Ke and Guo, Ya and Zhu, Huijia and Sun, Tanfeng and Jiang, Xinghao},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027},
  note={Accepted, to appear},
  url={https://arxiv.org/abs/2610.25923}
}
```

## License

Source code is released under the [Apache 2.0 License](LICENSE). External datasets, media, pretrained models, and dependencies remain subject to their respective licenses. Dataset annotations included or referenced here do not grant rights to redistribute the underlying media.
