# Initial code release

This release contains the author-supplied SAPO method and evaluation code. `IMPLEMENTATION.md` retains the detailed original notes; this file and the top-level README clarify the released package.

## Availability and reproducibility

- No datasets, weights, training results, or exact original verl commit/environment lock were supplied.
- The custom trainer uses verl internal APIs and an SGLang rollout backend; installing the supporting requirements alone is not a complete training environment.
- The main reward uses `extra_info["tad"]`, a frozen offline attention distribution. The live-attention branch is a comparison implementation, not the default SAPO recipe.
- Data-preparation scripts contain path placeholders that must be configured on the GPU server. Their parquet filenames differ; configure or rename files explicitly between stages.
- The selection script expects a top-level `sample_id` column (or falls back to the first column), while the preparation script writes it inside `extra_info`. Before selection, materialize `sample_id` from `extra_info["sample_id"]` in the parquet. The algorithms are retained as provided, rather than silently changing sample-selection behavior.
- `prepare_verl_data.py` intentionally uses all inputs for training and samples an overlapping monitoring subset. This `val` is not held-out validation. Supply training-only inputs, and run final evaluation on separate test data. A stale source comment references 1,059 examples; it is not evidence of the input split used in the paper.
- Some original notes state that paths containing `test` are rejected. In `select_js_topk_nogt.py`, `--split test` is rejected but a train-labelled path containing `test` only produces a warning. Dataset provenance must be checked explicitly.
- GPU training, inference, and paper metrics have not been rerun for this packaging release.

## Packaging fixes

- The main launcher reads externally configured MODEL, DATA_DIR, and OUT_DIR rather than overwriting them with placeholders.
- Add the sibling reward directory to the trainer import path.
- Enable shell pipeline failure propagation and check inputs before starting checkpoint retention or training.
- Add public documentation, paper citations, supporting dependency list, ignore rules, and Apache-2.0 licensing.

Core reward functions, training algorithms, sample selectors, and evaluation metrics are unchanged.
