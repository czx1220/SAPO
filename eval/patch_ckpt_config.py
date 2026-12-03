#!/usr/bin/env python3
"""
把 verl 用较新 transformers (>=4.57) 保存的 Qwen2.5-VL checkpoint 的
config / preprocessor 降级成旧扁平格式，以兼容 eval 环境 (transformers 4.51.3 + vLLM 0.8.5)。

背景 (见项目记忆):
  - 训练/转换环境用 transformers 4.57.1 保存 checkpoint，产出:
      * config.json           -> 新嵌套格式 (含 text_config / layer_types)
      * preprocessor_config.json -> Qwen2VLImageProcessorFast + size:{shortest_edge,longest_edge}
      * video_preprocessor_config.json (4.57.x 才有)
  - eval 环境 transformers 4.51.3 + vLLM 0.8.5 解析不了这些新格式:
      * config      -> vLLM get_hf_text_config AssertionError
      * preprocessor -> "size must contain 'shortest_edge' and 'longest_edge' keys"
  - GRPO 不改架构，所以直接用 base 模型的旧格式 config/preprocessor 覆盖即可 (已核对
    hidden_size/heads/layers/vocab 完全一致)。

用法:
  # 只检查，不改
  python patch_ckpt_config.py --model_path <ckpt/actor/huggingface> --check

  # 检查并 patch (幂等; 已是旧格式则跳过; 首次会备份 *.transformers_new.bak)
  python patch_ckpt_config.py --model_path <ckpt/actor/huggingface>

在 eval 前调用即可，例如:
  python patch_ckpt_config.py --model_path $CKPT && \
  CUDA_VISIBLE_DEVICES=0 python eval_charades_vl_vllm.py --model_path $CKPT ...
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

DEFAULT_BASE = "<MODEL_ROOT>/Qwen2.5-VL-3B-Instruct"
BAK_SUFFIX = ".transformers_new.bak"

# 覆盖前核对的架构参数 (checkpoint 新格式里这些在 text_config 下)
ARCH_KEYS = [
    "hidden_size", "num_attention_heads", "num_hidden_layers",
    "num_key_value_heads", "intermediate_size", "vocab_size",
]


def _load(p: Path):
    return json.loads(p.read_text())


def config_is_new_format(cfg: dict) -> bool:
    """新格式的标志: 顶层含嵌套 text_config。"""
    return isinstance(cfg.get("text_config"), dict)


def preprocessor_is_new_format(pp: dict) -> bool:
    """新格式标志: Fast image processor 或含 size:{shortest_edge,longest_edge}。"""
    if str(pp.get("image_processor_type", "")).endswith("Fast"):
        return True
    size = pp.get("size")
    return isinstance(size, dict) and "shortest_edge" in size


def _arch_matches(ckpt_cfg: dict, base_cfg: dict):
    """确认 checkpoint 与 base 架构一致，返回 (ok, diffs)。"""
    tc = ckpt_cfg.get("text_config", ckpt_cfg)
    diffs = []
    for k in ARCH_KEYS:
        cv = tc.get(k, ckpt_cfg.get(k))
        bv = base_cfg.get(k)
        if str(cv) != str(bv):
            diffs.append((k, cv, bv))
    return (len(diffs) == 0), diffs


def _backup(path: Path):
    """仅首次备份 (幂等)。"""
    bak = path.with_suffix(path.suffix + BAK_SUFFIX)
    if not bak.exists():
        shutil.copy2(path, bak)
        return bak
    return None


def patch(model_path: str, base_model: str, check_only: bool) -> int:
    mp = Path(model_path)
    bp = Path(base_model)
    if not mp.is_dir():
        print(f"[ERR] model_path 不存在: {mp}", file=sys.stderr)
        return 2
    if not bp.is_dir():
        print(f"[ERR] base_model 不存在: {bp}", file=sys.stderr)
        return 2

    cfg_p = mp / "config.json"
    pp_p = mp / "preprocessor_config.json"
    vpp_p = mp / "video_preprocessor_config.json"

    cfg = _load(cfg_p)
    pp = _load(pp_p) if pp_p.exists() else {}

    cfg_new = config_is_new_format(cfg)
    pp_new = pp_p.exists() and preprocessor_is_new_format(pp)
    vpp_new = vpp_p.exists()

    print(f"[check] {mp}")
    print(f"  config.json                : {'新格式(需patch)' if cfg_new else '旧格式(OK)'}")
    print(f"  preprocessor_config.json   : {'新格式(需patch)' if pp_new else '旧格式/无(OK)'}")
    print(f"  video_preprocessor_config  : {'存在(需移走)' if vpp_new else '无(OK)'}")

    if not (cfg_new or pp_new or vpp_new):
        print("[ok] 已是旧格式，无需 patch。")
        return 0

    if check_only:
        print("[check-only] 检测到需 patch，未做修改 (去掉 --check 即执行)。")
        return 1

    # 覆盖前核对架构一致
    if cfg_new:
        base_cfg = _load(bp / "config.json")
        ok, diffs = _arch_matches(cfg, base_cfg)
        if not ok:
            print("[ERR] checkpoint 与 base 架构不一致，拒绝覆盖 config:", file=sys.stderr)
            for k, cv, bv in diffs:
                print(f"       {k}: ckpt={cv} base={bv}", file=sys.stderr)
            return 3

    if cfg_new:
        b = _backup(cfg_p)
        shutil.copy2(bp / "config.json", cfg_p)
        print(f"  [patched] config.json <- base{'  (备份: '+b.name+')' if b else ''}")

    if pp_new:
        b = _backup(pp_p)
        shutil.copy2(bp / "preprocessor_config.json", pp_p)
        print(f"  [patched] preprocessor_config.json <- base{'  (备份: '+b.name+')' if b else ''}")

    if vpp_new:
        shutil.move(str(vpp_p), str(vpp_p) + BAK_SUFFIX)
        print(f"  [moved] video_preprocessor_config.json -> {vpp_p.name}{BAK_SUFFIX}")

    print("[done] patch 完成。")
    return 0


def main():
    ap = argparse.ArgumentParser(description="Patch Qwen2.5-VL checkpoint config/preprocessor to old flat format")
    ap.add_argument("--model_path", required=True, help="checkpoint 的 huggingface 目录 (含 config.json)")
    ap.add_argument("--base_model", default=DEFAULT_BASE, help=f"提供旧格式 config/preprocessor 的 base 模型 (默认 {DEFAULT_BASE})")
    ap.add_argument("--check", action="store_true", help="只检查不修改")
    args = ap.parse_args()
    sys.exit(patch(args.model_path, args.base_model, args.check))


if __name__ == "__main__":
    main()
