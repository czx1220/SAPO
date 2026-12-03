#!/usr/bin/env bash
# SAPO 训练入口: 设好公共超参后调用同目录 train_grpo.sh。
# 默认=静态 TAD reward (reward_taddist.py) + W1 散度; 数据须为**训练集**构建的 verl 目录。
# 消融换距离度量: SSL_ALIGN=js bash launch_sapo.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ==== 外部路径 (占位符, 按环境填写) ====
export MODEL="${MODEL:?Set MODEL to the base-model directory}"   # 基座模型权重目录
export DATA_DIR="${DATA_DIR:?Set DATA_DIR to the prepared training parquet directory}"                  # 训练集 verl 数据目录 (含 train/val parquet)
export OUT_DIR="${OUT_DIR:?Set OUT_DIR to the training output directory}"                            # 训练产物输出根目录
export REWARD_FILE="$HERE/../reward/reward_taddist.py"  # 静态 TAD reward

# ==== 公共超参 ====
export CUDA_VISIBLE_DEVICES=0,1,2,3,4
export N_GPUS=5
export TRAIN_BATCH=60
export PPO_MINI=30
export ROLLOUT_N=8
export ROLLOUT_TEMP=1.1
export MAX_PROMPT=4096
export MAX_RESP=48
export LR=1e-6
export KL_COEF=0.03
export ENT_COEF=0.01
export TOTAL_EPOCHS=2
# reward: 静态完整 TAD 分布 + 散度 (align=w1|js) + IoU 辅助 + 宽度惩罚
export SSL_ALIGN=${SSL_ALIGN:-w1}
export SSL_W_ALIGN=1.0
export SSL_W_IOU=0.5
export SSL_FORMAT_BONUS=0.1
export SSL_WIDTH_LAMBDA=0.5
export SSL_WMAX=0.5

export EXP_NAME="sapo_static_tad_${SSL_ALIGN}"
bash "$HERE/train_grpo.sh"
