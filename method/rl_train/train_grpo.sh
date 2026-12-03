#!/usr/bin/env bash
# 自监督 RL: GRPO + attention(TAD) reward 训练 VLM 做 temporal grounding。
# reward = -D(PTD, TAD)  (D=JS|W1); TAD 为**冻结**的离线常量, 存在 parquet extra_info['tad'],
# reward 不碰 GT (见 ../reward/reward_taddist.py)。数据须为**训练集**构建的 verl parquet。
#
# 用法:
#   bash train_grpo.sh                 # 正式训练
#   DRY_RUN=1 bash train_grpo.sh       # 只跑 CALIB_STEPS 步计时校准
#   DATA_DIR=... EXP_NAME=... SSL_ALIGN=w1 REWARD_FILE=... bash train_grpo.sh
set -eo pipefail

# 本脚本自定位: 同目录的 ssl_*/main_grpo_ssl.py/keep_best_ckpt.py, 上级 reward/。无需写死项目路径。
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$HERE:$HERE/../reward:${PYTHONPATH:-}"   # 让 Ray 各进程能 import ssl_attn_hook / ssl_actor_worker / ssl_ray_trainer

# 视频解码后端: 强制 decord (torchcodec/PyAV 在部分环境会崩)。注: qwen_vl_utils 口径与 cv2 抽帧略差(≤1帧)。
export FORCE_QWENVL_VIDEO_READER=decord

# ==== 需按环境填写的外部路径 (占位符) ====
MODEL="${MODEL:-<MODEL_ROOT>/Qwen2.5-VL-3B-Instruct}"     # 基座模型权重目录
DATA_DIR="${DATA_DIR:-<TRAIN_DATA>/verl}"                 # 训练集构建的 verl 数据目录 (含 train/val parquet)
TRAIN_FILE="${TRAIN_FILE:-$DATA_DIR/train.parquet}"       # verl 训练 parquet (由 data_prep 生成, 文件名以实际为准)
VAL_FILE="${VAL_FILE:-$DATA_DIR/val.parquet}"             # verl 验证 parquet
OUT_DIR="${OUT_DIR:-<OUT_DIR>}"                           # 训练产物 (ckpt/tensorboard/日志) 输出根目录
REWARD_FILE="${REWARD_FILE:-$HERE/../reward/reward_taddist.py}"  # 默认=静态 TAD reward (本方法); 可换 reward_ssl_js.py 等

for required in "$MODEL" "$DATA_DIR" "$OUT_DIR"; do
    case "$required" in
        *'<'*|*'>'*) echo "Replace placeholder paths before training: $required" >&2; exit 1 ;;
    esac
done
for required in "$TRAIN_FILE" "$VAL_FILE" "$REWARD_FILE"; do
    [ -f "$required" ] || { echo "Missing input: $required" >&2; exit 1; }
done

# ---- TAD reward 超参 (compute_score 读环境变量) ----
export SSL_TAD_LAYER=${SSL_TAD_LAYER:-28}        # 提 TAD 的 decoder 层
export SSL_ATTN_PRIOR=${SSL_ATTN_PRIOR:-}        # 位置先验 .npy 路径; 设了则 div-debias 去前重偏置(空=不去偏)
export SSL_REALTIME_PRIOR=${SSL_REALTIME_PRIOR:-0}  # 1=实时先验(每步从当批注意力估,EMA更新); 0=固定先验
export SSL_PRIOR_EMA=${SSL_PRIOR_EMA:-0.7}       # 实时先验 EMA 系数
export SSL_WIDTH_LAMBDA=${SSL_WIDTH_LAMBDA:-0.5} # 宽度惩罚系数 λ (防推宽摊平)
export SSL_WMAX=${SSL_WMAX:-0.5}                 # 允许的预测宽度上限(占时长比例)
# ---- 复合 reward (防塌缩): 主对齐 + IoU反常数 + 格式 + 组内多样性 ----
export SSL_ALIGN=${SSL_ALIGN:-w1}                # 主对齐距离: js | w1
export SSL_OUTPUT_PCT=${SSL_OUTPUT_PCT:-0}       # 1=模型输出占时长百分比[0-100]
export SSL_W_ALIGN=${SSL_W_ALIGN:-1.0}           # 主对齐权重
export SSL_W_IOU=${SSL_W_IOU:-0.5}               # IoU(pred, I_a) 反常数互补项权重
export SSL_TAU=${SSL_TAU:-0.5}                   # I_a τ 累计质量阈
export SSL_W_ENDPOINT=${SSL_W_ENDPOINT:-0.0}     # 端点L1惩罚权重(治 start-pin)
export SSL_FORMAT_BONUS=${SSL_FORMAT_BONUS:-0.1} # 合法 [s,e] 格式小正奖
export SSL_DIV_LAMBDA=${SSL_DIV_LAMBDA:-0.3}     # 组内 pred 多样性惩罚系数 (0=关)
export SSL_DIV_THRESH=${SSL_DIV_THRESH:-0.1}     # std 低于此阈值才惩罚(占时长比例)
export SSL_DIV_MODE=${SSL_DIV_MODE:-center}      # center | interval(拦 start-pinning)
# teacher 分布: live(自身实时,会共塌) | frozen(base冻结,稳) | blend(锚住+保自举)
export SSL_TEACHER=${SSL_TEACHER:-frozen}
export SSL_W_FROZEN=${SSL_W_FROZEN:-0.5}         # blend 时 frozen 占比
# ---- 每-prompt JS 权重 w_q (case级"注意力学习率", 乘 advantage 非 reward; 批内归一 mean=1) ----
export SSL_WQ_ENABLE=${SSL_WQ_ENABLE:-0}         # 1=w_q 乘进 advantage; 0=仅监控
export SSL_WQ_TAU=${SSL_WQ_TAU:-0.6}
export SSL_WQ_ALPHA=${SSL_WQ_ALPHA:-10.0}
export SSL_WQ_FLOOR=${SSL_WQ_FLOOR:-0.3}
export SSL_WQ_MAX=${SSL_WQ_MAX:-1.5}

N_GPUS=${N_GPUS:-8}
ROLLOUT_N=${ROLLOUT_N:-8}
TRAIN_BATCH=${TRAIN_BATCH:-64}
PPO_MINI=${PPO_MINI:-32}
MAX_PROMPT=${MAX_PROMPT:-4096}    # 覆盖最长 video prompt
MAX_RESP=${MAX_RESP:-48}          # 输出就 "[s, e]" 十几 token
TOTAL_EPOCHS=${TOTAL_EPOCHS:-5}
LR=${LR:-2e-6}
KL_COEF=${KL_COEF:-0.001}
ENT_COEF=${ENT_COEF:-0.005}       # 熵正则, 防 entropy collapse
ROLLOUT_TEMP=${ROLLOUT_TEMP:-1.1} # rollout 采样温度, 增组内多样性
EXP_NAME=${EXP_NAME:-sapo_grpo_${SSL_ALIGN}}

# ---- DRY_RUN: 只跑几步计时, 不落 ckpt ----
EXTRA=""
if [ "${DRY_RUN:-0}" = "1" ]; then
    CALIB_STEPS=${CALIB_STEPS:-3}
    EXTRA="trainer.total_training_steps=${CALIB_STEPS} trainer.save_freq=-1 trainer.val_before_train=False trainer.test_freq=-1"
    EXP_NAME="${EXP_NAME}_dryrun"
fi
if [ -n "${TOTAL_STEPS:-}" ]; then
    EXTRA="$EXTRA trainer.total_training_steps=$TOTAL_STEPS"
fi

RUN_DIR="$OUT_DIR/$EXP_NAME"; mkdir -p "$RUN_DIR"
export TENSORBOARD_DIR="$RUN_DIR/tensorboard"
LOG_FILE="$RUN_DIR/train.log"

# ---- 后台: 自动保留最高 mIoU ckpt (与训练解耦; DRY_RUN 跳过) ----
if [ "${DRY_RUN:-0}" != "1" ]; then
    python3 "$HERE/keep_best_ckpt.py" --run "$RUN_DIR" --watch 60 >"$RUN_DIR/_keeper.log" 2>&1 &
    MON_KEEP=$!
    trap "kill $MON_KEEP 2>/dev/null" EXIT
fi

python3 "$HERE/main_grpo_ssl.py" \
    algorithm.adv_estimator=grpo \
    data.train_files="$TRAIN_FILE" \
    data.val_files="$VAL_FILE" \
    data.train_batch_size=$TRAIN_BATCH \
    data.max_prompt_length=$MAX_PROMPT \
    data.max_response_length=$MAX_RESP \
    data.filter_overlong_prompts=False \
    data.truncation=error \
    data.image_key=images \
    data.video_key=videos \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path="$MODEL" \
    actor_rollout_ref.model.trust_remote_code=True \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr=$LR \
    actor_rollout_ref.actor.ppo_mini_batch_size=$PPO_MINI \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=$KL_COEF \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=$ENT_COEF \
    actor_rollout_ref.actor.checkpoint.save_contents=['hf_model'] \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.name=sglang \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.40 \
    actor_rollout_ref.rollout.n=$ROLLOUT_N \
    actor_rollout_ref.rollout.temperature=$ROLLOUT_TEMP \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    custom_reward_function.path="$REWARD_FILE" \
    custom_reward_function.name=compute_score \
    reward_model.reward_manager=naive \
    reward_model.use_reward_loop=False \
    trainer.critic_warmup=0 \
    trainer.logger='[console,tensorboard]' \
    trainer.project_name=attn_ssl_grounding \
    trainer.experiment_name="$EXP_NAME" \
    trainer.default_local_dir="$OUT_DIR/$EXP_NAME" \
    trainer.n_gpus_per_node=$N_GPUS \
    trainer.nnodes=1 \
    trainer.save_freq=${SAVE_FREQ:-20} \
    trainer.test_freq=${TEST_FREQ:-20} \
    trainer.max_actor_ckpt_to_keep=${CKPT_KEEP:-3} \
    trainer.total_epochs=$TOTAL_EPOCHS \
    $EXTRA \
    2>&1 | tee "$LOG_FILE"
