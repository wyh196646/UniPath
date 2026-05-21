#!/usr/bin/env bash
# =============================================================================
# UniPath Stage-3: Understanding training on original + feedback data
# =============================================================================

set -euo pipefail

DATA_ROOT="${DATA_ROOT:-/data/yuhaowang}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/data/yuhaowang/UniPath}"
CLIP_MODEL="${CLIP_MODEL:-jamessyx/pathgenclip-vit-large-patch14-hf}"
MIXED_PRECISION="${MIXED_PRECISION:-bf16}"

IMAGE_DIR="${IMAGE_DIR:-${DATA_ROOT}/PathGen}"
STAGE2_DIR="${OUTPUT_ROOT}/stage2"
STAGE3_DIR="${OUTPUT_ROOT}/stage3"
FEEDBACK_JSON="${FEEDBACK_JSON:-${OUTPUT_ROOT}/feedback_stage3/augmented_train.json}"

NGPU="${NGPU:-8}"
EPOCHS="${EPOCHS:-5}"
BATCH_SIZE="${BATCH_SIZE:-64}"
LEARNING_RATE="${LEARNING_RATE:-5e-4}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-2}"
MIN_FREE_CHECKPOINT_GB="${MIN_FREE_CHECKPOINT_GB:-20}"

UNIPATH_DISTRIBUTED_BACKEND="${UNIPATH_DISTRIBUTED_BACKEND:-nccl}"
NCCL_NVLS_ENABLE="${NCCL_NVLS_ENABLE:-0}"
export UNIPATH_DISTRIBUTED_BACKEND
export NCCL_NVLS_ENABLE

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$(dirname "${SCRIPT_DIR}")"

if [[ "${NGPU}" -gt 1 ]]; then
    LAUNCH="torchrun --standalone --nproc_per_node=${NGPU}"
else
    LAUNCH="python"
fi

${LAUNCH} train_unipath_stage3.py \
    --json_path          "${FEEDBACK_JSON}" \
    --image_dir          "${IMAGE_DIR}" \
    --output_dir         "${STAGE3_DIR}" \
    --init_checkpoint_dir "${STAGE2_DIR}/final" \
    --clip_model         "${CLIP_MODEL}" \
    \
    --epochs             "${EPOCHS}" \
    --batch_size         "${BATCH_SIZE}" \
    --learning_rate      "${LEARNING_RATE}" \
    --weight_decay       1e-2 \
    --warmup_ratio       0.05 \
    --max_grad_norm      1.0 \
    --num_workers        8 \
    --gradient_accumulation_steps 1 \
    --save_every_steps   2000 \
    --save_total_limit   "${SAVE_TOTAL_LIMIT}" \
    --min_free_checkpoint_gb "${MIN_FREE_CHECKPOINT_GB}" \
    --mixed_precision    "${MIXED_PRECISION}" \
    --train_data_ratio   1.0 \
    \
    --lambda_match       0.50 \
    --lambda_anchor      0.05 \
    --temperature        0.07 \
    --target_temperature 0.07 \
    --seed               42

echo "Stage-3 training done. Final model: ${STAGE3_DIR}/final"
