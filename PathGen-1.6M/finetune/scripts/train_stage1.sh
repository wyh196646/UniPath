#!/usr/bin/env bash
# =============================================================================
# UniPath Stage-1: Understanding Training
# =============================================================================
# Trains: PathGen-CLIP LoRA adapters.
#
# Loss:
#   L = semantic matching only.
#
# =============================================================================

set -euo pipefail

DATA_ROOT="${DATA_ROOT:-/data/yuhaowang}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/data/yuhaowang/UniPath}"
CLIP_MODEL="${CLIP_MODEL:-jamessyx/pathgenclip-vit-large-patch14-hf}"
MIXED_PRECISION="${MIXED_PRECISION:-bf16}"
TRAIN_DATA_RATIO="${TRAIN_DATA_RATIO:-1.0}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-2}"
MIN_FREE_CHECKPOINT_GB="${MIN_FREE_CHECKPOINT_GB:-20}"
RESUME_FROM_CHECKPOINT="${RESUME_FROM_CHECKPOINT:-}"
CLIP_LORA_RANK="${CLIP_LORA_RANK:-32}"
CLIP_LORA_ALPHA="${CLIP_LORA_ALPHA:-64}"
CLIP_LORA_DROPOUT="${CLIP_LORA_DROPOUT:-0.05}"
UNIPATH_DISTRIBUTED_BACKEND="${UNIPATH_DISTRIBUTED_BACKEND:-nccl}"
NCCL_NVLS_ENABLE="${NCCL_NVLS_ENABLE:-0}"
export UNIPATH_DISTRIBUTED_BACKEND
export NCCL_NVLS_ENABLE

JSON_PATH="${JSON_PATH:-${DATA_ROOT}/PathGen-1.6M_with_category.json}"
IMAGE_DIR="${IMAGE_DIR:-${DATA_ROOT}/PathGen}"
CORR_DIR="${OUTPUT_ROOT}/correlation"
STAGE1_DIR="${OUTPUT_ROOT}/stage1"

NGPU="${NGPU:-8}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$(dirname "${SCRIPT_DIR}")"

echo "============================================================"
echo "  UniPath Stage-1 — Understanding Training"
echo "  JSON  : ${JSON_PATH}"
echo "  Images: ${IMAGE_DIR}"
echo "  Out   : ${STAGE1_DIR}"
echo "  Ratio : ${TRAIN_DATA_RATIO}"
echo "  CLIP  : LoRA rank=${CLIP_LORA_RANK}, alpha=${CLIP_LORA_ALPHA}"
echo "  DDP   : ${UNIPATH_DISTRIBUTED_BACKEND}"
echo "  NVLS  : ${NCCL_NVLS_ENABLE}"
echo "============================================================"

if [[ "${NGPU}" -gt 1 ]]; then
    LAUNCH="torchrun --standalone --nproc_per_node=${NGPU}"
else
    LAUNCH="python"
fi

RESUME_ARGS=()
if [[ -n "${RESUME_FROM_CHECKPOINT}" ]]; then
    RESUME_ARGS=(--resume_from_checkpoint "${RESUME_FROM_CHECKPOINT}")
fi

${LAUNCH} train_unipath_stage1.py \
    --json_path          "${JSON_PATH}" \
    --image_dir          "${IMAGE_DIR}" \
    --output_dir         "${STAGE1_DIR}" \
    --clip_model         "${CLIP_MODEL}" \
    "${RESUME_ARGS[@]}" \
    \
    --epochs             10 \
    --batch_size         64 \
    --learning_rate      1e-4 \
    --lora_rank          "${CLIP_LORA_RANK}" \
    --lora_alpha         "${CLIP_LORA_ALPHA}" \
    --lora_dropout       "${CLIP_LORA_DROPOUT}" \
    --weight_decay       1e-2 \
    --warmup_ratio       0.05 \
    --max_grad_norm      1.0 \
    --num_workers        8 \
    --gradient_accumulation_steps 1 \
    --save_every_steps   2000 \
    --save_total_limit   "${SAVE_TOTAL_LIMIT}" \
    --min_free_checkpoint_gb "${MIN_FREE_CHECKPOINT_GB}" \
    --mixed_precision    "${MIXED_PRECISION}" \
    --train_data_ratio   "${TRAIN_DATA_RATIO}" \
    \
    --temperature        0.07 \
    --target_temperature 0.07 \
    --seed               42

echo "Stage-1 training done. Final model: ${STAGE1_DIR}/final"
