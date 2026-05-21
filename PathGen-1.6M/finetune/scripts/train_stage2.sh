#!/usr/bin/env bash
# =============================================================================
# UniPath Stage-2: Stable Diffusion LoRA
# =============================================================================
# Trains: SD UNet LoRA adapters.
# Frozen: SD VAE, SD text encoder, UNet base weights.
#
# Loss: diffusion denoising MSE only.
#
# Prerequisites:
#   1. Run train_stage1.sh → STAGE1_DIR/final
#   2. Optional CORR_DIR/category_map.json is only needed later for feedback/eval
# =============================================================================

set -euo pipefail

DATA_ROOT="${DATA_ROOT:-/data/yuhaowang}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/data/yuhaowang/UniPath}"
BASE_MODEL="${BASE_MODEL:-runwayml/stable-diffusion-v1-5}"
MIXED_PRECISION="${MIXED_PRECISION:-bf16}"
TRAIN_DATA_RATIO="${TRAIN_DATA_RATIO:-1.0}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-2}"
MIN_FREE_CHECKPOINT_GB="${MIN_FREE_CHECKPOINT_GB:-20}"
RESUME_FROM_CHECKPOINT="${RESUME_FROM_CHECKPOINT:-}"
UNET_LORA_RANK="${UNET_LORA_RANK:-64}"
UNET_LORA_ALPHA="${UNET_LORA_ALPHA:-64}"
UNET_LORA_DROPOUT="${UNET_LORA_DROPOUT:-0.05}"
UNIPATH_DISTRIBUTED_BACKEND="${UNIPATH_DISTRIBUTED_BACKEND:-nccl}"
NCCL_NVLS_ENABLE="${NCCL_NVLS_ENABLE:-0}"
export UNIPATH_DISTRIBUTED_BACKEND
export NCCL_NVLS_ENABLE

JSON_PATH="${JSON_PATH:-${DATA_ROOT}/PathGen-1.6M_with_category.json}"
IMAGE_DIR="${IMAGE_DIR:-${DATA_ROOT}/PathGen}"
CORR_DIR="${OUTPUT_ROOT}/correlation"
STAGE1_DIR="${OUTPUT_ROOT}/stage1"
STAGE2_DIR="${OUTPUT_ROOT}/stage2"

NGPU="${NGPU:-8}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$(dirname "${SCRIPT_DIR}")"

echo "============================================================"
echo "  UniPath Stage-2 — Stable Diffusion LoRA"
echo "  JSON    : ${JSON_PATH}"
echo "  Images  : ${IMAGE_DIR}"
echo "  SD model: ${BASE_MODEL}"
echo "  Out     : ${STAGE2_DIR}"
echo "  Ratio   : ${TRAIN_DATA_RATIO}"
echo "  LoRA    : rank=${UNET_LORA_RANK}, alpha=${UNET_LORA_ALPHA}"
echo "  DDP     : ${UNIPATH_DISTRIBUTED_BACKEND}"
echo "  NVLS    : ${NCCL_NVLS_ENABLE}"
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

${LAUNCH} train_unipath_stage2.py \
    --json_path      "${JSON_PATH}" \
    --image_dir      "${IMAGE_DIR}" \
    --base_model     "${BASE_MODEL}" \
    --output_dir     "${STAGE2_DIR}" \
    "${RESUME_ARGS[@]}" \
    \
    --vae_resolution 512 \
    --epochs         5 \
    --batch_size     16 \
    --learning_rate  1e-4 \
    --lora_rank      "${UNET_LORA_RANK}" \
    --lora_alpha     "${UNET_LORA_ALPHA}" \
    --lora_dropout   "${UNET_LORA_DROPOUT}" \
    --weight_decay   1e-2 \
    --warmup_ratio   0.05 \
    --max_grad_norm  1.0 \
    --num_workers    8 \
    --gradient_accumulation_steps 2 \
    --save_every_steps 1000 \
    --save_total_limit "${SAVE_TOTAL_LIMIT}" \
    --min_free_checkpoint_gb "${MIN_FREE_CHECKPOINT_GB}" \
    --mixed_precision "${MIXED_PRECISION}" \
    --train_data_ratio "${TRAIN_DATA_RATIO}" \
    --seed           42

echo "Stage-2 training done. Final model: ${STAGE2_DIR}/final"
