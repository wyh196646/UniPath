#!/usr/bin/env bash
# =============================================================================
# UniPath explicit feedback loop
# =============================================================================
# Step 3a: generate candidate pathology patches from Stage-2
# Step 3b: score by PathGen-CLIP semantic alignment
# Step 3c: train Stage-3 understanding on original + filtered generated data
# =============================================================================

set -euo pipefail

DATA_ROOT="${DATA_ROOT:-/data/yuhaowang}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/data/yuhaowang/UniPath}"
BASE_MODEL="${BASE_MODEL:-runwayml/stable-diffusion-v1-5}"
CLIP_MODEL="${CLIP_MODEL:-jamessyx/pathgenclip-vit-large-patch14-hf}"
MIXED_PRECISION="${MIXED_PRECISION:-bf16}"

JSON_PATH="${JSON_PATH:-${DATA_ROOT}/PathGen-1.6M_with_category.json}"
IMAGE_DIR="${IMAGE_DIR:-${DATA_ROOT}/PathGen}"
CORR_DIR="${OUTPUT_ROOT}/correlation"
STAGE2_DIR="${OUTPUT_ROOT}/stage2"
STAGE3_DIR="${OUTPUT_ROOT}/stage3"
FEEDBACK_DIR="${OUTPUT_ROOT}/feedback_stage3"

NGPU="${NGPU:-8}"
FEEDBACK_MAX_PROMPTS="${FEEDBACK_MAX_PROMPTS:-256}"
FEEDBACK_PROMPTS_PER_CATEGORY="${FEEDBACK_PROMPTS_PER_CATEGORY:-0}"
FEEDBACK_IMAGES_PER_PROMPT="${FEEDBACK_IMAGES_PER_PROMPT:-1}"
FEEDBACK_KEEP_TOP_PERCENT="${FEEDBACK_KEEP_TOP_PERCENT:-30}"
FEEDBACK_MIN_CLASSIFIER_SCORE="${FEEDBACK_MIN_CLASSIFIER_SCORE:-0.0}"
FEEDBACK_MIN_SEMANTIC_SCORE="${FEEDBACK_MIN_SEMANTIC_SCORE:--1.0}"

STAGE3_EPOCHS="${STAGE3_EPOCHS:-5}"
STAGE3_BATCH_SIZE="${STAGE3_BATCH_SIZE:-64}"
STAGE3_LR="${STAGE3_LR:-5e-4}"
STAGE3_SAVE_TOTAL_LIMIT="${STAGE3_SAVE_TOTAL_LIMIT:-2}"
STAGE3_MIN_FREE_CHECKPOINT_GB="${STAGE3_MIN_FREE_CHECKPOINT_GB:-20}"

UNIPATH_DISTRIBUTED_BACKEND="${UNIPATH_DISTRIBUTED_BACKEND:-nccl}"
NCCL_NVLS_ENABLE="${NCCL_NVLS_ENABLE:-0}"
export UNIPATH_DISTRIBUTED_BACKEND
export NCCL_NVLS_ENABLE

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FINETUNE_DIR="$(dirname "${SCRIPT_DIR}")"
cd "${FINETUNE_DIR}"

echo "============================================================"
echo "  UniPath Explicit Feedback + Stage-3"
echo "  JSON      : ${JSON_PATH}"
echo "  Images    : ${IMAGE_DIR}"
echo "  Corr      : ${CORR_DIR}"
echo "  Stage-2   : ${STAGE2_DIR}/final"
echo "  Feedback  : ${FEEDBACK_DIR}"
echo "  Stage-3   : ${STAGE3_DIR}"
echo "  GPU(s)    : ${NGPU}"
echo "============================================================"

python generate_feedback_dataset.py \
    --json_path                 "${JSON_PATH}" \
    --image_dir                 "${IMAGE_DIR}" \
    --corr_dir                  "${CORR_DIR}" \
    --checkpoint_dir            "${STAGE2_DIR}/final" \
    --base_model                "${BASE_MODEL}" \
    --clip_model                "${CLIP_MODEL}" \
    --output_dir                "${FEEDBACK_DIR}" \
    --max_prompts               "${FEEDBACK_MAX_PROMPTS}" \
    --prompts_per_category      "${FEEDBACK_PROMPTS_PER_CATEGORY}" \
    --num_images_per_prompt     "${FEEDBACK_IMAGES_PER_PROMPT}" \
    --keep_top_percent          "${FEEDBACK_KEEP_TOP_PERCENT}" \
    --min_classifier_score      "${FEEDBACK_MIN_CLASSIFIER_SCORE}" \
    --min_semantic_score        "${FEEDBACK_MIN_SEMANTIC_SCORE}" \
    --mixed_precision           "${MIXED_PRECISION}" \
    --seed                      42

if [[ "${NGPU}" -gt 1 ]]; then
    LAUNCH="torchrun --standalone --nproc_per_node=${NGPU}"
else
    LAUNCH="python"
fi

${LAUNCH} train_unipath_stage3.py \
    --json_path          "${FEEDBACK_DIR}/augmented_train.json" \
    --image_dir          "${IMAGE_DIR}" \
    --output_dir         "${STAGE3_DIR}" \
    --init_checkpoint_dir "${STAGE2_DIR}/final" \
    --clip_model         "${CLIP_MODEL}" \
    \
    --epochs             "${STAGE3_EPOCHS}" \
    --batch_size         "${STAGE3_BATCH_SIZE}" \
    --learning_rate      "${STAGE3_LR}" \
    --weight_decay       1e-2 \
    --warmup_ratio       0.05 \
    --max_grad_norm      1.0 \
    --num_workers        8 \
    --gradient_accumulation_steps 1 \
    --save_every_steps   2000 \
    --save_total_limit   "${STAGE3_SAVE_TOTAL_LIMIT}" \
    --min_free_checkpoint_gb "${STAGE3_MIN_FREE_CHECKPOINT_GB}" \
    --mixed_precision    "${MIXED_PRECISION}" \
    --train_data_ratio   1.0 \
    \
    --lambda_match       0.50 \
    --lambda_anchor      0.05 \
    --temperature        0.07 \
    --target_temperature 0.07 \
    --seed               42

echo "Stage-3 training done. Final model: ${STAGE3_DIR}/final"
