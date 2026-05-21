
set -euo pipefail

# ─── Paths ────────────────────────────────────────────────────────────────────
DATA_ROOT="${DATA_ROOT:-/data/yuhaowang}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/data/yuhaowang/UniPath}"
BASE_MODEL="${BASE_MODEL:-runwayml/stable-diffusion-v1-5}"
CLIP_MODEL="${CLIP_MODEL:-jamessyx/pathgenclip-vit-large-patch14-hf}"

JSON_PATH="${JSON_PATH:-${DATA_ROOT}/PathGen-1.6M_with_category.json}"
IMAGE_DIR="${IMAGE_DIR:-${DATA_ROOT}/PathGen}"

CORR_DIR="${CORR_DIR:-${OUTPUT_ROOT}/correlation}"
STAGE1_DIR="${STAGE1_DIR:-${OUTPUT_ROOT}/stage1}"
STAGE2_DIR="${STAGE2_DIR:-${OUTPUT_ROOT}/stage2}"
FEEDBACK_DIR="${FEEDBACK_DIR:-${OUTPUT_ROOT}/feedback_stage3}"
STAGE3_DIR="${STAGE3_DIR:-${OUTPUT_ROOT}/stage3}"
INFERENCE_DIR="${INFERENCE_DIR:-${OUTPUT_ROOT}/inference_final}"

# ─── Hardware / precision ────────────────────────────────────────────────────
NGPU="${NGPU:-8}"
MIXED_PRECISION="${MIXED_PRECISION:-bf16}"
UNIPATH_DISTRIBUTED_BACKEND="${UNIPATH_DISTRIBUTED_BACKEND:-nccl}"
NCCL_NVLS_ENABLE="${NCCL_NVLS_ENABLE:-0}"
export UNIPATH_DISTRIBUTED_BACKEND
export NCCL_NVLS_ENABLE

# ─── Shared data controls ─────────────────────────────────────────────────────
TRAIN_DATA_RATIO="${TRAIN_DATA_RATIO:-1.0}"
STAGE1_TRAIN_DATA_RATIO="${STAGE1_TRAIN_DATA_RATIO:-${TRAIN_DATA_RATIO}}"
STAGE2_TRAIN_DATA_RATIO="${STAGE2_TRAIN_DATA_RATIO:-${TRAIN_DATA_RATIO}}"

# ─── Stage-1 hyperparameters ──────────────────────────────────────────────────
STAGE1_EPOCHS="${STAGE1_EPOCHS:-10}"
STAGE1_BATCH_SIZE="${STAGE1_BATCH_SIZE:-96}"
STAGE1_LR="${STAGE1_LR:-5e-4}"
STAGE1_GRAD_ACCUM="${STAGE1_GRAD_ACCUM:-1}"
STAGE1_SAVE_EVERY="${STAGE1_SAVE_EVERY:-2000}"
STAGE1_NUM_WORKERS="${STAGE1_NUM_WORKERS:-12}"
STAGE1_SAVE_TOTAL_LIMIT="${STAGE1_SAVE_TOTAL_LIMIT:-2}"
STAGE1_MIN_FREE_CHECKPOINT_GB="${STAGE1_MIN_FREE_CHECKPOINT_GB:-20}"
STAGE1_RESUME_FROM_CHECKPOINT="${STAGE1_RESUME_FROM_CHECKPOINT:-}"

# ─── Stage-2 hyperparameters ──────────────────────────────────────────────────
STAGE2_EPOCHS="${STAGE2_EPOCHS:-5}"
STAGE2_BATCH_SIZE="${STAGE2_BATCH_SIZE:-32}"
STAGE2_LR="${STAGE2_LR:-1e-5}"
STAGE2_GRAD_ACCUM="${STAGE2_GRAD_ACCUM:-2}"
STAGE2_SAVE_EVERY="${STAGE2_SAVE_EVERY:-1000}"
STAGE2_NUM_WORKERS="${STAGE2_NUM_WORKERS:-8}"
STAGE2_SAVE_TOTAL_LIMIT="${STAGE2_SAVE_TOTAL_LIMIT:-2}"
STAGE2_MIN_FREE_CHECKPOINT_GB="${STAGE2_MIN_FREE_CHECKPOINT_GB:-20}"
STAGE2_RESUME_FROM_CHECKPOINT="${STAGE2_RESUME_FROM_CHECKPOINT:-}"
UNET_TRAIN_SCOPE="${UNET_TRAIN_SCOPE:-xattn}"
UNET_LR="${UNET_LR:-${STAGE2_LR}}"
COND_DROPOUT_PROB="${COND_DROPOUT_PROB:-0.1}"

# ─── Explicit feedback controls ───────────────────────────────────────────────
FEEDBACK_MAX_PROMPTS="${FEEDBACK_MAX_PROMPTS:-256}"
FEEDBACK_PROMPTS_PER_CATEGORY="${FEEDBACK_PROMPTS_PER_CATEGORY:-0}"
FEEDBACK_IMAGES_PER_PROMPT="${FEEDBACK_IMAGES_PER_PROMPT:-1}"
FEEDBACK_KEEP_TOP_PERCENT="${FEEDBACK_KEEP_TOP_PERCENT:-30}"
FEEDBACK_MIN_CLASSIFIER_SCORE="${FEEDBACK_MIN_CLASSIFIER_SCORE:-0.0}"
FEEDBACK_MIN_SEMANTIC_SCORE="${FEEDBACK_MIN_SEMANTIC_SCORE:--1.0}"
FEEDBACK_NUM_STEPS="${FEEDBACK_NUM_STEPS:-30}"
FEEDBACK_GUIDANCE_SCALE="${FEEDBACK_GUIDANCE_SCALE:-7.0}"
# Kept for compatibility with old feedback filtering. Category-classifier
# scoring has been removed, so this defaults to enabled and should normally
# stay enabled.
FEEDBACK_ALLOW_CLASSIFIER_MISMATCH="${FEEDBACK_ALLOW_CLASSIFIER_MISMATCH:-1}"

# ─── Stage-3 hyperparameters ──────────────────────────────────────────────────
STAGE3_EPOCHS="${STAGE3_EPOCHS:-5}"
STAGE3_BATCH_SIZE="${STAGE3_BATCH_SIZE:-64}"
STAGE3_LR="${STAGE3_LR:-5e-4}"
STAGE3_GRAD_ACCUM="${STAGE3_GRAD_ACCUM:-1}"
STAGE3_SAVE_EVERY="${STAGE3_SAVE_EVERY:-2000}"
STAGE3_NUM_WORKERS="${STAGE3_NUM_WORKERS:-8}"
STAGE3_SAVE_TOTAL_LIMIT="${STAGE3_SAVE_TOTAL_LIMIT:-2}"
STAGE3_MIN_FREE_CHECKPOINT_GB="${STAGE3_MIN_FREE_CHECKPOINT_GB:-20}"

# ─── Optional skips for resume/manual workflows ───────────────────────────────
SKIP_CORRELATION="${SKIP_CORRELATION:-0}"
SKIP_STAGE1="${SKIP_STAGE1:-0}"
SKIP_STAGE2="${SKIP_STAGE2:-0}"
SKIP_FEEDBACK="${SKIP_FEEDBACK:-0}"
SKIP_STAGE3="${SKIP_STAGE3:-0}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FINETUNE_DIR="$(dirname "${SCRIPT_DIR}")"
cd "${FINETUNE_DIR}"

_launch() {
    if [[ "${NGPU}" -gt 1 ]]; then
        torchrun --standalone --nproc_per_node="${NGPU}" "$@"
    else
        python "$@"
    fi
}

_require_path() {
    local path="$1"
    local label="$2"
    if [[ ! -e "${path}" ]]; then
        echo "ERROR: ${label} not found: ${path}" >&2
        exit 1
    fi
}

echo "============================================================"
echo "  UniPath Three-Stage Training"
echo "  JSON      : ${JSON_PATH}"
echo "  Images    : ${IMAGE_DIR}"
echo "  Output    : ${OUTPUT_ROOT}"
echo "  Corr      : ${CORR_DIR}"
echo "  Stage-1   : ${STAGE1_DIR}"
echo "  Stage-2   : ${STAGE2_DIR}"
echo "  Feedback  : ${FEEDBACK_DIR}"
echo "  Stage-3   : ${STAGE3_DIR}"
echo "  Inference : ${INFERENCE_DIR}"
echo "  GPU(s)    : ${NGPU}"
echo "  Precision : ${MIXED_PRECISION}"
echo "  CLIP      : frozen"
echo "  UNet train: ${UNET_TRAIN_SCOPE}"
echo "  UNet LR   : ${UNET_LR}"
echo "============================================================"

_require_path "${JSON_PATH}" "JSON_PATH"
_require_path "${IMAGE_DIR}" "IMAGE_DIR"

# =============================================================================
# Step 0 — Correlation
# =============================================================================
# Auto-skip if outputs already exist (unless FORCE_CORRELATION=1)
if [[ "${FORCE_CORRELATION:-0}" != "1" ]] && \
   [[ -f "${CORR_DIR}/category_map.json" ]]; then
    echo ""
    echo "[Step 0] Auto-skipped: correlation outputs already exist in ${CORR_DIR}"
    SKIP_CORRELATION=1
fi
if [[ "${SKIP_CORRELATION}" == "1" ]]; then
    echo ""
    echo "[Step 0] Skipped correlation. Expecting existing: ${CORR_DIR}"
else
    echo ""
    echo "[Step 0] Computing pathological correlation coefficients..."
    python compute_correlation.py \
        --json_path  "${JSON_PATH}" \
        --output_dir "${CORR_DIR}"
fi
_require_path "${CORR_DIR}/category_map.json" "category_map.json"

# =============================================================================
# Step 1 — Stage-1 understanding
# =============================================================================
# Auto-skip if final checkpoint already exists (unless FORCE_STAGE1=1)
if [[ "${FORCE_STAGE1:-0}" != "1" ]] && [[ -f "${STAGE1_DIR}/final/model.pt" ]]; then
    echo ""
    echo "[Step 1] Auto-skipped: Stage-1 checkpoint already exists at ${STAGE1_DIR}/final/model.pt"
    SKIP_STAGE1=1
fi
if [[ "${SKIP_STAGE1}" == "1" ]]; then
    echo ""
    echo "[Step 1] Skipped Stage-1. Expecting existing: ${STAGE1_DIR}/final"
else
    echo ""
    echo "[Step 1] Training Stage-1 understanding..."
    STAGE1_RESUME_ARGS=()
    if [[ -n "${STAGE1_RESUME_FROM_CHECKPOINT}" ]]; then
        STAGE1_RESUME_ARGS=(--resume_from_checkpoint "${STAGE1_RESUME_FROM_CHECKPOINT}")
    fi
    _launch train_unipath_stage1.py \
        --json_path          "${JSON_PATH}" \
        --image_dir          "${IMAGE_DIR}" \
        --output_dir         "${STAGE1_DIR}" \
        --clip_model         "${CLIP_MODEL}" \
        "${STAGE1_RESUME_ARGS[@]}" \
        \
        --dropout            0.1 \
        \
        --epochs             "${STAGE1_EPOCHS}" \
        --batch_size         "${STAGE1_BATCH_SIZE}" \
        --learning_rate      "${STAGE1_LR}" \
        --weight_decay       1e-2 \
        --warmup_ratio       0.05 \
        --max_grad_norm      1.0 \
        --num_workers        "${STAGE1_NUM_WORKERS}" \
        --gradient_accumulation_steps "${STAGE1_GRAD_ACCUM}" \
        --save_every_steps   "${STAGE1_SAVE_EVERY}" \
        --save_total_limit   "${STAGE1_SAVE_TOTAL_LIMIT}" \
        --min_free_checkpoint_gb "${STAGE1_MIN_FREE_CHECKPOINT_GB}" \
        --mixed_precision    "${MIXED_PRECISION}" \
        --train_data_ratio   "${STAGE1_TRAIN_DATA_RATIO}" \
        \
        --lambda_match       0.50 \
        --lambda_anchor      0.05 \
        --temperature        0.07 \
        --target_temperature 0.07 \
        --seed               42
fi
_require_path "${STAGE1_DIR}/final/model.pt" "Stage-1 final checkpoint"

# =============================================================================
# Step 2 — Stage-2 joint training
# =============================================================================
# Auto-skip if final checkpoint already exists (unless FORCE_STAGE2=1)
if [[ "${FORCE_STAGE2:-0}" != "1" ]] && \
   [[ -f "${STAGE2_DIR}/final/model.pt" ]] && \
   [[ -d "${STAGE2_DIR}/final/unet" ]]; then
    echo ""
    echo "[Step 2] Auto-skipped: Stage-2 checkpoint already exists at ${STAGE2_DIR}/final/"
    SKIP_STAGE2=1
fi
if [[ "${SKIP_STAGE2}" == "1" ]]; then
    echo ""
    echo "[Step 2] Skipped Stage-2. Expecting existing: ${STAGE2_DIR}/final"
else
    echo ""
    echo "[Step 2] Training Stage-2 joint understanding + diffusion..."
    STAGE2_RESUME_ARGS=()
    if [[ -n "${STAGE2_RESUME_FROM_CHECKPOINT}" ]]; then
        STAGE2_RESUME_ARGS=(--resume_from_checkpoint "${STAGE2_RESUME_FROM_CHECKPOINT}")
    fi
    _launch train_unipath_stage2.py \
        --json_path      "${JSON_PATH}" \
        --image_dir      "${IMAGE_DIR}" \
        --stage1_dir     "${STAGE1_DIR}/final" \
        --base_model     "${BASE_MODEL}" \
        --output_dir     "${STAGE2_DIR}" \
        "${STAGE2_RESUME_ARGS[@]}" \
        \
        --vae_resolution 512 \
        --epochs         "${STAGE2_EPOCHS}" \
        --batch_size     "${STAGE2_BATCH_SIZE}" \
        --learning_rate      "${STAGE2_LR}" \
        --unet_train_scope   "${UNET_TRAIN_SCOPE}" \
        --unet_learning_rate "${UNET_LR}" \
        --weight_decay   1e-2 \
        --warmup_ratio   0.05 \
        --max_grad_norm  1.0 \
        --num_workers    "${STAGE2_NUM_WORKERS}" \
        --gradient_accumulation_steps "${STAGE2_GRAD_ACCUM}" \
        --save_every_steps "${STAGE2_SAVE_EVERY}" \
        --save_total_limit "${STAGE2_SAVE_TOTAL_LIMIT}" \
        --min_free_checkpoint_gb "${STAGE2_MIN_FREE_CHECKPOINT_GB}" \
        --mixed_precision "${MIXED_PRECISION}" \
        --train_data_ratio "${STAGE2_TRAIN_DATA_RATIO}" \
        --temperature    0.07 \
        \
        --lambda_u       0.20 \
        --lambda_cond_align 0.25 \
        --lambda_diff    0.55 \
        --lambda_match   0.50 \
        --lambda_anchor  0.05 \
        --target_temperature 0.07 \
        --cond_dropout_prob "${COND_DROPOUT_PROB}" \
        --seed           42
fi
_require_path "${STAGE2_DIR}/final/model.pt" "Stage-2 understanding checkpoint"
_require_path "${STAGE2_DIR}/final/unet" "Stage-2 UNet checkpoint"

# =============================================================================
# Step 3a/3b — Explicit feedback generation and filtering
# =============================================================================
# Auto-skip if augmented_train.json already exists (unless FORCE_FEEDBACK=1)
if [[ "${FORCE_FEEDBACK:-0}" != "1" ]] && [[ -f "${FEEDBACK_DIR}/augmented_train.json" ]]; then
    echo ""
    echo "[Step 3a] Auto-skipped: feedback dataset already exists at ${FEEDBACK_DIR}/augmented_train.json"
    SKIP_FEEDBACK=1
fi
if [[ "${SKIP_FEEDBACK}" == "1" ]]; then
    echo ""
    echo "[Step 3a] Skipped feedback generation. Expecting existing: ${FEEDBACK_DIR}/augmented_train.json"
else
    echo ""
    echo "[Step 3a] Generating and filtering explicit-feedback samples..."
    FEEDBACK_MISMATCH_FLAG=()
    if [[ "${FEEDBACK_ALLOW_CLASSIFIER_MISMATCH}" != "0" ]]; then
        FEEDBACK_MISMATCH_FLAG=(--allow_classifier_mismatch)
    fi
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
        --num_steps                 "${FEEDBACK_NUM_STEPS}" \
        --guidance_scale            "${FEEDBACK_GUIDANCE_SCALE}" \
        --keep_top_percent          "${FEEDBACK_KEEP_TOP_PERCENT}" \
        --min_classifier_score      "${FEEDBACK_MIN_CLASSIFIER_SCORE}" \
        --min_semantic_score        "${FEEDBACK_MIN_SEMANTIC_SCORE}" \
        --mixed_precision           "${MIXED_PRECISION}" \
        --seed                      42 \
        "${FEEDBACK_MISMATCH_FLAG[@]}"
fi
_require_path "${FEEDBACK_DIR}/augmented_train.json" "feedback augmented_train.json"

# =============================================================================
# Step 3c — Stage-3 understanding retraining
# =============================================================================
# Auto-skip if final checkpoint already exists (unless FORCE_STAGE3=1)
if [[ "${FORCE_STAGE3:-0}" != "1" ]] && [[ -f "${STAGE3_DIR}/final/model.pt" ]]; then
    echo ""
    echo "[Step 3c] Auto-skipped: Stage-3 checkpoint already exists at ${STAGE3_DIR}/final/model.pt"
    SKIP_STAGE3=1
fi
if [[ "${SKIP_STAGE3}" == "1" ]]; then
    echo ""
    echo "[Step 3c] Skipped Stage-3. Expecting existing: ${STAGE3_DIR}/final"
else
    echo ""
    echo "[Step 3c] Training Stage-3 understanding on augmented data..."
    _launch train_unipath_stage3.py \
        --json_path          "${FEEDBACK_DIR}/augmented_train.json" \
        --image_dir          "${IMAGE_DIR}" \
        --output_dir          "${STAGE3_DIR}" \
        --init_checkpoint_dir "${STAGE2_DIR}/final" \
        --clip_model          "${CLIP_MODEL}" \
        \
        --epochs             "${STAGE3_EPOCHS}" \
        --batch_size         "${STAGE3_BATCH_SIZE}" \
        --learning_rate      "${STAGE3_LR}" \
        --weight_decay       1e-2 \
        --warmup_ratio       0.05 \
        --max_grad_norm      1.0 \
        --num_workers        "${STAGE3_NUM_WORKERS}" \
        --gradient_accumulation_steps "${STAGE3_GRAD_ACCUM}" \
        --save_every_steps   "${STAGE3_SAVE_EVERY}" \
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
fi
_require_path "${STAGE3_DIR}/final/model.pt" "Stage-3 final checkpoint"

# =============================================================================
# Step 4 — Assemble final inference checkpoint
# =============================================================================
# Stage-3 only saves model.pt (understanding model, no unet/).
# sample_unipath.py requires BOTH model.pt AND unet/ in the same directory.
# This step merges Stage-3's understanding weights with Stage-2's UNet into a
# single directory so inference works with a single --checkpoint_dir flag.

echo ""
echo "[Step 4] Assembling inference checkpoint at ${INFERENCE_DIR} ..."
mkdir -p "${INFERENCE_DIR}"

# Stage-3 understanding model + config (takes priority over Stage-2)
cp "${STAGE3_DIR}/final/model.pt"          "${INFERENCE_DIR}/model.pt"
cp "${STAGE3_DIR}/final/model_config.json" "${INFERENCE_DIR}/model_config.json"

# Stage-2 UNet (only trained in Stage 2, not present in Stage 3 dir)
if [[ -d "${INFERENCE_DIR}/unet" ]]; then
    rm -rf "${INFERENCE_DIR}/unet"
fi
cp -r "${STAGE2_DIR}/final/unet" "${INFERENCE_DIR}/unet"

echo "[Step 4] Inference checkpoint ready: ${INFERENCE_DIR}"

echo ""
echo "============================================================"
echo "UniPath three-stage pipeline complete."
echo "Stage-1 final     : ${STAGE1_DIR}/final"
echo "Stage-2 final     : ${STAGE2_DIR}/final"
echo "Feedback JSON     : ${FEEDBACK_DIR}/augmented_train.json"
echo "Stage-3 final     : ${STAGE3_DIR}/final"
echo "Inference ready   : ${INFERENCE_DIR}"
echo ""
echo "To generate pathology images:"
echo "  python sample_unipath.py \\"
echo "    --checkpoint_dir ${INFERENCE_DIR} \\"
echo "    --caption        'adenocarcinoma with glandular structures' \\"
echo "    --category       'TCGA-COAD' \\"
echo "    --output_dir     ./samples"
echo "============================================================"
