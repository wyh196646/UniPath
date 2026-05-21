#!/usr/bin/env bash
# =============================================================================
# UniPath evaluation pipeline
# =============================================================================
# Evaluates both sides of the unified model:
#   1) Understanding: PathGen-CLIP zero-shot classification/retrieval and
#      UniPath adapter image-text alignment.
#   2) Generation: Sem-C-style CLIP alignment, neutral legacy condition score,
#      diversity, feature-space distance to real data, and nearest-neighbor
#      memorization proxy.
#
# Typical usage after training:
#   cd finetune
#   OUTPUT_ROOT=/data/yuhaowang/UniPath NGPU=1 bash scripts/run_unipath_eval.sh
# =============================================================================

set -euo pipefail

DATA_ROOT="${DATA_ROOT:-/data/yuhaowang}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/data/yuhaowang/UniPath}"
BASE_MODEL="${BASE_MODEL:-runwayml/stable-diffusion-v1-5}"
CLIP_MODEL="${CLIP_MODEL:-jamessyx/pathgenclip-vit-large-patch14-hf}"

JSON_PATH="${JSON_PATH:-${DATA_ROOT}/PathGen-1.6M_with_category.json}"
IMAGE_DIR="${IMAGE_DIR:-${DATA_ROOT}/PathGen}"
CORR_DIR="${CORR_DIR:-${OUTPUT_ROOT}/correlation}"
STAGE2_DIR="${STAGE2_DIR:-${OUTPUT_ROOT}/stage2}"
STAGE3_DIR="${STAGE3_DIR:-${OUTPUT_ROOT}/stage3}"
FEEDBACK_DIR="${FEEDBACK_DIR:-${OUTPUT_ROOT}/feedback_stage3}"
EVAL_DIR="${EVAL_DIR:-${OUTPUT_ROOT}/eval}"

UNDERSTANDING_CHECKPOINT_DIR="${UNDERSTANDING_CHECKPOINT_DIR:-}"
GENERATION_CHECKPOINT_DIR="${GENERATION_CHECKPOINT_DIR:-${STAGE2_DIR}/final}"
GENERATED_JSON="${GENERATED_JSON:-}"

MIXED_PRECISION="${MIXED_PRECISION:-bf16}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-64}"
EVAL_MAX_SAMPLES="${EVAL_MAX_SAMPLES:-5000}"
EVAL_MAX_RETRIEVAL_SAMPLES="${EVAL_MAX_RETRIEVAL_SAMPLES:-2048}"
EVAL_MAX_REAL_SAMPLES="${EVAL_MAX_REAL_SAMPLES:-4096}"
EVAL_MAX_GENERATED_SAMPLES="${EVAL_MAX_GENERATED_SAMPLES:-0}"

RUN_UNDERSTANDING_EVAL="${RUN_UNDERSTANDING_EVAL:-1}"
RUN_GENERATION_EVAL="${RUN_GENERATION_EVAL:-1}"
GENERATE_EVAL_SAMPLES="${GENERATE_EVAL_SAMPLES:-1}"
EVAL_GENERATION_MAX_PROMPTS="${EVAL_GENERATION_MAX_PROMPTS:-128}"
EVAL_GENERATION_PROMPTS_PER_CATEGORY="${EVAL_GENERATION_PROMPTS_PER_CATEGORY:-0}"
EVAL_GENERATION_IMAGES_PER_PROMPT="${EVAL_GENERATION_IMAGES_PER_PROMPT:-1}"
EVAL_GENERATION_NUM_STEPS="${EVAL_GENERATION_NUM_STEPS:-30}"
EVAL_GENERATION_GUIDANCE_SCALE="${EVAL_GENERATION_GUIDANCE_SCALE:-7.0}"

WRITE_PER_SAMPLE="${WRITE_PER_SAMPLE:-0}"
WRITE_PER_SAMPLE_FLAG=()
if [[ "${WRITE_PER_SAMPLE}" == "1" ]]; then
    WRITE_PER_SAMPLE_FLAG=(--write_per_sample)
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FINETUNE_DIR="$(dirname "${SCRIPT_DIR}")"
cd "${FINETUNE_DIR}"

_require_path() {
    local path="$1"
    local label="$2"
    if [[ ! -e "${path}" ]]; then
        echo "ERROR: ${label} not found: ${path}" >&2
        exit 1
    fi
}

if [[ -z "${UNDERSTANDING_CHECKPOINT_DIR}" ]]; then
    if [[ -f "${STAGE3_DIR}/final/model.pt" ]]; then
        UNDERSTANDING_CHECKPOINT_DIR="${STAGE3_DIR}/final"
    else
        UNDERSTANDING_CHECKPOINT_DIR="${STAGE2_DIR}/final"
    fi
fi

echo "============================================================"
echo "  UniPath Evaluation"
echo "  JSON              : ${JSON_PATH}"
echo "  Images            : ${IMAGE_DIR}"
echo "  Corr              : ${CORR_DIR}"
echo "  Understanding ckpt: ${UNDERSTANDING_CHECKPOINT_DIR}"
echo "  Generation ckpt   : ${GENERATION_CHECKPOINT_DIR}"
echo "  Eval output       : ${EVAL_DIR}"
echo "============================================================"

_require_path "${JSON_PATH}" "JSON_PATH"
_require_path "${IMAGE_DIR}" "IMAGE_DIR"
_require_path "${CORR_DIR}/category_map.json" "category_map.json"

mkdir -p "${EVAL_DIR}"

if [[ "${RUN_UNDERSTANDING_EVAL}" == "1" ]]; then
    _require_path "${UNDERSTANDING_CHECKPOINT_DIR}/model.pt" "understanding checkpoint"
    echo ""
    echo "[Eval 1] Understanding and CLIP zero-shot evaluation..."
    python evaluate_understanding.py \
        --json_path "${JSON_PATH}" \
        --image_dir "${IMAGE_DIR}" \
        --corr_dir "${CORR_DIR}" \
        --checkpoint_dir "${UNDERSTANDING_CHECKPOINT_DIR}" \
        --clip_model "${CLIP_MODEL}" \
        --output_dir "${EVAL_DIR}/understanding" \
        --batch_size "${EVAL_BATCH_SIZE}" \
        --max_samples "${EVAL_MAX_SAMPLES}" \
        --max_retrieval_samples "${EVAL_MAX_RETRIEVAL_SAMPLES}" \
        --mixed_precision "${MIXED_PRECISION}" \
        "${WRITE_PER_SAMPLE_FLAG[@]}"
fi

if [[ "${RUN_GENERATION_EVAL}" == "1" ]]; then
    _require_path "${GENERATION_CHECKPOINT_DIR}/model.pt" "generation checkpoint model.pt"
    _require_path "${GENERATION_CHECKPOINT_DIR}/unet" "generation checkpoint UNet"

    if [[ -z "${GENERATED_JSON}" ]]; then
        if [[ -f "${FEEDBACK_DIR}/all_candidates.json" && "${GENERATE_EVAL_SAMPLES}" != "1" ]]; then
            GENERATED_JSON="${FEEDBACK_DIR}/all_candidates.json"
        else
            echo ""
            echo "[Eval 2a] Generating a held-out evaluation candidate set..."
            python generate_feedback_dataset.py \
                --json_path "${JSON_PATH}" \
                --image_dir "${IMAGE_DIR}" \
                --corr_dir "${CORR_DIR}" \
                --checkpoint_dir "${GENERATION_CHECKPOINT_DIR}" \
                --base_model "${BASE_MODEL}" \
                --clip_model "${CLIP_MODEL}" \
                --output_dir "${EVAL_DIR}/generated_candidates" \
                --max_prompts "${EVAL_GENERATION_MAX_PROMPTS}" \
                --prompts_per_category "${EVAL_GENERATION_PROMPTS_PER_CATEGORY}" \
                --num_images_per_prompt "${EVAL_GENERATION_IMAGES_PER_PROMPT}" \
                --num_steps "${EVAL_GENERATION_NUM_STEPS}" \
                --guidance_scale "${EVAL_GENERATION_GUIDANCE_SCALE}" \
                --keep_top_percent 100 \
                --min_classifier_score 0.0 \
                --min_semantic_score -1.0 \
                --mixed_precision "${MIXED_PRECISION}" \
                --seed 123
            GENERATED_JSON="${EVAL_DIR}/generated_candidates/all_candidates.json"
        fi
    fi

    _require_path "${GENERATED_JSON}" "generated JSON"
    echo ""
    echo "[Eval 2b] Generation quality evaluation..."
    python evaluate_generation.py \
        --generated_json "${GENERATED_JSON}" \
        --real_json "${JSON_PATH}" \
        --real_image_dir "${IMAGE_DIR}" \
        --corr_dir "${CORR_DIR}" \
        --checkpoint_dir "${GENERATION_CHECKPOINT_DIR}" \
        --clip_model "${CLIP_MODEL}" \
        --output_dir "${EVAL_DIR}/generation" \
        --batch_size "${EVAL_BATCH_SIZE}" \
        --max_generated_samples "${EVAL_MAX_GENERATED_SAMPLES}" \
        --max_real_samples "${EVAL_MAX_REAL_SAMPLES}" \
        --mixed_precision "${MIXED_PRECISION}" \
        "${WRITE_PER_SAMPLE_FLAG[@]}"
fi

echo ""
echo "============================================================"
echo "UniPath evaluation complete."
echo "Understanding summary: ${EVAL_DIR}/understanding/understanding_summary.json"
echo "Generation summary   : ${EVAL_DIR}/generation/generation_summary.json"
echo "============================================================"
