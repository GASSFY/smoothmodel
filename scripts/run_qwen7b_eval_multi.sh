#!/usr/bin/env bash
# Evaluate the trained W4A16 AdaMAS(+MP6/4) checkpoint on MMMU_val / OCRBench / AI2D (full test).
# Reuses latest matching CKPT; each task runs with its own max_new_tokens (CLI gen overrides yaml).
# Per-task score extraction: mmmu_val -> mmmu_acc, ocrbench -> ocrbench_accuracy, else exact_match,flexible-extract.
set -u
set +e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

source /root/miniconda3/etc/profile.d/conda.sh
conda activate masquant

export HF_HOME="${HF_HOME:-/root/autodl-tmp/hf_home}"
export inference_mode="${inference_mode:-split_scales}"
export API_TYPE="${API_TYPE:-dummy}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
unset PYTORCH_CUDA_ALLOC_CONF

MODEL="${MODEL:-Qwen/Qwen2.5-VL-7B-Instruct}"
NET="$(basename "${MODEL}")"
OUT_ROOT="${OUT_ROOT:-./outputs_w4a16}"
CACHE_DIR="${CACHE_DIR:-./cache}"
WBITS=4
ABITS=16
GPU_ID="${GPU_ID:-0}"
ATTN="${ATTN:-sdpa}"
LIMIT="${LIMIT:-1.0}"
TASKS="${TASKS:-mmmu_val,ocrbench,ai2d}"
POSTFIX="${POSTFIX:-adamas_w4a16}"
CKPT="${CKPT:-}"

if [[ -z "${CKPT}" ]]; then
  CKPT="$(ls -dt "${OUT_ROOT}"/${NET}-*epochs-w4a16-${POSTFIX}-*"-${inference_mode}/mas_parameters.pth" 2>/dev/null | head -1)"
fi
[[ -f "${CKPT:-}" ]] || { echo "[FATAL] ckpt not found"; exit 1; }

export CUDA_VISIBLE_DEVICES="${GPU_ID}"

declare -A GENMAP=( [mmmu_val]=16 [ocrbench]=128 [ai2d]=16 )

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${ROOT_DIR}/log/qwen7b_w4a16_adamas_eval_multi_${STAMP}"
mkdir -p "${LOG_DIR}"
echo "CKPT=${CKPT} TASKS=${TASKS} LIMIT=${LIMIT}" | tee "${LOG_DIR}/meta.txt"

SCORE_FILE="${LOG_DIR}/scores.txt"
: > "${SCORE_FILE}"

for TASK in ${TASKS//,/ }; do
  GEN="${GENMAP[$TASK]:-16}"
  echo "======== EVAL ${TASK} gen=${GEN} ========" | tee "${LOG_DIR}/${TASK}.log"
  python main.py \
    --model "${MODEL}" \
    --mode train \
    --epochs 0 \
    --wbits "${WBITS}" \
    --abits "${ABITS}" \
    --let \
    --loss_multi_modal_mae_alpha \
    --auto_modal_weight \
    --adaptive_modal_scale \
    --mixed_precision \
    --mp_high_bits 6 \
    --mp_low_bits 4 \
    --resume "${CKPT}" \
    --dataset-type "${DATASET_TYPE:-text-vision}" \
    --nsamples 128 \
    --output_dir "${OUT_ROOT}" \
    --output_dir_postfix "${POSTFIX}_${TASK}_g${GEN}_l${LIMIT}" \
    --symmetric \
    --group_size 0 \
    --cache_dir "${CACHE_DIR}" \
    --attn_implementation "${ATTN}" \
    --tasks_multimodal "${TASK}" \
    --gen_max_new_tokens "${GEN}" \
    --limit_multimodal "${LIMIT}" 2>&1 | tee -a "${LOG_DIR}/${TASK}.log"
  code=${PIPESTATUS[0]}

  case "${TASK}" in
    mmmu_val) SCORE="$(grep -oP "'mmmu_acc[^']*': \K[0-9.]+" "${LOG_DIR}/${TASK}.log" | tail -1)" ;;
    ocrbench) SCORE="$(grep -oP "'ocrbench_accuracy[^']*': \K[0-9.]+" "${LOG_DIR}/${TASK}.log" | tail -1)" ;;
    *)        SCORE="$(grep -oP "exact_match,flexible-extract': \K[0-9.]+" "${LOG_DIR}/${TASK}.log" | tail -1)" ;;
  esac
  echo "${TASK}: ${SCORE:-NA} (exit=${code})" | tee -a "${SCORE_FILE}"
done

echo "ALL DONE -> ${SCORE_FILE}"
cat "${SCORE_FILE}"
