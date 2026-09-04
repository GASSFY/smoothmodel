#!/usr/bin/env bash
# Re-run PLAIN masquant (no AdaMAS extras) train + 4-benchmark eval for Qwen2.5-VL-7B.
# Env overrides: WBITS ABITS POSTFIX TASKS SKIP_TRAIN (defaults = W4A16, preserving
# the previously recorded masquant W4A16 baselines
#   MMMU 0.4433 / RWQA 0.6431 / OCRBench 0.714 / AI2D 0.7934).
# plain masquant flags = --let --loss_multi_modal_mae_alpha  (AdaMAS extras removed)
# Same eval settings as AdaMAS run (per-task gen + 1MP cap for MMMU/AI2D, sdpa, split_scales).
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
NSAMPLES="${NSAMPLES:-128}"
EPOCHS="${EPOCHS:-2}"
WBITS="${WBITS:-4}"
ABITS="${ABITS:-16}"
GPU_ID="${GPU_ID:-0}"
ATTN="${ATTN:-sdpa}"
LIMIT="${LIMIT:-1.0}"
POSTFIX="${POSTFIX:-masquant_w${WBITS}a${ABITS}}"
SKIP_TRAIN="${SKIP_TRAIN:-0}"

# Per-task max_new_tokens; MMMU/AI2D get the 1MP cap (same as AdaMAS run), OCRBench keeps full res.
declare -A GENMAP=( [mmmu_val]=16 [realworldqa]=16 [ocrbench]=128 [ai2d]=16 )
TASKS="${TASKS:-mmmu_val,realworldqa,ocrbench,ai2d}"

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${ROOT_DIR}/log/qwen7b_w${WBITS}a${ABITS}_masquant_eval_${STAMP}"
mkdir -p "${LOG_DIR}" "${OUT_ROOT}" "${CACHE_DIR}" ./act_scales

export CUDA_VISIBLE_DEVICES="${GPU_ID}"

echo "ROOT=${ROOT_DIR} MODEL=${MODEL} WBITS=${WBITS} ABITS=${ABITS} EPOCHS=${EPOCHS} NSAMPLES=${NSAMPLES}" | tee "${LOG_DIR}/meta.txt"
echo "inference_mode=${inference_mode} attn=${ATTN} limit=${LIMIT} postfix=${POSTFIX} tasks=${TASKS}" | tee -a "${LOG_DIR}/meta.txt"
echo "plain masquant = --let --loss_multi_modal_mae_alpha (no auto_modal_weight/adaptive_modal_scale/mixed_precision)" | tee -a "${LOG_DIR}/meta.txt"

# --- act_scales ---
ACT="./act_scales/${NET}-${DATASET_TYPE:-text-vision}-${NSAMPLES}.pt"
if [[ ! -f "${ACT}" ]]; then
  echo "[ACT] generating ${ACT}" | tee "${LOG_DIR}/act_scales.log"
  python generate_act_scale_shift.py \
    --model "${MODEL}" \
    --dataset-type "${DATASET_TYPE:-text-vision}" \
    --nsamples "${NSAMPLES}" 2>&1 | tee -a "${LOG_DIR}/act_scales.log"
  [[ -f "${ACT}" ]] || { echo "[FATAL] act_scales missing"; exit 1; }
fi
echo "[ACT] ${ACT}" | tee -a "${LOG_DIR}/meta.txt"

find_ckpt() {
  ls -dt "${OUT_ROOT}/${NET}-${EPOCHS}epochs-w${WBITS}a${ABITS}-${POSTFIX}-"*"-${inference_mode}/mas_parameters.pth" 2>/dev/null | head -1
}

# --- train (plain masquant) ---
if [[ "${SKIP_TRAIN}" == "1" ]]; then
  CKPT="$(find_ckpt || true)"
  [[ -f "${CKPT:-}" ]] || { echo "[FATAL] no ckpt found"; exit 1; }
  echo "[SKIP TRAIN] ${CKPT}" | tee "${LOG_DIR}/train.log"
else
  echo "======== W${WBITS}A${ABITS} plain masquant TRAIN ========" | tee "${LOG_DIR}/train.log"
  python main.py \
    --model "${MODEL}" \
    --mode train \
    --epochs "${EPOCHS}" \
    --wbits "${WBITS}" \
    --abits "${ABITS}" \
    --let \
    --loss_multi_modal_mae_alpha \
    --dataset-type "${DATASET_TYPE:-text-vision}" \
    --nsamples "${NSAMPLES}" \
    --output_dir "${OUT_ROOT}" \
    --output_dir_postfix "${POSTFIX}" \
    --symmetric \
    --group_size 0 \
    --cache_dir "${CACHE_DIR}" \
    --attn_implementation "${ATTN}" 2>&1 | tee -a "${LOG_DIR}/train.log"
  code=${PIPESTATUS[0]}
  CKPT="$(find_ckpt || true)"
  if [[ ${code} -ne 0 || -z "${CKPT}" || ! -f "${CKPT}" ]]; then
    echo "[FATAL] train failed code=${code} ckpt=${CKPT:-missing}" | tee -a "${LOG_DIR}/train.log"
    exit 1
  fi
  echo "[OK TRAIN] ${CKPT}" | tee -a "${LOG_DIR}/train.log"
fi

echo "CKPT=${CKPT}" | tee -a "${LOG_DIR}/meta.txt"

SCORE_FILE="${LOG_DIR}/scores.txt"
: > "${SCORE_FILE}"

# --- eval each task ---
for TASK in ${TASKS//,/ }; do
  GEN="${GENMAP[$TASK]:-16}"
  if [[ "${TASK}" == "mmmu_val" || "${TASK}" == "ai2d" ]]; then
    export VLM_MAX_PIXELS=1048576
  else
    unset VLM_MAX_PIXELS
  fi
  echo "======== EVAL ${TASK} gen=${GEN} (cap=${VLM_MAX_PIXELS:-none}) ========" | tee "${LOG_DIR}/${TASK}.log"
  python main.py \
    --model "${MODEL}" \
    --mode train \
    --epochs 0 \
    --wbits "${WBITS}" \
    --abits "${ABITS}" \
    --let \
    --loss_multi_modal_mae_alpha \
    --resume "${CKPT}" \
    --dataset-type "${DATASET_TYPE:-text-vision}" \
    --nsamples "${NSAMPLES}" \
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

unset VLM_MAX_PIXELS

echo "ALL DONE -> ${SCORE_FILE}"
cat "${SCORE_FILE}"
echo "SUMMARY_DIR=${LOG_DIR}"
