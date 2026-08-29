#!/usr/bin/env bash
# W4A16 AdaMAS(+MP6/4, no ViT) train + full RealWorldQA for Qwen2.5-VL-7B-Instruct.
# New algo = let + mae_alpha + auto_modal_weight + adaptive_modal_scale + mixed_precision(6/4); NO quantize_vit
# Uses sdpa attention (flash-attn has no sm120 wheel); quant layers always use SDPA anyway.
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
WBITS=4
ABITS=16
GPU_ID="${GPU_ID:-0}"
ATTN="${ATTN:-sdpa}"
GEN="${GEN:-16}"
LIMIT="${LIMIT:-1.0}"
TASK=realworldqa
DATASET_TYPE=text-vision
POSTFIX="${POSTFIX:-adamas_w4a16}"
SKIP_TRAIN="${SKIP_TRAIN:-0}"

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${ROOT_DIR}/log/qwen7b_w4a16_adamas_rwqa_${STAMP}"
mkdir -p "${LOG_DIR}" "${OUT_ROOT}" "${CACHE_DIR}" ./act_scales

export CUDA_VISIBLE_DEVICES="${GPU_ID}"

echo "ROOT=${ROOT_DIR} MODEL=${MODEL} WBITS=${WBITS} ABITS=${ABITS} EPOCHS=${EPOCHS} NSAMPLES=${NSAMPLES}" | tee "${LOG_DIR}/meta.txt"
echo "inference_mode=${inference_mode} attn=${ATTN} gen=${GEN} limit=${LIMIT} postfix=${POSTFIX}" | tee -a "${LOG_DIR}/meta.txt"
echo "NewAlgo = let + mae_alpha + auto_modal_weight + adaptive_modal_scale + MP6/4 ; NO quantize_vit" | tee -a "${LOG_DIR}/meta.txt"

# --- act_scales ---
ACT="./act_scales/${NET}-${DATASET_TYPE}-${NSAMPLES}.pt"
if [[ ! -f "${ACT}" ]]; then
  echo "[ACT] generating ${ACT}" | tee "${LOG_DIR}/act_scales.log"
  python generate_act_scale_shift.py \
    --model "${MODEL}" \
    --dataset-type "${DATASET_TYPE}" \
    --nsamples "${NSAMPLES}" 2>&1 | tee -a "${LOG_DIR}/act_scales.log"
  [[ -f "${ACT}" ]] || { echo "[FATAL] act_scales missing"; exit 1; }
fi
echo "[ACT] ${ACT}" | tee -a "${LOG_DIR}/meta.txt"

find_ckpt() {
  ls -dt "${OUT_ROOT}/${NET}-${EPOCHS}epochs-w${WBITS}a${ABITS}-${POSTFIX}-"*"-${inference_mode}/mas_parameters.pth" 2>/dev/null | head -1
}

# --- train ---
if [[ "${SKIP_TRAIN}" == "1" ]]; then
  CKPT="$(find_ckpt || true)"
  [[ -f "${CKPT:-}" ]] || { echo "[FATAL] no ckpt found"; exit 1; }
  echo "[SKIP TRAIN] ${CKPT}" | tee "${LOG_DIR}/train.log"
else
  echo "======== W4A16 AdaMAS TRAIN ========" | tee "${LOG_DIR}/train.log"
  python main.py \
    --model "${MODEL}" \
    --mode train \
    --epochs "${EPOCHS}" \
    --wbits "${WBITS}" \
    --abits "${ABITS}" \
    --let \
    --loss_multi_modal_mae_alpha \
    --auto_modal_weight \
    --adaptive_modal_scale \
    --mixed_precision \
    --mp_high_bits 6 \
    --mp_low_bits 4 \
    --dataset-type "${DATASET_TYPE}" \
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

# --- eval ---
echo "======== W4A16 AdaMAS EVAL (${TASK}, gen=${GEN}, limit=${LIMIT}) ========" | tee "${LOG_DIR}/eval.log"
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
  --dataset-type "${DATASET_TYPE}" \
  --nsamples "${NSAMPLES}" \
  --output_dir "${OUT_ROOT}" \
  --output_dir_postfix "${POSTFIX}_rwqa_g${GEN}_l${LIMIT}" \
  --symmetric \
  --group_size 0 \
  --cache_dir "${CACHE_DIR}" \
  --attn_implementation "${ATTN}" \
  --tasks_multimodal "${TASK}" \
  --gen_max_new_tokens "${GEN}" \
  --limit_multimodal "${LIMIT}" 2>&1 | tee -a "${LOG_DIR}/eval.log"
code=${PIPESTATUS[0]}
score="$(grep -oP "exact_match,flexible-extract': \K[0-9.]+" "${LOG_DIR}/eval.log" | tail -1)"
stderr_="$(grep -oP "exact_match_stderr,flexible-extract': \K[0-9.]+" "${LOG_DIR}/eval.log" | tail -1)"

{
  echo "STAMP=${STAMP}"
  echo "CKPT=${CKPT}"
  echo "SCORE=${score:-NA}"
  echo "STDERR=${stderr_:-NA}"
  echo "eval_exit=${code}"
  echo "LOG=${LOG_DIR}"
} | tee "${LOG_DIR}/summary.txt"
echo "SUMMARY=${LOG_DIR}/summary.txt"
exit "${code}"
