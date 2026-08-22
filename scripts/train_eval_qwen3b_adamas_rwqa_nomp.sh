#!/usr/bin/env bash
# 111: 3B AdaMAS per senior command (no mixed_precision, no quantize_vit)
# then RealWorldQA full eval with 111 main.py
set -u
set +e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

# Senior used local dir; it is absent, so HF id + HF_HOME (same weights).
if [[ -d /root/autodl-tmp/Qwen2.5-VL-3B-Instruct ]]; then
  MODEL_PATH="${MODEL_PATH:-/root/autodl-tmp/Qwen2.5-VL-3B-Instruct}"
else
  MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-VL-3B-Instruct}"
fi
NET_NAME="$(basename "${MODEL_PATH}")"
OUTPUT_ROOT="${OUTPUT_ROOT:-./outputs_vl_adamas}"
CACHE_DIR="${CACHE_DIR:-./cache}"
NSAMPLES="${NSAMPLES:-128}"
EPOCHS="${EPOCHS:-2}"
GPU_ID="${GPU_ID:-0}"
DATASET_TYPE="${DATASET_TYPE:-text-vision}"
# Senior command did not set attn; 111 default is eager (3B is OK).
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-eager}"
OUTPUT_DIR_POSTFIX="${OUTPUT_DIR_POSTFIX:-adamas_nomp_3b}"
TASK=realworldqa
LIMIT_FULL="${LIMIT_FULL:-1.0}"
GEN_MAX_NEW_TOKENS="${GEN_MAX_NEW_TOKENS:-16}"
SKIP_TRAIN="${SKIP_TRAIN:-0}"

export inference_mode="${inference_mode:-split_scales}"
export API_TYPE="${API_TYPE:-dummy}"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export HF_HOME="${HF_HOME:-/root/autodl-tmp/hf_home}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${ROOT_DIR}/log/qwen25vl_3b/adamas_nomp"
mkdir -p "${CACHE_DIR}" "${OUTPUT_ROOT}" "${LOG_DIR}"
RUN_LOG="${LOG_DIR}/run_${STAMP}.log"
SUMMARY="${LOG_DIR}/summary_${STAMP}.txt"
exec > >(tee -a "${RUN_LOG}") 2>&1

echo "========================================="
echo "[111] 3B AdaMAS W4A8 (senior flags, no MP/ViT)  ${STAMP}"
echo "MODEL=${MODEL_PATH}"
echo "FLAGS: --let --loss_multi_modal_mae_alpha --auto_modal_weight --adaptive_modal_scale"
echo "OFF: mixed_precision quantize_vit"
echo "eval: ${TASK} full gen=${GEN_MAX_NEW_TOKENS} attn=${ATTN_IMPLEMENTATION}"
echo "========================================="

ACT="./act_scales/${NET_NAME}-${DATASET_TYPE}-${NSAMPLES}.pt"
[[ -f "${ACT}" ]] || { echo "[FATAL] missing ${ACT}"; exit 1; }

find_ckpt() {
  ls -dt "${OUTPUT_ROOT}/${NET_NAME}-${EPOCHS}epochs-w4a8-${OUTPUT_DIR_POSTFIX}-"*-"${inference_mode}"/mas_parameters.pth 2>/dev/null | head -1
}

if [[ "${SKIP_TRAIN}" == "1" ]]; then
  CKPT="$(find_ckpt || true)"
  [[ -f "${CKPT:-}" ]] || { echo "[FATAL] no ckpt"; exit 1; }
  echo "[SKIP TRAIN] ${CKPT}"
else
  python main.py \
    --model "${MODEL_PATH}" \
    --mode train \
    --epochs "${EPOCHS}" \
    --wbits 4 \
    --abits 8 \
    --let \
    --loss_multi_modal_mae_alpha \
    --auto_modal_weight \
    --adaptive_modal_scale \
    --dataset-type "${DATASET_TYPE}" \
    --nsamples "${NSAMPLES}" \
    --output_dir "${OUTPUT_ROOT}" \
    --output_dir_postfix "${OUTPUT_DIR_POSTFIX}" \
    --symmetric \
    --group_size 0 \
    --cache_dir "${CACHE_DIR}" \
    --attn_implementation "${ATTN_IMPLEMENTATION}"
  code=$?
  CKPT="$(find_ckpt || true)"
  [[ ${code} -eq 0 && -f "${CKPT:-}" ]] || { echo "[FATAL] train failed ckpt=${CKPT:-none}"; exit 1; }
  echo "[OK TRAIN] ${CKPT}"
fi

tmp="$(mktemp)"
python main.py \
  --model "${MODEL_PATH}" \
  --mode train \
  --epochs 0 \
  --wbits 4 \
  --abits 8 \
  --let \
  --loss_multi_modal_mae_alpha \
  --auto_modal_weight \
  --adaptive_modal_scale \
  --resume "${CKPT}" \
  --dataset-type "${DATASET_TYPE}" \
  --nsamples "${NSAMPLES}" \
  --output_dir "${OUTPUT_ROOT}" \
  --output_dir_postfix "${OUTPUT_DIR_POSTFIX}_rwqa_full_g${GEN_MAX_NEW_TOKENS}" \
  --symmetric \
  --group_size 0 \
  --cache_dir "${CACHE_DIR}" \
  --attn_implementation "${ATTN_IMPLEMENTATION}" \
  --tasks_multimodal "${TASK}" \
  --gen_max_new_tokens "${GEN_MAX_NEW_TOKENS}" \
  --limit_multimodal "${LIMIT_FULL}" 2>&1 | tee "${tmp}"
eval_code=${PIPESTATUS[0]}
score="$(grep -oE "exact_match,flexible-extract': [0-9.]+" "${tmp}" | tail -1 | awk '{print $2}')"
stderr="$(grep -oE "exact_match_stderr,flexible-extract': [0-9.]+" "${tmp}" | tail -1 | awk '{print $2}')"
out="$(grep -oE 'output_dir is: [^ ]+' "${tmp}" | tail -1 | sed 's/.*output_dir is: //;s#/mas_parameters.pth[[:space:]]*##')"
rm -f "${tmp}"

{
  echo "tree=111"
  echo "model=3B"
  echo "stamp=${STAMP}"
  echo "CKPT=${CKPT}"
  echo "SCORE=${score:-NA}"
  echo "STDERR=${stderr:-NA}"
  echo "OUT=${out:-NA}"
  echo "eval_exit=${eval_code}"
  echo "LOG=${RUN_LOG}"
  echo "method=AdaMAS nomp novit W4A8 (senior flags)"
} | tee "${SUMMARY}"
echo "SUMMARY=${SUMMARY}"
exit "${eval_code}"
