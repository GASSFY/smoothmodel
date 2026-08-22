#!/usr/bin/env bash
# 111 3B AdaMAS D: MP 6/4 only, no quantize_vit — RealWorldQA full gen=16
set -u
set +e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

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
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-eager}"
OUTPUT_DIR_POSTFIX="${OUTPUT_DIR_POSTFIX:-adamas_D_mp_novit}"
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
LOG_DIR="${ROOT_DIR}/log/qwen25vl_3b/ablate_mp_vit"
mkdir -p "${CACHE_DIR}" "${OUTPUT_ROOT}" "${LOG_DIR}"
RUN_LOG="${LOG_DIR}/run_D_${STAMP}.log"
SUMMARY="${LOG_DIR}/summary_D_${STAMP}.txt"
exec > >(tee -a "${RUN_LOG}") 2>&1

echo "========================================="
echo "[111] 3B AdaMAS D: MP6/4, no ViT  ${STAMP}"
echo "MODEL=${MODEL_PATH}"
echo "ON: mixed_precision 6/4"
echo "OFF: quantize_vit"
echo "eval: ${TASK} full gen=${GEN_MAX_NEW_TOKENS}"
echo "========================================="

ACT="./act_scales/${NET_NAME}-${DATASET_TYPE}-${NSAMPLES}.pt"
[[ -f "${ACT}" ]] || { echo "[FATAL] missing ${ACT}"; exit 1; }

COMMON=(
  --model "${MODEL_PATH}"
  --wbits 4
  --abits 8
  --let
  --loss_multi_modal_mae_alpha
  --auto_modal_weight
  --adaptive_modal_scale
  --mixed_precision
  --mp_high_bits 6
  --mp_low_bits 4
  --dataset-type "${DATASET_TYPE}"
  --nsamples "${NSAMPLES}"
  --symmetric
  --group_size 0
  --cache_dir "${CACHE_DIR}"
  --attn_implementation "${ATTN_IMPLEMENTATION}"
)

find_ckpt() {
  ls -dt "${OUTPUT_ROOT}/${NET_NAME}-${EPOCHS}epochs-w4a8-${OUTPUT_DIR_POSTFIX}-"*-"${inference_mode}"/mas_parameters.pth 2>/dev/null | head -1
}

if [[ "${SKIP_TRAIN}" == "1" ]]; then
  CKPT="$(find_ckpt || true)"
  [[ -f "${CKPT:-}" ]] || { echo "[FATAL] no ckpt"; exit 1; }
  echo "[SKIP TRAIN] ${CKPT}"
else
  python main.py \
    "${COMMON[@]}" \
    --mode train \
    --epochs "${EPOCHS}" \
    --output_dir "${OUTPUT_ROOT}" \
    --output_dir_postfix "${OUTPUT_DIR_POSTFIX}"
  code=$?
  CKPT="$(find_ckpt || true)"
  [[ ${code} -eq 0 && -f "${CKPT:-}" ]] || { echo "[FATAL] train failed ckpt=${CKPT:-none}"; exit 1; }
  echo "[OK TRAIN] D ${CKPT}"
fi

tmp="$(mktemp)"
python main.py \
  "${COMMON[@]}" \
  --mode train \
  --epochs 0 \
  --resume "${CKPT}" \
  --output_dir "${OUTPUT_ROOT}" \
  --output_dir_postfix "${OUTPUT_DIR_POSTFIX}_rwqa_full_g${GEN_MAX_NEW_TOKENS}" \
  --tasks_multimodal "${TASK}" \
  --gen_max_new_tokens "${GEN_MAX_NEW_TOKENS}" \
  --limit_multimodal "${LIMIT_FULL}" 2>&1 | tee "${tmp}"
eval_code=${PIPESTATUS[0]}
score="$(grep -oE "exact_match,flexible-extract': [0-9.]+" "${tmp}" | tail -1 | awk '{print $2}')"
stderr="$(grep -oE "exact_match_stderr,flexible-extract': [0-9.]+" "${tmp}" | tail -1 | awk '{print $2}')"
out="$(grep -oE 'output_dir is: [^ ]+' "${tmp}" | tail -1 | sed 's/.*output_dir is: //;s#/mas_parameters.pth[[:space:]]*##')"
rm -f "${tmp}"

{
  echo "id=D"
  echo "tree=111 model=3B"
  echo "stamp=${STAMP}"
  echo "method=AdaMAS + MP6/4, no ViT"
  echo "CKPT=${CKPT}"
  echo "SCORE=${score:-NA}"
  echo "STDERR=${stderr:-NA}"
  echo "OUT=${out:-NA}"
  echo "eval_exit=${eval_code}"
  echo "LOG=${RUN_LOG}"
  echo "----- compare -----"
  echo "A noMP noViT : 0.3007"
  echo "B noMP +ViT  : 0.2144"
  echo "C MP6/4+ViT  : 0.5974"
  echo "D MP6/4 noViT: ${score:-NA}"
  echo "old0611      : 0.6092"
} | tee "${SUMMARY}"

# append to main compare file if present
CMP="${LOG_DIR}/compare_20260818_175834.txt"
if [[ -f "${CMP}" ]]; then
  {
    echo ""
    echo "D_CKPT=${CKPT}"
    echo "D_SCORE=${score:-NA}"
    echo "D_STDERR=${stderr:-NA}"
    echo "D_OUT=${out:-NA}"
    echo "D_EVAL_EXIT=${eval_code}"
    echo "D_note=MP6/4 only, no quantize_vit"
  } >> "${CMP}"
fi

echo "SUMMARY=${SUMMARY}"
echo "D_DONE"
exit "${eval_code}"
