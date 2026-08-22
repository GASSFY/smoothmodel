#!/usr/bin/env bash
# 111: 7B AdaMAS + MP6/4 + ViT W8A8 (same as 3B config C), then RWQA full gen=16
set -u
set +e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-VL-7B-Instruct}"
NET_NAME="$(basename "${MODEL_PATH}")"
OUTPUT_ROOT="${OUTPUT_ROOT:-./outputs_vl_adamas_vit}"
CACHE_DIR="${CACHE_DIR:-./cache}"
NSAMPLES="${NSAMPLES:-128}"
EPOCHS="${EPOCHS:-2}"
WBITS=4
ABITS=8
GPU_ID="${GPU_ID:-0}"
DATASET_TYPE="${DATASET_TYPE:-text-vision}"
# 7B previously used flash_attention_2 on 111
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-flash_attention_2}"
OUTPUT_DIR_POSTFIX="${OUTPUT_DIR_POSTFIX:-adamas_C_mp_vit_7b}"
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
LOG_DIR="${ROOT_DIR}/log/qwen25vl_7b/adamas_C_mp_vit"
mkdir -p "${CACHE_DIR}" "${OUTPUT_ROOT}" "${LOG_DIR}"
RUN_LOG="${LOG_DIR}/run_${STAMP}.log"
SUMMARY="${LOG_DIR}/summary_${STAMP}.txt"
exec > >(tee -a "${RUN_LOG}") 2>&1

echo "========================================="
echo "[111] 7B AdaMAS C: MP6/4 + ViT W8A8  ${STAMP}"
echo "MODEL=${MODEL_PATH}"
echo "ON: let mae_alpha auto_modal_weight adaptive_modal_scale mixed_precision 6/4 quantize_vit 8/8"
echo "eval: ${TASK} full gen=${GEN_MAX_NEW_TOKENS} attn=${ATTN_IMPLEMENTATION}"
echo "========================================="

ACT="./act_scales/${NET_NAME}-${DATASET_TYPE}-${NSAMPLES}.pt"
[[ -f "${ACT}" ]] || { echo "[FATAL] missing ${ACT}"; exit 1; }

COMMON=(
  --model "${MODEL_PATH}"
  --wbits "${WBITS}"
  --abits "${ABITS}"
  --let
  --loss_multi_modal_mae_alpha
  --auto_modal_weight
  --adaptive_modal_scale
  --mixed_precision
  --mp_high_bits 6
  --mp_low_bits 4
  --quantize_vit
  --vit_wbits 8
  --vit_abits 8
  --dataset-type "${DATASET_TYPE}"
  --nsamples "${NSAMPLES}"
  --symmetric
  --group_size 0
  --cache_dir "${CACHE_DIR}"
  --attn_implementation "${ATTN_IMPLEMENTATION}"
)

find_ckpt() {
  ls -dt "${OUTPUT_ROOT}/${NET_NAME}-${EPOCHS}epochs-w${WBITS}a${ABITS}-${OUTPUT_DIR_POSTFIX}-"*-"${inference_mode}"/mas_parameters.pth 2>/dev/null | head -1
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
  echo "[OK TRAIN] 7B-C ${CKPT}"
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
# sample a few answers if present in log
rm -f "${tmp}"

{
  echo "tree=111 model=7B"
  echo "stamp=${STAMP}"
  echo "method=AdaMAS + MP6/4 + ViT W8A8 (3B config C)"
  echo "CKPT=${CKPT}"
  echo "SCORE=${score:-NA}"
  echo "STDERR=${stderr:-NA}"
  echo "OUT=${out:-NA}"
  echo "eval_exit=${eval_code}"
  echo "LOG=${RUN_LOG}"
  echo "----- reference -----"
  echo "3B C (same flags): 0.5974"
  echo "7B AdaMAS noMP noViT on 111 (earlier): ~0.0065"
  echo "7B AdaMAS noMP noViT on masquant: 0.5542"
  echo "7B plain MAS W4A8 masquant: 0.6314"
  echo "7B FP16 RWQA full: 0.6876"
} | tee "${SUMMARY}"

echo "SUMMARY=${SUMMARY}"
echo "7B_C_DONE"
exit "${eval_code}"
