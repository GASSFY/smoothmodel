#!/usr/bin/env bash
# 111: AdaMAS W4A8 (soft routing + modal loss weight; NO MP / NO quantize_vit)
# Train then RealWorldQA full with 111 main.py
set -u
set +e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-VL-7B-Instruct}"
NET_NAME="$(basename "${MODEL_PATH}")"
OUTPUT_ROOT="${OUTPUT_ROOT:-./outputs_vl_adamas}"
CACHE_DIR="${CACHE_DIR:-./cache}"
NSAMPLES="${NSAMPLES:-128}"
EPOCHS="${EPOCHS:-2}"
WBITS=4
ABITS=8
GPU_ID="${GPU_ID:-0}"
DATASET_TYPE="${DATASET_TYPE:-text-vision}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-flash_attention_2}"
OUTPUT_DIR_POSTFIX="${OUTPUT_DIR_POSTFIX:-adamas_nomp_cmp}"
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
LOG_DIR="${ROOT_DIR}/log/qwen25vl_7b/adamas_nomp_cmp"
mkdir -p "${CACHE_DIR}" "${OUTPUT_ROOT}" "${LOG_DIR}"
RUN_LOG="${LOG_DIR}/run_${STAMP}.log"
SUMMARY="${LOG_DIR}/summary_${STAMP}.txt"
exec > >(tee -a "${RUN_LOG}") 2>&1

echo "========================================="
echo "[111] AdaMAS W4A8 train+RWQA full  ${STAMP}"
echo "ROOT=${ROOT_DIR}"
echo "FLAGS: let + loss_multi_modal_mae_alpha + auto_modal_weight + adaptive_modal_scale"
echo "OFF: mixed_precision quantize_vit"
echo "gen=${GEN_MAX_NEW_TOKENS} limit=${LIMIT_FULL} attn=${ATTN_IMPLEMENTATION}"
echo "========================================="

ACT="./act_scales/${NET_NAME}-${DATASET_TYPE}-${NSAMPLES}.pt"
[[ -f "${ACT}" ]] || { echo "[FATAL] missing ${ACT}"; exit 1; }

find_ckpt() {
  ls -dt "${OUTPUT_ROOT}/${NET_NAME}-${EPOCHS}epochs-w${WBITS}a${ABITS}-${OUTPUT_DIR_POSTFIX}-"*-"${inference_mode}"/mas_parameters.pth 2>/dev/null | head -1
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
    --wbits "${WBITS}" \
    --abits "${ABITS}" \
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
  python - <<PY
import torch,sys
p="${CKPT}"
d=torch.load(p,map_location="cpu") if p else {}
n=len(d) if isinstance(d,dict) else -1
print(f"[CKPT CHECK] layers={n} path={p}")
sys.exit(0 if n==28 else 2)
PY
  [[ $? -eq 0 && ${code} -eq 0 ]] || { echo "[FATAL] train/ckpt"; exit 1; }
  echo "[OK TRAIN] ${CKPT}"
fi

tmp="$(mktemp)"
python main.py \
  --model "${MODEL_PATH}" \
  --mode train \
  --epochs 0 \
  --wbits "${WBITS}" \
  --abits "${ABITS}" \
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
  echo "stamp=${STAMP}"
  echo "CKPT=${CKPT}"
  echo "SCORE=${score:-NA}"
  echo "STDERR=${stderr:-NA}"
  echo "OUT=${out:-NA}"
  echo "eval_exit=${eval_code}"
  echo "LOG=${RUN_LOG}"
} | tee "${SUMMARY}"
echo "SUMMARY=${SUMMARY}"
exit "${eval_code}"
