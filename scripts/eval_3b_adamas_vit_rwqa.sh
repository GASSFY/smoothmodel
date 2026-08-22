#!/usr/bin/env bash
# Evaluate AdaMAS+ViT Qwen2.5-VL-3B ckpt on RealWorldQA (this SmoothModal tree only).
#
# Ckpt train flags: W4A8 + let + loss_multi_modal_mae_alpha
#   + auto_modal_weight + adaptive_modal_scale + mixed_precision(6/4)
#   + quantize_vit (vit W8A8)
#
# Usage:
#   CKPT=/path/to/mas_parameters.pth bash scripts/eval_3b_adamas_vit_rwqa.sh
#
# Env overrides: LIMIT_MULTIMODAL, TASK, MODEL_PATH, CKPT, GPU_ID
#
# Writes:
#   - log/eval_3b_adamas_vit_rwqa/run_*.log
#   - eval_outputs_vl_adamas_vit/<run_dir>/answers_<task>.jsonl

set -u
set +e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SENIOR_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

CKPT="${CKPT:-${SENIOR_ROOT}/outputs_vl_adamas_vit/Qwen2.5-VL-3B-Instruct-2epochs-w4a8--0611-151245.282870-split_scales/mas_parameters.pth}"
GPU_ID="${GPU_ID:-0}"
LIMIT_MULTIMODAL="${LIMIT_MULTIMODAL:-20}"
NSAMPLES="${NSAMPLES:-128}"
DATASET_TYPE="${DATASET_TYPE:-text-vision}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-eager}"
TASK="${TASK:-realworldqa}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-VL-3B-Instruct}"

CODE_ROOT="${SENIOR_ROOT}"
OUTPUT_DIR="./eval_outputs_vl_adamas_vit"

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export HF_HOME="${HF_HOME:-/root/autodl-tmp/hf_home}"
export inference_mode="${inference_mode:-split_scales}"
export API_TYPE="${API_TYPE:-dummy}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${SENIOR_ROOT}/log/eval_3b_adamas_vit_rwqa"
mkdir -p "${LOG_DIR}"
RUN_LOG="${LOG_DIR}/run_111_${STAMP}.log"

if [[ ! -f "${CKPT}" ]]; then
  echo "[FATAL] ckpt missing: ${CKPT}"
  exit 1
fi

if [[ ! -f "${CODE_ROOT}/main.py" ]]; then
  echo "[FATAL] 111 main.py missing: ${CODE_ROOT}/main.py"
  exit 1
fi

cd "${CODE_ROOT}"

{
  echo "========================================="
  echo "Eval senior 3B AdaMAS+ViT on ${TASK}"
  echo "STAMP=${STAMP}"
  echo "CODE_ROOT=${CODE_ROOT}   # 111 main.py ONLY"
  echo "MAIN=${CODE_ROOT}/main.py"
  echo "MODEL_PATH=${MODEL_PATH}"
  echo "CKPT=${CKPT}"
  echo "LIMIT_MULTIMODAL=${LIMIT_MULTIMODAL}"
  echo "OUTPUT_DIR=${CODE_ROOT}/${OUTPUT_DIR#./}"
  echo "NOTE: does NOT use EfficientAI/masquant"
  echo "========================================="
} | tee "${RUN_LOG}"

CMD=(
  python main.py
  --model "${MODEL_PATH}"
  --mode train
  --epochs 0
  --wbits 4
  --abits 8
  --let
  --resume "${CKPT}"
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
  --output_dir "${OUTPUT_DIR}"
  --symmetric
  --group_size 0
  --cache_dir ./cache
  --attn_implementation "${ATTN_IMPLEMENTATION}"
  --tasks_multimodal "${TASK}"
  --limit_multimodal "${LIMIT_MULTIMODAL}"
)

printf '[CMD] '; printf '%q ' "${CMD[@]}"; echo
"${CMD[@]}" 2>&1 | tee -a "${RUN_LOG}"
code=${PIPESTATUS[0]}

echo "" | tee -a "${RUN_LOG}"
echo "==== Extracted ====" | tee -a "${RUN_LOG}"
grep -E "tasks_multimodal:|exact_match|Saved .* answers|Traceback|Error|quantize_vit enabled" "${RUN_LOG}" | tail -40 | tee -a "${RUN_LOG}"

# Point to the newest answers dump from this run tree
ANSWERS="$(ls -t ${OUTPUT_DIR}/*/answers_${TASK}.jsonl 2>/dev/null | head -1 || true)"
if [[ -n "${ANSWERS}" ]]; then
  echo "ANSWERS=${CODE_ROOT}/${ANSWERS#./}" | tee -a "${RUN_LOG}"
fi
echo "LOG=${RUN_LOG}" | tee -a "${RUN_LOG}"
exit "${code}"
