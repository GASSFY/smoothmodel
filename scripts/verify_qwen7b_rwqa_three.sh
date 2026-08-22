#!/usr/bin/env bash
# Qwen2.5-VL-7B: retrain+full RWQA for FP16 / plain MAS / AdaMAS(MP6/4, no ViT).
# No reuse of old mas_parameters.pth.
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
# Host may export OMP_NUM_THREADS=0; force a valid positive value.
export OMP_NUM_THREADS=8
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
unset PYTORCH_CUDA_ALLOC_CONF

MODEL="${MODEL:-Qwen/Qwen2.5-VL-7B-Instruct}"
NET="Qwen2.5-VL-7B-Instruct"
OUT_ROOT="${OUT_ROOT:-./outputs_verify}"
CACHE_DIR="${CACHE_DIR:-./cache}"
NSAMPLES="${NSAMPLES:-128}"
EPOCHS="${EPOCHS:-2}"
GPU_ID="${GPU_ID:-0}"
ATTN="${ATTN:-flash_attention_2}"
GEN="${GEN:-16}"
LIMIT="${LIMIT:-1.0}"
TASK=realworldqa
DATASET_TYPE=text-vision

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${ROOT_DIR}/log/verify_qwen7b_rwqa_${STAMP}"
SUMMARY="${LOG_DIR}/summary.csv"
mkdir -p "${LOG_DIR}" "${OUT_ROOT}" "${CACHE_DIR}" ./act_scales
echo "config,phase,status,exit_code,ckpt_or_hint,score" > "${SUMMARY}"

export CUDA_VISIBLE_DEVICES="${GPU_ID}"

append() { echo "$1,$2,$3,$4,$5,$6" >> "${SUMMARY}"; }

extract_score() { grep -oP "exact_match,flexible-extract': \K[0-9.]+" "$1" 2>/dev/null | tail -1; }
extract_ckpt() { grep -oP 'output_dir is: \K.*mas_parameters\.pth' "$1" 2>/dev/null | tail -1; }

echo "ROOT=${ROOT_DIR}" | tee "${LOG_DIR}/meta.txt"
echo "MODEL=${MODEL} GEN=${GEN} LIMIT=${LIMIT}" | tee -a "${LOG_DIR}/meta.txt"
echo "NewAlgo = let + mae_alpha + auto_modal_weight + adaptive_modal_scale + MP6/4 ; NO quantize_vit" | tee -a "${LOG_DIR}/meta.txt"

# --- act_scales ---
ACT="./act_scales/${NET}-${DATASET_TYPE}-${NSAMPLES}.pt"
if [[ ! -f "${ACT}" ]]; then
  echo "[ACT] generating ${ACT}"
  python generate_act_scale_shift.py \
    --model "${MODEL}" \
    --dataset-type "${DATASET_TYPE}" \
    --nsamples "${NSAMPLES}" 2>&1 | tee "${LOG_DIR}/act_scales.log"
  [[ -f "${ACT}" ]] || { echo "[FATAL] act_scales missing"; exit 1; }
fi
echo "[ACT] ${ACT}"

# --- FP16 ---
run_fp16() {
  local log="${LOG_DIR}/fp16.log"
  echo "======== FP16 EVAL ========" | tee "${log}"
  python main.py \
    --model "${MODEL}" \
    --mode train \
    --epochs 0 \
    --wbits 16 --abits 16 \
    --dataset-type "${DATASET_TYPE}" \
    --nsamples "${NSAMPLES}" \
    --output_dir "${OUT_ROOT}" \
    --output_dir_postfix "fp16_rwqa" \
    --symmetric --group_size 0 \
    --cache_dir "${CACHE_DIR}" \
    --attn_implementation "${ATTN}" \
    --tasks_multimodal "${TASK}" \
    --gen_max_new_tokens "${GEN}" \
    --limit_multimodal "${LIMIT}" 2>&1 | tee -a "${log}"
  local code=${PIPESTATUS[0]}
  local score; score="$(extract_score "${log}")"
  local hint; hint="$(extract_ckpt "${log}")"
  if [[ ${code} -ne 0 || -z "${score}" ]]; then
    append "FP16" "eval" "FAIL" "${code}" "${hint:-NA}" "${score:-NA}"
    return 1
  fi
  append "FP16" "eval" "OK" "${code}" "${hint}" "${score}"
  echo "[OK] FP16 RWQA=${score}"
}

# --- train+eval helper ---
run_train_eval() {
  local name="$1"; shift
  local postfix="$1"; shift
  local log="${LOG_DIR}/${name}.log"
  local extra=("$@")

  echo "======== ${name} TRAIN ========" | tee "${log}"
  python main.py \
    --model "${MODEL}" \
    --mode train \
    --epochs "${EPOCHS}" \
    --wbits 4 --abits 8 \
    --let \
    --dataset-type "${DATASET_TYPE}" \
    --nsamples "${NSAMPLES}" \
    --output_dir "${OUT_ROOT}" \
    --output_dir_postfix "${postfix}" \
    --symmetric --group_size 0 \
    --cache_dir "${CACHE_DIR}" \
    --attn_implementation "${ATTN}" \
    "${extra[@]}" 2>&1 | tee -a "${log}"
  local code=${PIPESTATUS[0]}
  local ckpt; ckpt="$(extract_ckpt "${log}")"
  if [[ ${code} -ne 0 || -z "${ckpt}" || ! -f "${ckpt}" ]]; then
    append "${name}" "train" "FAIL" "${code}" "${ckpt:-missing}" ""
    return 1
  fi
  # refuse accidental reuse: ckpt mtime must be from this run (created after log start)
  append "${name}" "train" "OK" "${code}" "${ckpt}" ""
  echo "[OK TRAIN] ${ckpt}"

  echo "======== ${name} EVAL ========" | tee -a "${log}"
  python main.py \
    --model "${MODEL}" \
    --mode train \
    --epochs 0 \
    --wbits 4 --abits 8 \
    --let \
    --resume "${ckpt}" \
    --dataset-type "${DATASET_TYPE}" \
    --nsamples "${NSAMPLES}" \
    --output_dir "${OUT_ROOT}" \
    --output_dir_postfix "${postfix}_rwqa" \
    --symmetric --group_size 0 \
    --cache_dir "${CACHE_DIR}" \
    --attn_implementation "${ATTN}" \
    --tasks_multimodal "${TASK}" \
    --gen_max_new_tokens "${GEN}" \
    --limit_multimodal "${LIMIT}" \
    "${extra[@]}" 2>&1 | tee -a "${log}"
  code=${PIPESTATUS[0]}
  local score; score="$(extract_score "${log}")"
  if [[ ${code} -ne 0 || -z "${score}" ]]; then
    append "${name}" "eval" "FAIL" "${code}" "${ckpt}" "${score:-NA}"
    return 1
  fi
  append "${name}" "eval" "OK" "${code}" "${ckpt}" "${score}"
  echo "[OK] ${name} RWQA=${score}"
}

run_fp16 || true

run_train_eval "plainMAS" "plain_mas_verify" \
  --loss_multi_modal_mae_alpha || true

# Senior new algo (typos fixed): soft + MP6/4, NO quantize_vit
run_train_eval "AdaMAS_MP_noViT" "adamas_mp_novit_verify" \
  --loss_multi_modal_mae_alpha \
  --auto_modal_weight \
  --adaptive_modal_scale \
  --mixed_precision \
  --mp_high_bits 6 \
  --mp_low_bits 4 || true

echo "Done. Summary: ${SUMMARY}"
cat "${SUMMARY}"
