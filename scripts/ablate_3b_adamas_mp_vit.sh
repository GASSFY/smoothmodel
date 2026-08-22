#!/usr/bin/env bash
# 111 Qwen2.5-VL-3B AdaMAS ablations on RealWorldQA (full, gen=16).
#
# A: no MP, no ViT  — reuse today's ckpt (0.3007) unless RUN_A=1
# B: no MP, ViT W8A8
# C: MP 6/4 + ViT W8A8  (0611 recipe)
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
CACHE_DIR="${CACHE_DIR:-./cache}"
NSAMPLES="${NSAMPLES:-128}"
EPOCHS="${EPOCHS:-2}"
GPU_ID="${GPU_ID:-0}"
DATASET_TYPE="${DATASET_TYPE:-text-vision}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-eager}"
TASK=realworldqa
LIMIT_FULL="${LIMIT_FULL:-1.0}"
GEN_MAX_NEW_TOKENS="${GEN_MAX_NEW_TOKENS:-16}"
RUN_A="${RUN_A:-0}"

export inference_mode="${inference_mode:-split_scales}"
export API_TYPE="${API_TYPE:-dummy}"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export HF_HOME="${HF_HOME:-/root/autodl-tmp/hf_home}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${ROOT_DIR}/log/qwen25vl_3b/ablate_mp_vit"
mkdir -p "${CACHE_DIR}" "${LOG_DIR}"
RUN_LOG="${LOG_DIR}/run_${STAMP}.log"
COMPARE="${LOG_DIR}/compare_${STAMP}.txt"
exec > >(tee -a "${RUN_LOG}") 2>&1

echo "========================================="
echo "[111] 3B AdaMAS MP/ViT ablations  ${STAMP}"
echo "MODEL=${MODEL_PATH}"
echo "CORE: --let --loss_multi_modal_mae_alpha --auto_modal_weight --adaptive_modal_scale"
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
  --dataset-type "${DATASET_TYPE}"
  --nsamples "${NSAMPLES}"
  --symmetric
  --group_size 0
  --cache_dir "${CACHE_DIR}"
  --attn_implementation "${ATTN_IMPLEMENTATION}"
)

find_ckpt() {
  local root="$1" postfix="$2"
  ls -dt "${root}/${NET_NAME}-${EPOCHS}epochs-w4a8-${postfix}-"*-"${inference_mode}"/mas_parameters.pth 2>/dev/null | head -1
}

run_one() {
  local id="$1" out_root="$2" postfix="$3"
  shift 3
  local extra=("$@")
  mkdir -p "${out_root}"
  echo ""
  echo "========== ${id} TRAIN extra=${extra[*]:-none} =========="
  python main.py \
    "${COMMON[@]}" \
    --mode train \
    --epochs "${EPOCHS}" \
    --output_dir "${out_root}" \
    --output_dir_postfix "${postfix}" \
    "${extra[@]}"
  local code=$?
  local ckpt
  ckpt="$(find_ckpt "${out_root}" "${postfix}" || true)"
  if [[ ${code} -ne 0 || ! -f "${ckpt:-}" ]]; then
    echo "[FATAL] ${id} train failed ckpt=${ckpt:-none} exit=${code}"
    echo "${id}_SCORE=NA" >> "${COMPARE}.partial"
    echo "${id}_CKPT=NA" >> "${COMPARE}.partial"
    echo "${id}_EXIT=${code}" >> "${COMPARE}.partial"
    return 1
  fi
  echo "[OK TRAIN] ${id} ${ckpt}"

  echo "========== ${id} EVAL =========="
  local tmp
  tmp="$(mktemp)"
  python main.py \
    "${COMMON[@]}" \
    --mode train \
    --epochs 0 \
    --resume "${ckpt}" \
    --output_dir "${out_root}" \
    --output_dir_postfix "${postfix}_rwqa_full_g${GEN_MAX_NEW_TOKENS}" \
    --tasks_multimodal "${TASK}" \
    --gen_max_new_tokens "${GEN_MAX_NEW_TOKENS}" \
    --limit_multimodal "${LIMIT_FULL}" \
    "${extra[@]}" 2>&1 | tee "${tmp}"
  local eval_code=${PIPESTATUS[0]}
  local score stderr out l0 lastl
  score="$(grep -oE "exact_match,flexible-extract': [0-9.]+" "${tmp}" | tail -1 | awk '{print $2}')"
  stderr="$(grep -oE "exact_match_stderr,flexible-extract': [0-9.]+" "${tmp}" | tail -1 | awk '{print $2}')"
  out="$(grep -oE 'output_dir is: [^ ]+' "${tmp}" | tail -1 | sed 's/.*output_dir is: //;s#/mas_parameters.pth[[:space:]]*##')"
  rm -f "${tmp}"
  # layer losses from the train log already teed into RUN_LOG; grep latest block later
  {
    echo "${id}_CKPT=${ckpt}"
    echo "${id}_SCORE=${score:-NA}"
    echo "${id}_STDERR=${stderr:-NA}"
    echo "${id}_OUT=${out:-NA}"
    echo "${id}_EVAL_EXIT=${eval_code}"
  } | tee -a "${COMPARE}.partial"
  echo "[OK EVAL] ${id} SCORE=${score:-NA}"
  return "${eval_code}"
}

: > "${COMPARE}.partial"

# --- A: reuse today's no-MP no-ViT run ---
A_CKPT="${A_CKPT:-./outputs_vl_adamas/Qwen2.5-VL-3B-Instruct-2epochs-w4a8-adamas_nomp_3b-0818-162259.645394-split_scales/mas_parameters.pth}"
A_SCORE_KNOWN="${A_SCORE_KNOWN:-0.3006535947712418}"
if [[ "${RUN_A}" == "1" ]]; then
  run_one A ./outputs_vl_adamas adamas_A_nomp_novit
else
  echo "========== A REUSE (no MP, no ViT) =========="
  echo "CKPT=${A_CKPT}"
  echo "SCORE=${A_SCORE_KNOWN}  (today full RWQA gen=16; set RUN_A=1 to retrain)"
  {
    echo "A_CKPT=${A_CKPT}"
    echo "A_SCORE=${A_SCORE_KNOWN}"
    echo "A_STDERR=0.016589476996542417"
    echo "A_OUT=reused"
    echo "A_EVAL_EXIT=0"
  } | tee -a "${COMPARE}.partial"
fi

# --- B: no MP, with ViT ---
run_one B ./outputs_vl_adamas adamas_B_vit_nomp \
  --quantize_vit --vit_wbits 8 --vit_abits 8

# --- C: MP 6/4 + ViT (0611) ---
run_one C ./outputs_vl_adamas_vit adamas_C_mp_vit \
  --mixed_precision --mp_high_bits 6 --mp_low_bits 4 \
  --quantize_vit --vit_wbits 8 --vit_abits 8

{
  echo "tree=111 model=3B task=RealWorldQA full gen=16"
  echo "stamp=${STAMP}"
  echo "core=let + mae_alpha + auto_modal_weight + adaptive_modal_scale"
  echo "A = no MP, no ViT"
  echo "B = no MP, ViT W8A8"
  echo "C = MP 6/4 + ViT W8A8 (0611 recipe, current 111 code)"
  echo "old0611 = 0.6092 (same C flags, June ckpt)"
  echo "LOG=${RUN_LOG}"
  echo "-----"
  cat "${COMPARE}.partial"
} | tee "${COMPARE}"

echo "COMPARE=${COMPARE}"
echo "ABLATION_DONE"
