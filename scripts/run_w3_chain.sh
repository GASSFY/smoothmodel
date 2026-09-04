#!/usr/bin/env bash
# W3 experiment chain (4 configs) -- SPLIT into resumable per-benchmark steps.
#
# Why split: full-test-set evals are slow (RWQA 765 items ~2.3h; MMMU 900 / OCRBench
# 1000 / AI2D 3088), so one config (train + 4 benchmarks) needs ~12-16h. A single
# 4h per-config timeout (old design) killed every config mid-eval. Here each step is
# time-bounded separately and results are durable, so a hang/crash costs at most ONE
# benchmark and the chain FAIL-continues to the next.
#
# Per config, steps:
#   1) realworldqa  : trains if no ckpt for this config, then evals RWQA (SKIP_TRAIN auto)
#   2) mmmu_val     : eval-only (reuses ckpt via SKIP_TRAIN=1)
#   3) ocrbench     : eval-only
#   4) ai2d         : eval-only
# Completion markers live in log/w3_done/<cfg>_<step>.ok (content = score). Existing
# marker => step skipped, so a killed chain resumes without redoing finished steps.
#
# Config order (baseline first, then our method, matching 实验数据.md table columns):
#   masquant_w3a16, masquant_w3a8, adamas_w3a16, adamas_w3a8  (MP 6/3 for adamas)
set -u
set +e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

STATUS="${ROOT_DIR}/log/w3_status.txt"
DONE_DIR="${ROOT_DIR}/log/w3_done"
mkdir -p "${DONE_DIR}"

echo "=== W3 chain (split/resumable) $(date) ===" | tee -a "${STATUS}"

# Per-step timeouts (s). Generous enough for a legit slow eval, short enough to
# fail-fast on a Pdb hang instead of stalling the whole chain.
declare -A TOUT=( [realworldqa]=14400 [mmmu_val]=21600 [ocrbench]=32400 [ai2d]=50400 )

# Newest training ckpt for (wbits,abits,postfix); empty if none.
ckpt_of() {  # $1=wbits $2=abits $3=postfix
  ls -dt "outputs_w4a16/Qwen2.5-VL-7B-Instruct-2epochs-w${1}a${2}-${3}-"*"-split_scales/mas_parameters.pth" 2>/dev/null | head -1
}

# run_step <cfg> <step> <cmd...>  -- time-limited, marker-guarded, logs to log/w3_<cfg>_<step>.log
run_step() {
  local cfg="$1"; shift
  local step="$1"; shift
  local marker="${DONE_DIR}/${cfg}_${step}.ok"
  local logf="${ROOT_DIR}/log/w3_${cfg}_${step}.log"
  if [[ -f "${marker}" ]]; then
    echo "[SKIP] ${cfg}/${step} already done: $(cat "${marker}")" | tee -a "${STATUS}"
    return 0
  fi
  echo "===== START ${cfg}/${step} $(date) =====" | tee -a "${STATUS}"
  timeout -k 60 "${TOUT[$step]:-21600}" "$@" > "${logf}" 2>&1
  local rc=$?
  if [[ ${rc} -eq 0 ]]; then
    local sc=""
    case "${step}" in
      mmmu_val)   sc="$(grep -oP "'mmmu_acc[^']*': \K[0-9.]+" "${logf}" 2>/dev/null | tail -1)" ;;
      ocrbench)   sc="$(grep -oP "'ocrbench_accuracy[^']*': \K[0-9.]+" "${logf}" 2>/dev/null | tail -1)" ;;
      realworldqa|ai2d) sc="$(grep -oP "exact_match,flexible-extract': \K[0-9.]+" "${logf}" 2>/dev/null | tail -1)" ;;
    esac
    echo "${cfg}/${step}: ${sc:-NA}" | tee -a "${STATUS}"
    echo "${sc:-NA}" > "${marker}"
    echo "===== DONE  ${cfg}/${step} $(date) (exit=0, score=${sc:-NA}) =====" | tee -a "${STATUS}"
  else
    echo "===== FAIL  ${cfg}/${step} $(date) (exit=${rc}) =====" | tee -a "${STATUS}"
  fi
  return 0
}

# run_cfg <cfg> <wbits> <abits> <postfix> <runscript>  [extra env...]
run_cfg() {
  local cfg="$1"; local wb="$2"; local ab="$3"; local pf="$4"; local rs="$5"; shift 5
  local common_env="WBITS=${wb} ABITS=${ab} POSTFIX=${pf} $*"

  # Step 1: realworldqa — train first if this config has no ckpt yet.
  local skip=0
  [[ -n "$(ckpt_of "${wb}" "${ab}" "${pf}")" ]] && skip=1
  run_step "${cfg}" realworldqa env ${common_env} SKIP_TRAIN=${skip} TASKS=realworldqa bash "${rs}"

  # Steps 2-4: eval-only, reuse ckpt.
  run_step "${cfg}" mmmu_val    env ${common_env} SKIP_TRAIN=1 TASKS=mmmu_val    bash "${rs}"
  run_step "${cfg}" ocrbench    env ${common_env} SKIP_TRAIN=1 TASKS=ocrbench    bash "${rs}"
  run_step "${cfg}" ai2d        env ${common_env} SKIP_TRAIN=1 TASKS=ai2d        bash "${rs}"
}

MASQ="scripts/run_qwen7b_w4a16_masquant_eval.sh"
ADAMAS="scripts/run_qwen7b_adamas.sh"

run_cfg masquant_w3a16 3 16 masquant_w3a16 "${MASQ}"
run_cfg masquant_w3a8  3 8  masquant_w3a8  "${MASQ}"
run_cfg adamas_w3a16   3 16 adamas_w3a16   "${ADAMAS}" MP_HIGH=6 MP_LOW=3
run_cfg adamas_w3a8    3 8  adamas_w3a8    "${ADAMAS}" MP_HIGH=6 MP_LOW=3

echo "ALL_W3_DONE $(date)" | tee -a "${STATUS}"
