#!/bin/bash
# ============================================================================
# eval_trajectory.sh — evaluate a model on ONE benchmark's validation set.
#
# Runs the SAME trajectory rollout + reward as training, but with
# trainer.val_only=true (no policy update). Reuses scripts/mind2web_trajectory_grpo_fullft.sh
# so the environment, hardware profile, Ray/JIT setup and dataset wiring are
# identical to training — eval and training never diverge.
#
# USAGE
#   BENCHMARK=mind2web|android_control|omniact|screenspot_pro \
#     bash scripts/eval_trajectory.sh
#
# COMMON OPTIONS (environment variables; all optional)
#   EVAL_N=100                # cap on #validation examples (set "" or 0 for the FULL val set)
#   MODEL_PATH=<dir>          # which base model to eval (default: ../models/Qwen/Qwen2.5-VL-3B-Instruct)
#   LOAD_CHECKPOINT_PATH=<d>  # eval a TRAINED checkpoint: .../<exp>/global_step_<N>
#   VAL_BATCH_SIZE=8          # val rollout batch (use 4 for screenspot_pro / vision)
#   EXPERIMENT_NAME=<name>    # output/log namespace (default: <bench>_eval_<timestamp>)
#   VAL_DUMP_DIR=<dir>        # per-step trajectory dump (default: logs/val_dumps/<exp>);
#                             # aggregated to official metrics after the run
#   ROLLOUT_N / ROLLOUT_BATCH_SIZE / GPU_MEM_UTIL ...   # same knobs as training
#
# EXAMPLES
#   # baseline (untrained) model on 100 Mind2Web val tasks
#   BENCHMARK=mind2web bash scripts/eval_trajectory.sh
#   # full ScreenSpot-Pro val set, vision-safe batch
#   BENCHMARK=screenspot_pro EVAL_N= VAL_BATCH_SIZE=4 bash scripts/eval_trajectory.sh
#   # evaluate a trained checkpoint
#   BENCHMARK=omniact LOAD_CHECKPOINT_PATH=EasyR1/checkpoints/grpo_curriculum/omniact_grpo_fullft_*/global_step_20 \
#     bash scripts/eval_trajectory.sh
#
# Reads the per-benchmark validation reward (reward_score + sub-metrics) from the
# trainer's console output and prints a one-line summary at the end.
# ============================================================================
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

: "${BENCHMARK:?set BENCHMARK=mind2web|android_control|omniact|screenspot_pro}"
: "${EVAL_N:=100}"
: "${VAL_BATCH_SIZE:=8}"
: "${LOGGER:=[\"console\"]}"
: "${EXPERIMENT_NAME:=${BENCHMARK}_eval_$(date +%Y%m%d_%H%M%S)}"
: "${VAL_DUMP_DIR:=$(cd "${SCRIPT_DIR}/.." && pwd)/logs/val_dumps/${EXPERIMENT_NAME}}"

export BENCHMARK VAL_BATCH_SIZE LOGGER EXPERIMENT_NAME VAL_DUMP_DIR
export VAL_ONLY=true
# Official metrics need exactly one fresh pass over the val set in the dump dir.
mkdir -p "${VAL_DUMP_DIR}"
rm -f "${VAL_DUMP_DIR}"/step_*.json "${VAL_DUMP_DIR}/official_metrics.json"
# Cap val size unless EVAL_N is empty/0 (then use the full validation set).
if [[ -n "${EVAL_N}" && "${EVAL_N}" != "0" ]]; then export DATASET_MAX_EXAMPLES="${EVAL_N}"; fi
[[ -n "${MODEL_PATH:-}" ]] && export MODEL_PATH
[[ -n "${LOAD_CHECKPOINT_PATH:-}" ]] && export LOAD_CHECKPOINT_PATH

LOG_DIR="${SCRIPT_DIR}/../logs"; mkdir -p "${LOG_DIR}"
LOG="${LOG_DIR}/${EXPERIMENT_NAME}.log"
echo "[eval_trajectory] BENCHMARK=${BENCHMARK} EVAL_N=${EVAL_N:-full} val_bs=${VAL_BATCH_SIZE} ckpt=${LOAD_CHECKPOINT_PATH:-<base model>}"
echo "[eval_trajectory] log -> ${LOG}"

# Run eval (val_only) through the standard trainer; tee so the user sees progress.
set +e
bash "${SCRIPT_DIR}/mind2web_trajectory_grpo_fullft.sh" 2>&1 | tee "${LOG}"
rc=${PIPESTATUS[0]}
set -e

echo ""
echo "================ EVAL SUMMARY: ${BENCHMARK} ================"
if [[ $rc -ne 0 ]]; then
  echo "  rc=${rc} (FAILED) — see ${LOG}"
  exit $rc
fi
# Extract the validation metrics verl prints (tqdm uses \r, so split on it first).
tr '\r' '\n' < "${LOG}" \
  | sed 's/\x1b\[[0-9;]*m//g' \
  | grep -aoE "(reward_score|val/[a-z_/]+|[a-z_]+_reward|[a-z_]+_hit|center_score|seq_match|action_score)[: ]+[0-9.]+" \
  | awk '!seen[$0]++' | tail -25 \
  || echo "  (no metric lines parsed — inspect ${LOG})"
echo "==========================================================="

# Reduce the dumped trajectories to the official metric table (markdown+tsv+json).
# Best-effort: the challenger task has no official metric, and a reduction failure
# must never fail the eval run (the ③ sweep/propose steps call this script).
if [[ "${BENCHMARK}" != challenger ]] && compgen -G "${VAL_DUMP_DIR}/step_*.json" > /dev/null; then
  "${PYTHON_BIN:-python3}" "${SCRIPT_DIR}/../experiments/official_metrics.py" --dump_dir "${VAL_DUMP_DIR}" \
    || echo "[eval_trajectory] official metrics skipped (${VAL_DUMP_DIR})"
fi
