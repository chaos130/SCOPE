#!/bin/bash
# Condition ②: base + vanilla GRPO (train, then eval the final checkpoint).
# METHOD_ID/EXP_TAG let wrappers (run_ours4.sh) reuse the recipe under new names;
# defaults reproduce today's names byte-for-byte.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

BENCHMARKS="${BENCHMARKS:-mind2web android_control omniact screenspot_pro}"
METHOD_ID="${METHOD_ID:-base_grpo}"
EXP_TAG="${EXP_TAG:-}"
export MAX_STEPS="${MAX_STEPS:-500}"
export ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-8}"
export ROLLOUT_N="${ROLLOUT_N:-4}"
export VAL_FREQ="${VAL_FREQ:-10}"
export SAVE_FREQ="${SAVE_FREQ:-50}"
export LOGGER="${LOGGER:-[\"console\"]}"
EVAL_N="${EVAL_N:-100}"

for b in $BENCHMARKS; do
  texp="${EXP_TAG:+${EXP_TAG}_}${b}_grpo"; eexp="${texp}_eval"
  echo "===== ② GRPO train: ${b} ====="
  BENCHMARK="$b" EXPERIMENT_NAME="$texp" env ${MODEL_PATH:+MODEL_PATH="$MODEL_PATH"} \
    bash "${SCRIPTS}/train_trajectory.sh" \
    || { echo "[grpo] ${b} TRAIN FAILED"; record "$METHOD_ID" "$b" "NA" "" "${LOG_DIR}/${texp}.log"; continue; }

  ckpt="$(last_checkpoint "$texp")"
  if [[ -z "$ckpt" ]]; then
    record "$METHOD_ID" "$b" "$(parse_reward "${LOG_DIR}/${texp}.log")" "" "${LOG_DIR}/${texp}.log"; continue
  fi

  echo "===== ② GRPO eval: ${b} @ ${ckpt} ====="
  BENCHMARK="$b" LOAD_CHECKPOINT_PATH="$ckpt" EXPERIMENT_NAME="$eexp" \
    EVAL_N="$EVAL_N" VAL_BATCH_SIZE="$(vbatch "$b")" LOGGER='["console"]' \
    env ${MODEL_PATH:+MODEL_PATH="$MODEL_PATH"} \
    bash "${SCRIPTS}/eval_trajectory.sh" || echo "[grpo] ${b} EVAL FAILED (logs/${eexp}.log)"
  record "$METHOD_ID" "$b" "$(parse_reward "${LOG_DIR}/${eexp}.log")" "$ckpt" "${LOG_DIR}/${eexp}.log"
done
