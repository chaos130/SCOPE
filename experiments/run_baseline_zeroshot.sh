#!/bin/bash
# Condition ①: base model, zero-shot eval (no training).
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

BENCHMARKS="${BENCHMARKS:-mind2web android_control omniact screenspot_pro}"
EVAL_N="${EVAL_N:-100}"

for b in $BENCHMARKS; do
  exp="${b}_zeroshot"
  echo "===== ① zero-shot: ${b} ====="
  BENCHMARK="$b" EVAL_N="$EVAL_N" VAL_BATCH_SIZE="$(vbatch "$b")" \
    EXPERIMENT_NAME="$exp" LOGGER='["console"]' \
    env ${MODEL_PATH:+MODEL_PATH="$MODEL_PATH"} \
    bash "${SCRIPTS}/eval_trajectory.sh" || echo "[zeroshot] ${b} FAILED (logs/${exp}.log)"
  record "base_zeroshot" "$b" "$(parse_reward "${LOG_DIR}/${exp}.log")" "" "${LOG_DIR}/${exp}.log"
done
