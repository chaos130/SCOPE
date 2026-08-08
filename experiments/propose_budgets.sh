#!/bin/bash
# Propose: frozen challenger greedy-decodes a budget per state; the states that
# can actually teach the solver are written to ROUND_DIR/budgets.json.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

: "${BENCHMARK_UNDERLYING:?set BENCHMARK_UNDERLYING=mind2web|android_control|omniact|screenspot_pro|unified}"
: "${ROUND_DIR:?set ROUND_DIR (absolute)}"
: "${CHALLENGER_CKPT:?set CHALLENGER_CKPT (.../global_step_N)}"
: "${ROUND:=1}"
: "${SWEEP_N:=64}"
: "${DATASET_OFFSET:=0}"
: "${INFORMATIVE_DELTA:=0.25}"
: "${MIN_TASKS:=16}"

_pool_meta="${ROUND_DIR}/propose_dump/.pool_meta"
_need_propose=1
if [[ -s "${ROUND_DIR}/propose_dump/step_0000.json" ]]; then
  if [[ -f "${_pool_meta}" ]] && [[ "$(cat "${_pool_meta}")" == "${SWEEP_N}:${DATASET_OFFSET}" ]]; then
    _need_propose=0
  else
    echo "[propose] pool changed (n=${SWEEP_N} offset=${DATASET_OFFSET}); clearing stale propose_dump" >&2
    rm -rf "${ROUND_DIR}/propose_dump"
  fi
fi

if [[ "${_need_propose}" -eq 1 ]]; then
  BENCHMARK=challenger CHALLENGER_UNDERLYING="$BENCHMARK_UNDERLYING" \
    PHAT_FILE="${ROUND_DIR}/phat.json" CHALLENGER_VAL_MODE=full \
    EVAL_N="$SWEEP_N" DATASET_OFFSET="$DATASET_OFFSET" \
    VAL_BATCH_SIZE=8 VAL_ROLLOUT_N=1 VAL_TEMPERATURE=0.0 VAL_TOP_P=1.0 \
    VAL_DUMP_DIR="${ROUND_DIR}/propose_dump" MAX_RESPONSE_LENGTH=16 LOGGER='["console"]' \
    LOAD_CHECKPOINT_PATH="$CHALLENGER_CKPT" env ${MODEL_PATH:+MODEL_PATH="$MODEL_PATH"} \
    EXPERIMENT_NAME="ours_${BENCHMARK_UNDERLYING}_propose_r${ROUND}" \
    bash "${SCRIPTS}/eval_trajectory.sh" || exit 1
  mkdir -p "${ROUND_DIR}/propose_dump"
  echo "${SWEEP_N}:${DATASET_OFFSET}" > "${_pool_meta}"
fi

PYTHONPATH="${REPO}${PYTHONPATH:+:$PYTHONPATH}" \
  python3 "${_LIB_DIR}/select_states.py" \
    --round_dir "$ROUND_DIR" --delta "$INFORMATIVE_DELTA" --min_tasks "$MIN_TASKS"
