#!/bin/bash
# Condition ③: learned-challenger short-road curriculum GRPO.
# K rounds per benchmark: sweep -> challenger train -> propose -> solver train,
# then headline eval + cost-success frontier. Fixed experiment names resume re-runs.
# VARIANT=ours|ours_2|ours_3 picks the dense-reward variant;
# default 'ours' reproduces today's names/paths byte-for-byte.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
[[ -f "${_LIB_DIR}/method_ours.env" ]] && source "${_LIB_DIR}/method_ours.env"

BENCHMARKS="${BENCHMARKS:-mind2web android_control omniact screenspot_pro}"

VARIANT="${VARIANT:-ours}"
case "$VARIANT" in
  ours)   TAG=ours;  REWARD_DENSE=off   ;;
  ours_2) TAG=ours2; REWARD_DENSE=point ;;
  ours_3) TAG=ours3; REWARD_DENSE=full  ;;
  *) echo "ERROR: unsupported VARIANT=${VARIANT} (ours|ours_2|ours_3)" >&2; exit 1 ;;
esac
export REWARD_DENSE

step_of() { local c="${1:-}"; [[ -n "$c" ]] && { basename "$c" | grep -oE '[0-9]+$'; } || echo 0; }
weight_of_round() {  # <k> -> w_k from SAVINGS_WEIGHTS (clamped to the last weight)
  local k="$1"; set -- ${SAVINGS_WEIGHTS}; (( k > $# )) && k=$#; eval echo "\${${k}}"
}

for bench in $BENCHMARKS; do
  solver_ckpt=""; chal_ckpt=""
  # Single-step benchmarks need a much larger pool (no states/task amplification).
  sn="${SWEEP_N:-$(sweep_n_for "$bench")}"
  for k in $(seq 1 "$K_ROUNDS"); do
    RD="${REPO}/outputs/${VARIANT}/${bench}/round${k}"; mkdir -p "$RD"
    # Rotate the pool every round so a round never re-mines what the last one mastered.
    off=$(( (k - 1) * sn ))

    echo "===== ③ ${bench} round ${k}/${K_ROUNDS}: sweep (n=${sn} offset=${off}) ====="
    BENCHMARK="$bench" ROUND="$k" ROUND_DIR="$RD" SOLVER_CKPT="$solver_ckpt" \
      SWEEP_N="$sn" DATASET_OFFSET="$off" PHAT_M="$PHAT_M" SUCCESS_THR="$SUCCESS_THR" \
      SWEEP_TEMPERATURE="$SWEEP_TEMPERATURE" env ${MODEL_PATH:+MODEL_PATH="$MODEL_PATH"} \
      bash "${_LIB_DIR}/sweep_budgets.sh" \
      || { echo "[ours] ${bench} r${k} SWEEP FAILED"; record "$VARIANT" "$bench" "NA" "" ""; continue 2; }

    echo "===== ③ ${bench} round ${k}: challenger train ====="
    texp="${TAG}_${bench}_challenger_r${k}"
    ctarget=$(( $(step_of "$chal_ckpt") + CHALLENGER_STEPS ))
    have="$(last_checkpoint "$texp")"
    if [[ -n "$have" ]] && (( $(step_of "$have") >= ctarget )); then
      chal_ckpt="$have"                                    # round already trained
    else
      BENCHMARK=challenger CHALLENGER_UNDERLYING="$bench" PHAT_FILE="${RD}/phat.json" \
        SAVINGS_WEIGHT="$(weight_of_round "$k")" DATASET_MAX_EXAMPLES="$sn" \
        DATASET_OFFSET="$off" \
        ROLLOUT_N="$CHALLENGER_ROLLOUT_N" MAX_RESPONSE_LENGTH="$CHALLENGER_MAX_RESPONSE_LENGTH" \
        TOTAL_EPOCHS=100 MAX_STEPS="$ctarget" \
        SAVE_FREQ="$CHALLENGER_STEPS" VAL_FREQ="$CHALLENGER_STEPS" LOGGER="$LOGGER" \
        env ${chal_ckpt:+LOAD_CHECKPOINT_PATH="$chal_ckpt"} ${MODEL_PATH:+MODEL_PATH="$MODEL_PATH"} \
        EXPERIMENT_NAME="$texp" bash "${SCRIPTS}/train_trajectory.sh" \
        || { echo "[ours] ${bench} r${k} CHALLENGER TRAIN FAILED"; record "$VARIANT" "$bench" "NA" "" "${LOG_DIR}/${texp}.log"; continue 2; }
      chal_ckpt="$(last_checkpoint "$texp")"
    fi
    [[ -n "$chal_ckpt" ]] || { echo "[ours] ${bench} r${k} no challenger ckpt"; record "$VARIANT" "$bench" "NA" "" "${LOG_DIR}/${texp}.log"; continue 2; }

    echo "===== ③ ${bench} round ${k}: propose ====="
    BENCHMARK_UNDERLYING="$bench" ROUND="$k" ROUND_DIR="$RD" CHALLENGER_CKPT="$chal_ckpt" \
      SWEEP_N="$sn" DATASET_OFFSET="$off" MIN_TASKS="$MIN_TASKS" \
      INFORMATIVE_DELTA="$INFORMATIVE_DELTA" env ${MODEL_PATH:+MODEL_PATH="$MODEL_PATH"} \
      bash "${_LIB_DIR}/propose_budgets.sh" \
      || { echo "[ours] ${bench} r${k} PROPOSE FAILED"; record "$VARIANT" "$bench" "NA" "" ""; continue 2; }
    # An empty budgets.json would silently disable drop-mode in the adapters and
    # train the solver on plain uncompressed GRPO; fail the benchmark instead.
    n_budgets="$(python3 -c 'import json,sys; print(len(json.load(open(sys.argv[1]))))' "${RD}/budgets.json")"
    (( n_budgets > 0 )) \
      || { echo "[ours] ${bench} r${k} EMPTY budgets.json (band filter kept 0 states)"; record "$VARIANT" "$bench" "NA" "" ""; continue 2; }
    # drop-mode keeps only budgeted TASKS; cap the solver rollout batch by that
    # count so the train dataloader (drop_last=True) always has >= 1 batch.
    n_tasks="$(python3 -c 'import json,sys; b=json.load(open(sys.argv[1])); print(len({k.rsplit(":",1)[0] for k in b}))' "${RD}/budgets.json")"
    solver_rbs="${ROLLOUT_BATCH_SIZE:-8}"; (( n_tasks < solver_rbs )) && solver_rbs="$n_tasks"

    echo "===== ③ ${bench} round ${k}: solver train ====="
    sexp="${TAG}_${bench}_solver_r${k}"
    starget=$(( $(step_of "$solver_ckpt") + SOLVER_STEPS ))
    have="$(last_checkpoint "$sexp")"
    if [[ -n "$have" ]] && (( $(step_of "$have") >= starget )); then
      solver_ckpt="$have"                                  # round already trained
    else
      BENCHMARK="$bench" BUDGET_FILE="${RD}/budgets.json" BUDGET_DEFAULT=drop \
        DATASET_MAX_EXAMPLES="$sn" ROLLOUT_BATCH_SIZE="$solver_rbs" \
        TOTAL_EPOCHS=100 MAX_STEPS="$starget" \
        SAVE_FREQ="$SOLVER_STEPS" VAL_FREQ="$VAL_FREQ" LOGGER="$LOGGER" \
        env ${solver_ckpt:+LOAD_CHECKPOINT_PATH="$solver_ckpt"} ${MODEL_PATH:+MODEL_PATH="$MODEL_PATH"} \
        EXPERIMENT_NAME="$sexp" bash "${SCRIPTS}/train_trajectory.sh" \
        || { echo "[ours] ${bench} r${k} SOLVER TRAIN FAILED"; record "$VARIANT" "$bench" "NA" "" "${LOG_DIR}/${sexp}.log"; continue 2; }
      solver_ckpt="$(last_checkpoint "$sexp")"
    fi
    [[ -n "$solver_ckpt" ]] || { echo "[ours] ${bench} r${k} no solver ckpt"; record "$VARIANT" "$bench" "NA" "" "${LOG_DIR}/${sexp}.log"; continue 2; }
  done

  echo "===== ③ ours eval: ${bench} @ ${solver_ckpt} ====="
  eexp="${bench}_${TAG}_eval"
  BENCHMARK="$bench" LOAD_CHECKPOINT_PATH="$solver_ckpt" EXPERIMENT_NAME="$eexp" \
    EVAL_N="$EVAL_N" VAL_BATCH_SIZE="$(vbatch "$bench")" LOGGER='["console"]' \
    env ${MODEL_PATH:+MODEL_PATH="$MODEL_PATH"} \
    bash "${SCRIPTS}/eval_trajectory.sh" || echo "[ours] ${bench} EVAL FAILED (logs/${eexp}.log)"
  record "$VARIANT" "$bench" "$(parse_reward "${LOG_DIR}/${eexp}.log")" "$solver_ckpt" "${LOG_DIR}/${eexp}.log"

  # cost-success frontier: the same checkpoint at every uniform budget level
  if [[ "${FRONTIER_EVAL:-1}" == "1" ]]; then
    for b in $(levels_for "$bench"); do
      fexp="${bench}_${TAG}_frontier_b${b}"
      BENCHMARK="$bench" LOAD_CHECKPOINT_PATH="$solver_ckpt" BUDGET_LEVEL="$b" \
        EXPERIMENT_NAME="$fexp" EVAL_N="$EVAL_N" VAL_BATCH_SIZE="$(vbatch "$bench")" \
        LOGGER='["console"]' env ${MODEL_PATH:+MODEL_PATH="$MODEL_PATH"} \
        bash "${SCRIPTS}/eval_trajectory.sh" || echo "[ours] ${bench} FRONTIER b=${b} FAILED (logs/${fexp}.log)"
      record "${VARIANT}_b${b}" "$bench" "$(parse_reward "${LOG_DIR}/${fexp}.log")" "$solver_ckpt" "${LOG_DIR}/${fexp}.log"
    done
    python3 "${_LIB_DIR}/frontier.py" --bench "$bench" --tag "$TAG" || echo "[ours] ${bench} frontier summary skipped"
  fi
done
