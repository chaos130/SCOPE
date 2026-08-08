#!/bin/bash
# Resume Condition ③ from START_ROUND (default 1). Keeps existing checkpoints;
# rebuilds missing round outputs (phat/budgets); skips finished train stages.
#
#   START_ROUND=1 BENCHMARKS=mind2web LOGGER='["console"]' VLLM_SLEEP_MODE=false \
#     bash experiments/resume_ours_from_round2.sh
#
# Round dirs with a valid phat.json are kept; only missing/broken rounds are cleared.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
[[ -f "${_LIB_DIR}/method_ours.env" ]] && source "${_LIB_DIR}/method_ours.env"

BENCHMARKS="${BENCHMARKS:-mind2web}"
VARIANT="${VARIANT:-ours}"
case "$VARIANT" in
  ours)   TAG=ours;  REWARD_DENSE=off   ;;
  ours_2) TAG=ours2; REWARD_DENSE=point ;;
  ours_3) TAG=ours3; REWARD_DENSE=full  ;;
  *) echo "ERROR: unsupported VARIANT=${VARIANT}" >&2; exit 1 ;;
esac
export REWARD_DENSE

step_of() { local c="${1:-}"; [[ -n "$c" ]] && { basename "$c" | grep -oE '[0-9]+$'; } || echo 0; }
weight_of_round() {
  local k="$1"; set -- ${SAVINGS_WEIGHTS}; (( k > $# )) && k=$#; eval echo "\${${k}}"
}

START_ROUND="${START_ROUND:-1}"

for bench in $BENCHMARKS; do
  sn="${SWEEP_N:-$(sweep_n_for "$bench")}"

  if (( START_ROUND > 1 )); then
    solver_ckpt="$(last_checkpoint "${TAG}_${bench}_solver_r$((START_ROUND - 1))")"
    chal_ckpt="$(last_checkpoint "${TAG}_${bench}_challenger_r$((START_ROUND - 1))")"
    [[ -n "$solver_ckpt" ]] || { echo "[resume] missing solver ckpt for r$((START_ROUND-1))" >&2; exit 1; }
    [[ -n "$chal_ckpt" ]] || { echo "[resume] missing challenger ckpt for r$((START_ROUND-1))" >&2; exit 1; }
    echo "[resume] seed solver=${solver_ckpt}"
    echo "[resume] seed chal=${chal_ckpt}"
  else
    solver_ckpt=""; chal_ckpt=""
  fi

  for k in $(seq "$START_ROUND" "$K_ROUNDS"); do
    RD="${REPO}/outputs/${VARIANT}/${bench}/round${k}"
    mkdir -p "$RD"
    off=$(( (k - 1) * sn ))

    # Rebuild only when phat is missing (wiped mid-run / never produced).
    if [[ ! -s "${RD}/phat.json" ]]; then
      echo "[resume] round${k}: no phat.json — clearing dumps and re-sweeping"
      rm -rf "${RD}/sweep_"* "${RD}/propose_dump" "${RD}/budgets.json" "${RD}/phat.json"
      mkdir -p "$RD"
      echo "===== ③ ${bench} round ${k}/${K_ROUNDS}: sweep (n=${sn} offset=${off}) ====="
      BENCHMARK="$bench" ROUND="$k" ROUND_DIR="$RD" SOLVER_CKPT="$solver_ckpt" \
        SWEEP_N="$sn" DATASET_OFFSET="$off" PHAT_M="$PHAT_M" SUCCESS_THR="$SUCCESS_THR" \
        SWEEP_TEMPERATURE="$SWEEP_TEMPERATURE" env ${MODEL_PATH:+MODEL_PATH="$MODEL_PATH"} \
        bash "${_LIB_DIR}/sweep_budgets.sh" \
        || { echo "[ours] ${bench} r${k} SWEEP FAILED"; record "$VARIANT" "$bench" "NA" "" ""; continue 2; }
    else
      echo "[resume] round${k}: keep existing phat.json ($(python3 -c 'import json,sys; print(len(json.load(open(sys.argv[1]))))' "${RD}/phat.json") states)"
    fi

    echo "===== ③ ${bench} round ${k}: challenger train ====="
    texp="${TAG}_${bench}_challenger_r${k}"
    ctarget=$(( $(step_of "$chal_ckpt") + CHALLENGER_STEPS ))
    have="$(last_checkpoint "$texp")"
    if [[ -n "$have" ]] && (( $(step_of "$have") >= ctarget )); then
      chal_ckpt="$have"
      echo "[resume] skip challenger ${texp} @ ${chal_ckpt}"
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

    if [[ -s "${RD}/budgets.json" ]]; then
      echo "[resume] round${k}: keep existing budgets.json ($(python3 -c 'import json,sys; print(len(json.load(open(sys.argv[1]))))' "${RD}/budgets.json") states)"
    else
      echo "===== ③ ${bench} round ${k}: propose ====="
      BENCHMARK_UNDERLYING="$bench" ROUND="$k" ROUND_DIR="$RD" CHALLENGER_CKPT="$chal_ckpt" \
        SWEEP_N="$sn" DATASET_OFFSET="$off" MIN_TASKS="$MIN_TASKS" \
        INFORMATIVE_DELTA="$INFORMATIVE_DELTA" env ${MODEL_PATH:+MODEL_PATH="$MODEL_PATH"} \
        bash "${_LIB_DIR}/propose_budgets.sh" \
        || { echo "[ours] ${bench} r${k} PROPOSE FAILED"; record "$VARIANT" "$bench" "NA" "" ""; continue 2; }
    fi
    n_budgets="$(python3 -c 'import json,sys; print(len(json.load(open(sys.argv[1]))))' "${RD}/budgets.json")"
    (( n_budgets > 0 )) \
      || { echo "[ours] ${bench} r${k} EMPTY budgets.json"; record "$VARIANT" "$bench" "NA" "" ""; continue 2; }
    n_tasks="$(python3 -c 'import json,sys; b=json.load(open(sys.argv[1])); print(len({k.rsplit(":",1)[0] for k in b}))' "${RD}/budgets.json")"
    solver_rbs="${ROLLOUT_BATCH_SIZE:-8}"; (( n_tasks < solver_rbs )) && solver_rbs="$n_tasks"

    echo "===== ③ ${bench} round ${k}: solver train ====="
    sexp="${TAG}_${bench}_solver_r${k}"
    starget=$(( $(step_of "$solver_ckpt") + SOLVER_STEPS ))
    have="$(last_checkpoint "$sexp")"
    if [[ -n "$have" ]] && (( $(step_of "$have") >= starget )); then
      solver_ckpt="$have"
      echo "[resume] skip solver ${sexp} @ ${solver_ckpt}"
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
