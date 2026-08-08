#!/bin/bash
# Sweep: frozen solver evaluated on TRAIN states at every budget level;
# dumps parsed into ROUND_DIR/phat.json.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

: "${BENCHMARK:?set BENCHMARK=mind2web|android_control|omniact|screenspot_pro|unified}"
: "${ROUND_DIR:?set ROUND_DIR (absolute)}"
: "${ROUND:=1}"
: "${SOLVER_CKPT:=}"
: "${SWEEP_N:=64}"
: "${DATASET_OFFSET:=0}"   # round pool offset; the challenger MUST use the same slice
: "${PHAT_M:=8}"
: "${SUCCESS_THR:=0.99}"
: "${SWEEP_TEMPERATURE:=1.0}"
mkdir -p "${ROUND_DIR}"

train_split_for() { case "$1" in
  mind2web) echo "train/*.json";; android_control) echo "parsed_android_control.jsonl";;
  omniact) echo "train.json";; screenspot_pro) echo "annotations/*_windows.json";; esac; }

# A unified val-only run cannot see train states (the unified adapter picks per-leaf
# val files off the train split), so sweep unified as the four leaf sweeps and merge;
# leaf-qualified state_uids make the merge collision-free.
if [[ "${BENCHMARK}" == "unified" ]]; then
  LEAVES="mind2web android_control omniact screenspot_pro"
else
  LEAVES="${BENCHMARK}"
fi

for leaf in $LEAVES; do
  for b in $(levels_for "$leaf"); do
    if [[ "${BENCHMARK}" == "unified" ]]; then
      dump="${ROUND_DIR}/sweep_${leaf}_b${b}"; exp="ours_unified_sweep_r${ROUND}_${leaf}_b${b}"
    else
      dump="${ROUND_DIR}/sweep_b${b}"; exp="ours_${BENCHMARK}_sweep_r${ROUND}_b${b}"
    fi
    [[ -s "${dump}/step_0000.json" ]] && continue          # idempotent re-runs
    echo "===== sweep ${leaf} b=${b} -> ${dump} ====="
    # Sweep the TRAIN states (the ones the solver trains on) — HF_SPLIT=train
    # overrides the val_only default so benchmarks with an official train/val
    # split (android/omniact/ssp) measure p_hat on the same states the challenger
    # enumerates, not the disjoint validation split.
    BENCHMARK="$leaf" EVAL_N="$SWEEP_N" VAL_BATCH_SIZE="$(vbatch "$leaf")" \
      VAL_FILES="$(train_split_for "$leaf")" BUDGET_LEVEL="$b" HF_SPLIT=train \
      DATASET_OFFSET="$DATASET_OFFSET" \
      VAL_ROLLOUT_N="$PHAT_M" VAL_TEMPERATURE="$SWEEP_TEMPERATURE" VAL_TOP_P=1.0 \
      VAL_DUMP_DIR="$dump" LOGGER='["console"]' \
      env ${SOLVER_CKPT:+LOAD_CHECKPOINT_PATH="$SOLVER_CKPT"} ${MODEL_PATH:+MODEL_PATH="$MODEL_PATH"} \
      EXPERIMENT_NAME="$exp" \
      bash "${SCRIPTS}/eval_trajectory.sh" || exit 1
  done
done

python3 - "$ROUND_DIR" "$SUCCESS_THR" <<'PY'
import glob
import json
import os
import sys

round_dir, thr = sys.argv[1], float(sys.argv[2])
acc = {}  # uid -> {level: [hits, count]}
for path in sorted(glob.glob(os.path.join(round_dir, "sweep_*", "step_*.json"))):
    level = os.path.basename(os.path.dirname(path)).rsplit("_b", 1)[1]
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    for task in doc.get("tasks", []):
        for traj in task.get("trajectories", []):
            for step in traj.get("steps", []):
                uid = f"{task['task_uid']}:{step['step_index']}"
                succ = 1.0 if float((step.get("reward") or {}).get("answer", 0.0)) >= thr else 0.0
                hits = acc.setdefault(uid, {}).setdefault(level, [0.0, 0.0])
                hits[0] += succ
                hits[1] += 1.0
if not acc:
    sys.exit(f"[sweep] no dump rows under {round_dir}/sweep_*")
phat = {uid: {lvl: h / n for lvl, (h, n) in by.items()} for uid, by in acc.items()}
out = os.path.join(round_dir, "phat.json")
with open(out, "w", encoding="utf-8") as f:
    json.dump(phat, f, ensure_ascii=False, indent=2, sort_keys=True)
print(f"[sweep] {len(phat)} states -> {out}")
PY
