#!/bin/bash
# Shared helpers for the main-results scripts.
_LIB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${_LIB_DIR}/.." && pwd)"
SCRIPTS="${REPO}/scripts"
LOG_DIR="${REPO}/logs"
RESULTS_DIR="${RESULTS_DIR:-${REPO}/results}"
RESULTS_MD="${RESULTS_MD:-${RESULTS_DIR}/main_results.md}"
RESULTS_TSV="${RESULTS_TSV:-${RESULTS_DIR}/main_results.tsv}"
CKPT_ROOT="${REPO}/EasyR1/checkpoints/grpo_curriculum"

vbatch() { case "$1" in screenspot_pro|omniact|unified) echo 4;; *) echo 8;; esac; }

# discrete budget levels per benchmark (must match data/budget.py BUDGET_LEVELS)
levels_for() { case "$1" in android_control) echo "1 2 4 8";; *) echo "1 2 4 8 16";; esac; }

# Sweep pool size per benchmark. The band filter selects STATES but the dataloader
# batches TASKS, so a task survives if ANY of its states is selected: multi-step
# benchmarks get a ~states/task amplification that single-step ones do not
# (mind2web 7.7, android 5.4, omniact/screenspot 1.0 states/task). Single-step
# benchmarks therefore need a much larger pool for the same trainable-task count.
sweep_n_for() {
  case "$1" in
    mind2web)                 echo 64  ;;
    android_control)          echo 96  ;;
    omniact|screenspot_pro)   echo 384 ;;
    unified)                  echo 256 ;;
    *)                        echo 64  ;;
  esac
}

parse_reward() {  # <logfile>
  local log="$1" v=""
  [[ -f "$log" ]] || { echo "NA"; return; }
  v=$(tr '\r' '\n' < "$log" | sed 's/\x1b\[[0-9;]*m//g' \
        | grep -aoE 'reward_score[":= ]+[0-9.]+' | grep -oE '[0-9.]+' | tail -1)
  echo "${v:-NA}"
}

last_checkpoint() {  # <experiment_name>
  ls -dt "${CKPT_ROOT}/$1/global_step_"* 2>/dev/null | head -1
}

record() {  # <method> <benchmark> <reward> <ckpt> <log>
  local method="$1" bench="$2" reward="$3" ckpt="${4:-}" log="${5:-}"
  mkdir -p "${RESULTS_DIR}"; touch "${RESULTS_TSV}"
  awk -F'\t' -v m="$method" -v b="$bench" '!($1==m && $2==b)' "${RESULTS_TSV}" > "${RESULTS_TSV}.tmp" || true
  mv "${RESULTS_TSV}.tmp" "${RESULTS_TSV}"
  printf '%s\t%s\t%s\t%s\t%s\n' "$method" "$bench" "$reward" "$ckpt" "$log" >> "${RESULTS_TSV}"
  render_md
  echo "[results] ${method} / ${bench} -> reward_score=${reward}"
}

render_md() {
  { printf '# Main Results — val reward_score\n\n';
    printf '| method | benchmark | val_reward_score | checkpoint | log |\n';
    printf '|---|---|---|---|---|\n';
    sort -t"$(printf '\t')" -k2,2 -k1,1 "${RESULTS_TSV}" 2>/dev/null \
      | while IFS="$(printf '\t')" read -r m b r c l; do
          printf '| %s | %s | %s | %s | %s |\n' "$m" "$b" "$r" "${c:-—}" "$(basename "${l:-—}" 2>/dev/null)";
        done;
  } > "${RESULTS_MD}"
}
