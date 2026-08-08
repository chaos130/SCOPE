#!/bin/bash
# Rebuild results/main_results.{tsv,md} from existing logs (no GPU).
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

BENCHMARKS="${BENCHMARKS:-mind2web android_control omniact screenspot_pro}"
for b in $BENCHMARKS; do
  for pair in "base_zeroshot:${b}_zeroshot" "base_grpo:${b}_grpo_eval" "ours:${b}_ours_eval" \
              "ours_2:${b}_ours2_eval" "ours_3:${b}_ours3_eval" "ours_4:ours4_${b}_grpo_eval"; do
    method="${pair%%:*}"; exp="${pair##*:}"; log="${LOG_DIR}/${exp}.log"
    [[ -f "$log" ]] || continue
    case "$method" in
      base_grpo) ckpt="$(last_checkpoint "${b}_grpo")";;
      ours)      ckpt="$(ls -dt "${CKPT_ROOT}/ours_${b}_solver_r"*/global_step_* 2>/dev/null | head -1)";;
      ours_2)    ckpt="$(ls -dt "${CKPT_ROOT}/ours2_${b}_solver_r"*/global_step_* 2>/dev/null | head -1)";;
      ours_3)    ckpt="$(ls -dt "${CKPT_ROOT}/ours3_${b}_solver_r"*/global_step_* 2>/dev/null | head -1)";;
      ours_4)    ckpt="$(last_checkpoint "ours4_${b}_grpo")";;
      *)         ckpt="";;
    esac
    record "$method" "$b" "$(parse_reward "$log")" "$ckpt" "$log"
  done
done
mkdir -p "${RESULTS_DIR}"; touch "${RESULTS_TSV}"; render_md
cat "${RESULTS_MD}"
