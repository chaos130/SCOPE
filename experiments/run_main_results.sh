#!/bin/bash
# Run all three conditions and print results/main_results.md. Plain shell, no PBS.
set -uo pipefail
HERE="$(dirname "${BASH_SOURCE[0]}")"
source "${HERE}/lib.sh"

bash "${HERE}/run_baseline_zeroshot.sh"
bash "${HERE}/run_baseline_grpo.sh"
if [[ "${OURS_READY:-0}" == "1" ]]; then
  bash "${HERE}/run_ours.sh"
else
  echo "[main] ③ ours skipped (set OURS_READY=1 once wired)"
fi

echo; cat "${RESULTS_MD}" 2>/dev/null || echo "(no results yet)"
