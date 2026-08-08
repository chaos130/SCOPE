#!/bin/bash
# Condition ③ variant ours_4: ②'s vanilla GRPO recipe with the dense reward on
# (REWARD_DENSE=full), no challenger/curriculum.
# Names: ours4_<bench>_grpo / ours4_<bench>_grpo_eval; results row: ours_4.
export REWARD_DENSE=full
export MAX_STEPS="${MAX_STEPS:-300}"
METHOD_ID=ours_4 EXP_TAG=ours4 exec bash "$(dirname "${BASH_SOURCE[0]}")/run_baseline_grpo.sh"
