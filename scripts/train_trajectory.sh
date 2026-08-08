#!/bin/bash
# ============================================================================
# train_trajectory.sh — train ONE benchmark with trajectory GRPO.
#
# Clean, documented front-end over scripts/mind2web_trajectory_grpo_fullft.sh
# (the engine: hardware-profile auto-detect, BENCHMARK->config/data wiring,
# Ray/JIT/NCCL setup, batch-constraint handling). Defaults to FULL-PARAMETER
# fine-tuning (LORA_RANK=0); set LORA_RANK>0 for LoRA.
#
# On any GPU(s) with >=70GB VRAM each (e.g. 2x RTX PRO 6000 97GB) the engine
# auto-selects the FAST profile: no CPU offload, optimizer on-GPU — ~10-20x
# faster than the 24GB-card defaults.
#
# USAGE
#   BENCHMARK=mind2web|android_control|omniact|screenspot_pro \
#     bash scripts/train_trajectory.sh
#
# COMMON OPTIONS (environment variables; all optional)
#   MAX_STEPS=             # cap training steps (default: full TOTAL_EPOCHS pass)
#   TOTAL_EPOCHS=1
#   ROLLOUT_BATCH_SIZE=8   # #tasks per step
#   ROLLOUT_N=4            # GRPO group size (samples per fixed state)
#   VAL_FREQ=10            # validate every N steps   SAVE_FREQ=50
#   DATASET_MAX_EXAMPLES=  # cap train/val pool (handy for quick runs)
#   MODEL_PATH=<dir>            # base model (default ../models/Qwen/Qwen2.5-VL-3B-Instruct)
#   LOAD_CHECKPOINT_PATH=<dir>  # resume from .../<exp>/global_step_<N>
#   GPU_MEM_UTIL=0.4       # vLLM VRAM fraction (FAST default; was 0.5)
#   LORA_RANK=0            # 0 = full-FT; e.g. 32 = LoRA
#   LOGGER='["console","wandb"]'  # default; export WANDB_API_KEY first.
#                                 # Use LOGGER='["console"]' to skip W&B.
#   EXPERIMENT_NAME=<name>
#
# NOTE: trajectory rollout requires worker.actor.global_batch_size == 1 (the engine
# already enforces this); raise throughput via ROLLOUT_BATCH_SIZE, not global_batch_size.
#
# EXAMPLES
#   BENCHMARK=mind2web        LOGGER='["console"]' bash scripts/train_trajectory.sh       # full epoch, full-FT
#   BENCHMARK=omniact MAX_STEPS=50 LOGGER='["console"]' bash scripts/train_trajectory.sh
#   WANDB_API_KEY=xxx BENCHMARK=android_control bash scripts/train_trajectory.sh          # with W&B
# ============================================================================
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

: "${BENCHMARK:?set BENCHMARK=mind2web|android_control|omniact|screenspot_pro}"
: "${EXPERIMENT_NAME:=${BENCHMARK}_train_$(date +%Y%m%d_%H%M%S)}"
export BENCHMARK EXPERIMENT_NAME
export VAL_ONLY=false   # training (eval_trajectory.sh sets this to true)
[[ -n "${MODEL_PATH:-}" ]] && export MODEL_PATH
[[ -n "${LOAD_CHECKPOINT_PATH:-}" ]] && export LOAD_CHECKPOINT_PATH

LOG_DIR="${SCRIPT_DIR}/../logs"; mkdir -p "${LOG_DIR}"
LOG="${LOG_DIR}/${EXPERIMENT_NAME}.log"
echo "[train_trajectory] BENCHMARK=${BENCHMARK} mode=$([[ "${LORA_RANK:-0}" == 0 ]] && echo full-FT || echo "LoRA(rank=${LORA_RANK})")"
echo "[train_trajectory] max_steps=${MAX_STEPS:-<full epoch>} rollout_bs=${ROLLOUT_BATCH_SIZE:-8} n=${ROLLOUT_N:-4}"
echo "[train_trajectory] log -> ${LOG}"

set +e
bash "${SCRIPT_DIR}/mind2web_trajectory_grpo_fullft.sh" 2>&1 | tee "${LOG}"
rc=${PIPESTATUS[0]}
set -e

echo ""
echo "================ TRAIN SUMMARY: ${BENCHMARK} ================"
if [[ $rc -ne 0 ]]; then
  echo "  rc=${rc} (FAILED) — see ${LOG}"; exit $rc
fi
echo "  steps reached: $(tr '\r' '\n' < "${LOG}" | grep -aoE 'Running step: *[0-9.]+/[0-9.]+' | tail -1)"
echo "  val reward_score: $(tr '\r' '\n' < "${LOG}" | sed 's/\x1b\[[0-9;]*m//g' | grep -aoE 'reward_score[: ]+[0-9.]+' | grep -oE '[0-9.]+' | tr '\n' ' ')"
ckpt=$(ls -dt "${SCRIPT_DIR}/../EasyR1/checkpoints/grpo_curriculum/${EXPERIMENT_NAME}/global_step_"* 2>/dev/null | head -1)
echo "  checkpoint: ${ckpt:-<none (save_freq not reached)>}"
echo "============================================================"
