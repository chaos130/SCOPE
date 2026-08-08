#!/bin/bash
# Mind2Web trajectory GRPO — FULL-PARAMETER fine-tuning (NO LoRA).
#
# Backbone FULL fine-tuning, vision tower FROZEN. Full FT is selected by
# LORA_RANK=0 (verl: _is_lora = lora.rank > 0). The full optimizer state is
# offloaded to CPU RAM so a 3B-VL model fits on 2x24GB — correct but SLOW
# (CPU-bound AdamW step). A single >=70GB GPU runs the FAST profile instead.
#
#   export WANDB_API_KEY=... && bash scripts/mind2web_trajectory_grpo_fullft.sh
#
# Hardware profiles (auto-detected each run):
#   1x >=70GB GPU  -> FAST  : no CPU offload, optimizer on-GPU, vllm_mem 0.50
#   else (2x24GB)  -> SLOW  : full param+optimizer CPU offload, vllm_mem 0.30
#
# Paths (data_path, model) come from env_defaults.sh; train/val shards from yaml.

set -euo pipefail
trap 'echo "ERROR: failed at line ${LINENO} (exit $?)" >&2' ERR

echo "[trajectory_grpo_fullft] $(date -Iseconds) starting..."

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
EASYR1_ROOT="${REPO_ROOT}/EasyR1"
: "${PYTHON_BIN:=python3}"
[[ -x "${PYTHON_BIN}" ]] || PYTHON_BIN="$(command -v python3)"

# shellcheck source=env_defaults.sh
source "${SCRIPT_DIR}/env_defaults.sh"
cd "${EASYR1_ROOT}"

# Ray requires absolute temp/cache paths even when repo data/model paths stay
# relative. Convert only runtime/cache directories here.
RAY_TMPDIR="$(realpath -m "${RAY_TMPDIR}")"
TMPDIR="$(realpath -m "${TMPDIR}")"
HF_HOME="$(realpath -m "${HF_HOME}")"
HF_DATASETS_CACHE="$(realpath -m "${HF_DATASETS_CACHE}")"
HF_HUB_CACHE="$(realpath -m "${HF_HUB_CACHE}")"
if (( ${#RAY_TMPDIR} > 50 )); then
  RAY_TMPDIR="/tmp/ray_wg_${USER:-user}"
  TMPDIR="/tmp/ray_wg_tmp_${USER:-user}"
fi

# vLLM and safetensors mmap large shards in multiple Ray workers; the host can
# have enough RAM while a low virtual-memory soft limit still makes mmap fail.
ulimit -v unlimited 2>/dev/null || true

export NCCL_P2P_DISABLE=1 \
       NCCL_IB_DISABLE=1 \
       NCCL_CUMEM_ENABLE=0 \
       NCCL_CUMEM_HOST_ENABLE=0 \
       NCCL_NVLS_ENABLE=0 \
       PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:False}" \
       HF_HUB_ENABLE_HF_TRANSFER=0 \
       RAY_TMPDIR="${RAY_TMPDIR}" \
       TMPDIR="${TMPDIR}" \
       HF_HOME="${HF_HOME}" \
       HF_DATASETS_CACHE="${HF_DATASETS_CACHE}" \
       HF_HUB_CACHE="${HF_HUB_CACHE}"
mkdir -p "$RAY_TMPDIR" "$TMPDIR" "$HF_HOME" "$HF_DATASETS_CACHE" "$HF_HUB_CACHE"

export WANDB_DIR="${WANDB_DIR:-${EASYR1_ROOT}/wandb}"
export WANDB_PROJECT="${WANDB_PROJECT:-grpo_curriculum}"
mkdir -p "$WANDB_DIR"

# --- hardware probe ---
_HOST_MEM_GB="$(awk '/MemTotal/ {print int($2/1024/1024 + 0.5)}' /proc/meminfo)"
if command -v nvidia-smi >/dev/null 2>&1; then
  _NGPU="$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')"
  # Avoid `| head -1` with pipefail (SIGPIPE exit 141).
  _GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)"
  _GPU_NAME="${_GPU_NAME%%$'\n'*}"
  _GPU_NAME="${_GPU_NAME#"${_GPU_NAME%%[![:space:]]*}"}"
  _GPU_VRAM_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null)"
  _GPU_VRAM_MIB="${_GPU_VRAM_MIB%%$'\n'*}"
  _GPU_VRAM_MIB="${_GPU_VRAM_MIB//[[:space:]]/}"
  _GPU_VRAM_GB="$(awk -v mib="${_GPU_VRAM_MIB}" 'BEGIN { printf "%.0f", mib/1024 }')"
else
  _NGPU=0
  _GPU_NAME="none"
  _GPU_VRAM_GB=0
fi

# --- profile selection: 1x>=70GB GPU (FAST) vs 2x24GB (SLOW full offload) ---
if [[ -z "${N_GPUS:-}" ]]; then
  [[ "${_NGPU}" -ge 2 ]] && N_GPUS=2 || N_GPUS=1
fi
[[ "${N_GPUS}" -ge 1 ]] || { echo "ERROR: no GPU (nvidia-smi -L empty)." >&2; exit 1; }

: "${TP_SIZE:=${N_GPUS}}"
_MAX_BATCHED_TOKENS_SET="${MAX_BATCHED_TOKENS+x}"
_MAX_MODEL_LEN_SET="${MAX_MODEL_LEN+x}"
_MAX_PROMPT_LENGTH_SET="${MAX_PROMPT_LENGTH+x}"
_MAX_RESPONSE_LENGTH_SET="${MAX_RESPONSE_LENGTH+x}"
_GPU_MEM_UTIL_SET="${GPU_MEM_UTIL+x}"
: "${MAX_BATCHED_TOKENS:=4352}"
: "${MAX_MODEL_LEN:=4352}"
: "${MAX_PROMPT_LENGTH:=4096}"
: "${MAX_RESPONSE_LENGTH:=256}"
: "${BENCHMARK:=mind2web}"
case "${BENCHMARK}" in
  mind2web)
    : "${CONFIG_PATH:=${REPO_ROOT}/configs/mind2web_trajectory_grpo_fullft.yaml}"
    : "${REWARD_FN:=${REPO_ROOT}/rewards/mind2web_trajectory.py:compute_score}"
    : "${DATASET_DATA_PATH:=${MIND2WEB_DATA}}"
    : "${LIMIT_IMAGES:=0}"
    ;;
  android_control)
    : "${CONFIG_PATH:=${REPO_ROOT}/configs/android_control_grpo_fullft.yaml}"
    : "${REWARD_FN:=${REPO_ROOT}/rewards/android_control.py:compute_score}"
    : "${DATASET_DATA_PATH:=${ANDROID_CONTROL_DATA}}"
    : "${LIMIT_IMAGES:=0}"
    ;;
  omniact)
    : "${CONFIG_PATH:=${REPO_ROOT}/configs/omniact_grpo_fullft.yaml}"
    : "${REWARD_FN:=${REPO_ROOT}/rewards/omniact.py:compute_score}"
    : "${DATASET_DATA_PATH:=${OMNIACT_DATA}}"
    : "${LIMIT_IMAGES:=0}"
    ;;
  screenspot_pro)
    : "${CONFIG_PATH:=${REPO_ROOT}/configs/screenspot_pro_grpo_fullft.yaml}"
    : "${REWARD_FN:=${REPO_ROOT}/rewards/screenspot_pro.py:compute_score}"
    : "${DATASET_DATA_PATH:=${SCREENSPOT_PRO_DATA}}"
    : "${LIMIT_IMAGES:=1}"
    ;;
  challenger)
    : "${CONFIG_PATH:=${REPO_ROOT}/configs/challenger_grpo_fullft.yaml}"
    : "${REWARD_FN:=${REPO_ROOT}/rewards/challenger.py:compute_score}"
    : "${CHALLENGER_UNDERLYING:=mind2web}"
    case "${CHALLENGER_UNDERLYING}" in
      mind2web)        : "${DATASET_DATA_PATH:=${MIND2WEB_DATA}}";        : "${TRAIN_FILES:=train/*.json}";                    : "${LIMIT_IMAGES:=0}" ;;
      android_control) : "${DATASET_DATA_PATH:=${ANDROID_CONTROL_DATA}}"; : "${TRAIN_FILES:=parsed_android_control.jsonl}";    : "${LIMIT_IMAGES:=0}" ;;
      omniact)         : "${DATASET_DATA_PATH:=${OMNIACT_DATA}}";         : "${TRAIN_FILES:=train.json}";                      : "${LIMIT_IMAGES:=0}" ;;
      screenspot_pro)  : "${DATASET_DATA_PATH:=${SCREENSPOT_PRO_DATA}}";  : "${TRAIN_FILES:=annotations/*_windows.json}";      : "${LIMIT_IMAGES:=1}" ;;
      unified)         : "${DATASET_DATA_PATH:=${DATA_ROOT}}";            : "${TRAIN_FILES:=}";                                : "${LIMIT_IMAGES:=1}" ;;
      *) echo "ERROR: unsupported CHALLENGER_UNDERLYING=${CHALLENGER_UNDERLYING}" >&2; exit 1 ;;
    esac
    : "${VAL_FILES:=${TRAIN_FILES}}"
    ;;
  unified)
    : "${CONFIG_PATH:=${REPO_ROOT}/configs/unified_grpo_fullft.yaml}"
    : "${REWARD_FN:=${REPO_ROOT}/rewards/unified.py:compute_score}"
    : "${DATASET_DATA_PATH:=${DATA_ROOT}}"
    : "${LIMIT_IMAGES:=1}"
    ;;
  *)
    echo "ERROR: unsupported BENCHMARK=${BENCHMARK}" >&2
    exit 1
    ;;
esac
_GLOBAL_BATCH_SIZE_SET="${GLOBAL_BATCH_SIZE+x}"
_ROLLOUT_BATCH_SIZE_SET="${ROLLOUT_BATCH_SIZE+x}"
_ROLLOUT_N_SET="${ROLLOUT_N+x}"
_MICRO_BATCH_SIZE_UPDATE_SET="${MICRO_BATCH_SIZE_UPDATE+x}"

: "${LR:=1.0e-6}"
: "${OPTIM_STRATEGY:=adamw_bf16}" # halves optimizer state; switch to adamw if unstable
: "${LR_WARMUP_RATIO:=0.0}"
: "${ROLLOUT_N:=4}"               # GRPO group size; >=4 for stable advantage std
: "${TOTAL_EPOCHS:=1}"
: "${ROLLOUT_BATCH_SIZE:=8}"
: "${VAL_BATCH_SIZE:=1}"
# Trajectory rollout expands each task into a VARIABLE step-row count; the actor
# update's data.split(global_batch_size_per_device) needs equal division, and
# global_batch_size_per_device = GLOBAL_BATCH_SIZE*ROLLOUT_N/N_GPUS. With
# GLOBAL_BATCH_SIZE=1 that is ROLLOUT_N/N_GPUS and rows are a multiple of ROLLOUT_N,
# so it always divides. GLOBAL_BATCH_SIZE>1 crashes ("only support equal split").
: "${GLOBAL_BATCH_SIZE:=1}"
: "${MICRO_BATCH_SIZE_UPDATE:=1}"
: "${SAVE_FREQ:=50}"
_SKIP_FINAL_SAVE_SET="${SKIP_FINAL_SAVE+x}"
: "${VAL_FREQ:=10}"
: "${VAL_GENERATIONS:=4}"
: "${VAL_AFTER_TRAIN:=true}"
: "${ROLLOUT_JSON_STEPS:=[1,10,50,100]}"
: "${LOGGER:=[\"console\",\"wandb\"]}"
: "${VLLM_SLEEP_MODE:=true}"
: "${VLLM_LOAD_FORMAT:=dummy}"
: "${VLLM_ENFORCE_EAGER:=true}"
: "${VAL_ONLY:=false}"
if [[ -z "${EXPERIMENT_NAME:-}" ]]; then
  EXPERIMENT_NAME="${BENCHMARK}_grpo_fullft_$(date +%Y%m%d_%H%M%S)"
fi

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  [[ "${N_GPUS}" -ge 2 ]] && export CUDA_VISIBLE_DEVICES=0,1 || export CUDA_VISIBLE_DEVICES=0
fi

_TORCH_NGPU="$("${PYTHON_BIN}" -c "import torch; print(torch.cuda.device_count())" 2>/dev/null || echo 0)"
if [[ "${_TORCH_NGPU}" =~ ^[0-9]+$ ]] && [[ "${_TORCH_NGPU}" -ge 1 ]] && [[ "${_TORCH_NGPU}" -lt "${_NGPU}" ]]; then
  _NGPU="${_TORCH_NGPU}"
fi
if [[ "${_TORCH_NGPU}" =~ ^[0-9]+$ ]] && [[ "${_TORCH_NGPU}" -lt "${N_GPUS}" ]]; then
  echo "ERROR: N_GPUS=${N_GPUS} but torch sees ${_TORCH_NGPU} (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES})" >&2
  nvidia-smi -L >&2 || true
  echo "Recreate container with: docker run --gpus all ..." >&2
  exit 1
fi

# Full fine-tuning: LORA_RANK=0 (no adapters). exclude_modules null.
: "${LORA_RANK:=0}"
EXTRA_ARGS=(
  "worker.actor.model.enable_gradient_checkpointing=true"
  "worker.actor.model.lora.rank=${LORA_RANK}"
  "worker.actor.model.lora.exclude_modules=null"
  "worker.actor.model.freeze_vision_tower=true"
  "worker.actor.optim.lr_warmup_ratio=${LR_WARMUP_RATIO}"
  "worker.actor.padding_free=true"
  "worker.actor.dynamic_batching=true"
  "worker.actor.use_torch_compile=false"
  "worker.actor.fsdp.use_orig_params=false"
  "worker.actor.fsdp.torch_dtype=bf16"
  "worker.actor.fsdp.mp_param_dtype=bf16"
  "worker.actor.fsdp.mp_reduce_dtype=fp32"
  "worker.ref.fsdp.torch_dtype=bf16"
)

if [[ "${_GPU_VRAM_GB}" -ge 70 ]]; then
  # --- FAST profile: any GPU(s) with >=70GB VRAM each (e.g. 1x A100/H100 80GB,
  #     or 2x RTX PRO 6000 Blackwell 97GB). A full-FT 3B-VL model + optimizer fit
  #     on-GPU with room for vLLM, so NO CPU offload (offload makes AdamW CPU-bound
  #     and ~10-20x slower). FSDP still shards across multiple GPUs.
  : "${ENABLE_KL:=${ENABLE_KL:-1}}"
  # 0.50 OOMed on long traj steps during compute_log_probs (~10GiB short);
  # leave a bit more headroom for FSDP actor/ref while vLLM sleeps/shares VRAM.
  : "${GPU_MEM_UTIL:=${GPU_MEM_UTIL:-0.40}}"
  EXTRA_ARGS+=(
    "worker.actor.fsdp.enable_full_shard=true"
    "worker.actor.fsdp.enable_cpu_offload=false"
    "worker.actor.offload.offload_params=false"
    "worker.actor.offload.offload_optimizer=false"
    "worker.ref.fsdp.enable_cpu_offload=false"
    "worker.ref.offload.offload_params=false"
    "worker.ref.offload.offload_optimizer=false"
    "worker.rollout.enforce_eager=${VLLM_ENFORCE_EAGER}"
  )
  _PROFILE="FAST(>=70GB/GPU, no-offload)"
else
  # --- SLOW profile: 2x24GB (this host) — full param + optimizer CPU offload ---
  # Optimizer state (~18-36GB) lives in CPU RAM; AdamW step is CPU-bound.
  : "${ENABLE_KL:=${ENABLE_KL:-1}}"
  : "${GPU_MEM_UTIL:=${GPU_MEM_UTIL:-0.30}}"  # leave VRAM for full-precision actor during update
  : "${SLOW_FSDP_CPU_OFFLOAD:=true}"
  : "${SLOW_PARAM_OFFLOAD:=true}"
  : "${SLOW_OPTIMIZER_OFFLOAD:=true}"
  : "${SLOW_REF_CPU_OFFLOAD:=${SLOW_FSDP_CPU_OFFLOAD}}"
  : "${SLOW_REF_PARAM_OFFLOAD:=${SLOW_PARAM_OFFLOAD}}"
  : "${SLOW_REF_OPTIMIZER_OFFLOAD:=${SLOW_OPTIMIZER_OFFLOAD}}"
  EXTRA_ARGS+=(
    "worker.actor.fsdp.enable_full_shard=true"
    "worker.actor.fsdp.enable_cpu_offload=${SLOW_FSDP_CPU_OFFLOAD}"
    "worker.actor.offload.offload_params=${SLOW_PARAM_OFFLOAD}"
    "worker.actor.offload.offload_optimizer=${SLOW_OPTIMIZER_OFFLOAD}"
    "worker.ref.fsdp.enable_full_shard=true"
    "worker.ref.fsdp.enable_cpu_offload=${SLOW_REF_CPU_OFFLOAD}"
    "worker.ref.offload.offload_params=${SLOW_REF_PARAM_OFFLOAD}"
    "worker.ref.offload.offload_optimizer=${SLOW_REF_OPTIMIZER_OFFLOAD}"
    "worker.rollout.enforce_eager=${VLLM_ENFORCE_EAGER}"
  )
  export RAY_memory_usage_threshold="${RAY_memory_usage_threshold:-0.98}"
  _PROFILE="SLOW(2x24GB-full-offload)"
fi

[[ "${TP_SIZE}" == "${N_GPUS}" ]] || { echo "ERROR: TP_SIZE must equal N_GPUS" >&2; exit 1; }

: "${SKIP_FINAL_SAVE:=false}"

# EasyR1 forbids FSDP CPU offload when gradient accumulation is enabled.  The
# worker multiplies actor.global_batch_size by rollout.n internally, so the
# no-accumulation micro-batch is (global_batch_size * rollout.n) / dp_world.
if [[ "${_PROFILE}" == SLOW* && -z "${_MICRO_BATCH_SIZE_UPDATE_SET}" ]]; then
  _EFFECTIVE_GLOBAL_BATCH=$((GLOBAL_BATCH_SIZE * ROLLOUT_N))
  if (( _EFFECTIVE_GLOBAL_BATCH % N_GPUS != 0 )); then
    echo "ERROR: GLOBAL_BATCH_SIZE*ROLLOUT_N must be divisible by N_GPUS when CPU offload is enabled." >&2
    echo "       got GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE}, ROLLOUT_N=${ROLLOUT_N}, N_GPUS=${N_GPUS}" >&2
    exit 1
  fi
  MICRO_BATCH_SIZE_UPDATE=$((_EFFECTIVE_GLOBAL_BATCH / N_GPUS))
fi

command -v ray >/dev/null 2>&1 && ray stop --force >/dev/null 2>&1 || true

echo "=== hardware ==="
echo "RAM: ${_HOST_MEM_GB} GiB | GPUs (nvidia-smi): ${_NGPU} | torch: ${_TORCH_NGPU}"
echo "GPU: ${_GPU_NAME} ~${_GPU_VRAM_GB} GiB VRAM"
echo "=== training (FULL-FT) ==="
echo "profile=${_PROFILE} N_GPUS=${N_GPUS} TP=${TP_SIZE} KL=${ENABLE_KL} LoRA=${LORA_RANK}(0=full) vllm_mem=${GPU_MEM_UTIL} vllm_sleep=${VLLM_SLEEP_MODE} vllm_load=${VLLM_LOAD_FORMAT} vllm_eager=${VLLM_ENFORCE_EAGER} CUDA=${CUDA_VISIBLE_DEVICES}"
echo "TOKENS max_model_len=${MAX_MODEL_LEN} max_batched_tokens=${MAX_BATCHED_TOKENS} alloc=${PYTORCH_CUDA_ALLOC_CONF}"
echo "DATA_TOKENS max_prompt=${MAX_PROMPT_LENGTH} max_response=${MAX_RESPONSE_LENGTH}"
echo "BENCHMARK=${BENCHMARK} CONFIG=${CONFIG_PATH} REWARD=${REWARD_FN}"
echo "DATA train=${TRAIN_FILES:-<yaml>} val=${VAL_FILES:-<yaml>}"
echo "BATCH rollout_bs=${ROLLOUT_BATCH_SIZE} val_bs=${VAL_BATCH_SIZE} global_bs=${GLOBAL_BATCH_SIZE} rollout_n=${ROLLOUT_N} micro_update=${MICRO_BATCH_SIZE_UPDATE} epochs=${TOTAL_EPOCHS}"
echo "MODEL=${MODEL_PATH}"

[[ -n "${MAX_STEPS:-}" ]] && EXTRA_ARGS+=("trainer.max_steps=${MAX_STEPS}")

if ! "${PYTHON_BIN}" -c "import lxml.etree" 2>/dev/null; then
  echo "[trajectory_grpo_fullft] installing lxml..."
  "${PYTHON_BIN}" -m pip install -q -r "${REPO_ROOT}/requirements-framework.txt"
fi

echo "[trajectory_grpo_fullft] launching trainer (logs may pause during Ray/vLLM init)..."
CLI_ARGS=(
    "config=${CONFIG_PATH}"
    "data.dataset_kwargs.data_path=${DATASET_DATA_PATH}"
    "worker.actor.model.model_path=${MODEL_PATH}"
    "worker.actor.global_batch_size=${GLOBAL_BATCH_SIZE}"
    "worker.actor.micro_batch_size_per_device_for_update=${MICRO_BATCH_SIZE_UPDATE}"
    "worker.actor.optim.lr=${LR}"
    "worker.actor.optim.strategy=${OPTIM_STRATEGY}"
    "worker.rollout.n=${ROLLOUT_N}"
    "worker.rollout.tensor_parallel_size=${TP_SIZE}"
    "worker.rollout.gpu_memory_utilization=${GPU_MEM_UTIL}"
    "worker.rollout.enable_sleep_mode=${VLLM_SLEEP_MODE}"
    "worker.rollout.load_format=${VLLM_LOAD_FORMAT}"
    "worker.rollout.limit_images=${LIMIT_IMAGES}"
    "worker.rollout.max_model_len=${MAX_MODEL_LEN}"
    "worker.rollout.max_num_batched_tokens=${MAX_BATCHED_TOKENS}"
    "data.max_prompt_length=${MAX_PROMPT_LENGTH}"
    "data.max_response_length=${MAX_RESPONSE_LENGTH}"
    "worker.reward.reward_function=${REWARD_FN}"
    "algorithm.disable_kl=$([[ "${ENABLE_KL}" == 1 ]] && echo false || echo true)"
    "algorithm.use_kl_loss=$([[ "${ENABLE_KL}" == 1 ]] && echo true || echo false)"
    "trainer.experiment_name=${EXPERIMENT_NAME}"
    "trainer.logger=${LOGGER}"
    "trainer.n_gpus_per_node=${N_GPUS}"
    "trainer.total_epochs=${TOTAL_EPOCHS}"
    "trainer.save_freq=${SAVE_FREQ}"
    "trainer.skip_final_save=${SKIP_FINAL_SAVE}"
    "trainer.val_freq=${VAL_FREQ}"
    "trainer.val_generations_to_log=${VAL_GENERATIONS}"
    "trainer.val_after_train=${VAL_AFTER_TRAIN}"
    "trainer.val_only=${VAL_ONLY}"
    "trainer.rollout_trajectory_json_steps=${ROLLOUT_JSON_STEPS}"
)
if [[ "${BENCHMARK}" == "mind2web" ]]; then
  CLI_ARGS+=(
    "data.dataset_kwargs.score_file=${SCORE_FILE}"
    "data.dataset_kwargs.previous_action_source=${PREVIOUS_ACTION_SOURCE:-gold}"
  )
fi
if [[ "${BENCHMARK}" == "challenger" ]]; then
  CLI_ARGS+=("data.dataset_kwargs.underlying=${CHALLENGER_UNDERLYING}")
  [[ -n "${PHAT_FILE:-}" ]] && CLI_ARGS+=("data.dataset_kwargs.phat_file=${PHAT_FILE}")
  [[ -n "${CHALLENGER_VAL_MODE:-}" ]] && CLI_ARGS+=("data.dataset_kwargs.val_mode=${CHALLENGER_VAL_MODE}")
  [[ "${CHALLENGER_UNDERLYING}" == "mind2web" ]] && CLI_ARGS+=("data.dataset_kwargs.score_file=${SCORE_FILE}")
  [[ -n "${SAVINGS_WEIGHT:-}" ]] && CLI_ARGS+=("worker.reward.reward_function_kwargs.savings_weight=${SAVINGS_WEIGHT}")
fi
# REWARD_DENSE=off|point|full recomposes 'overall' in the grounding rewards
#. Grounding benchmarks only: mind2web/challenger/unified
# compute_score take no 'dense' kwarg.
if [[ -n "${REWARD_DENSE:-}" ]]; then
  case "${BENCHMARK}" in
    screenspot_pro|omniact|android_control)
      # quoted: bare off/on is parsed as a YAML boolean by the config CLI
      CLI_ARGS+=("worker.reward.reward_function_kwargs.dense=\"${REWARD_DENSE}\"") ;;
  esac
fi
[[ -n "${HF_SPLIT:-}" ]] && CLI_ARGS+=("data.dataset_kwargs.hf_split=${HF_SPLIT}")
[[ -n "${DATASET_OFFSET:-}" ]] && CLI_ARGS+=("data.dataset_kwargs.example_offset=${DATASET_OFFSET}")
[[ -n "${BUDGET_LEVEL:-}" ]] && CLI_ARGS+=("data.dataset_kwargs.budget_level=${BUDGET_LEVEL}")
[[ -n "${BUDGET_FILE:-}" ]] && CLI_ARGS+=("data.dataset_kwargs.budget_file=${BUDGET_FILE}")
[[ -n "${BUDGET_DEFAULT:-}" ]] && CLI_ARGS+=("data.dataset_kwargs.budget_default=${BUDGET_DEFAULT}")
[[ -n "${VAL_ROLLOUT_N:-}" ]] && CLI_ARGS+=("worker.rollout.val_override_config.n=${VAL_ROLLOUT_N}")
[[ -n "${VAL_TEMPERATURE:-}" ]] && CLI_ARGS+=("worker.rollout.val_override_config.temperature=${VAL_TEMPERATURE}")
[[ -n "${VAL_TOP_P:-}" ]] && CLI_ARGS+=("worker.rollout.val_override_config.top_p=${VAL_TOP_P}")
[[ -n "${VAL_DUMP_DIR:-}" ]] && CLI_ARGS+=("trainer.val_trajectory_dump_dir=${VAL_DUMP_DIR}")
[[ -n "${DATASET_MAX_EXAMPLES:-}" ]] && CLI_ARGS+=("data.dataset_kwargs.max_examples=${DATASET_MAX_EXAMPLES}")
# Resume training from / evaluate a saved checkpoint dir (.../global_step_N). verl
# loads the actor (full weights or LoRA adapter) from here. Used by eval_trajectory.sh.
[[ -n "${LOAD_CHECKPOINT_PATH:-}" ]] && CLI_ARGS+=("trainer.load_checkpoint_path=${LOAD_CHECKPOINT_PATH}")
# Optional overrides (default: use yaml train_files / val_files)
[[ -n "${TRAIN_FILES:-}" ]] && CLI_ARGS+=("data.train_files=${TRAIN_FILES}")
[[ -n "${VAL_FILES:-}" ]] && CLI_ARGS+=("data.val_files=${VAL_FILES}")
[[ -n "${ROLLOUT_BATCH_SIZE:-}" ]] && CLI_ARGS+=("data.rollout_batch_size=${ROLLOUT_BATCH_SIZE}")
[[ -n "${VAL_BATCH_SIZE:-}" ]] && CLI_ARGS+=("data.val_batch_size=${VAL_BATCH_SIZE}")

exec "${PYTHON_BIN}" -u -m verl.trainer.main "${CLI_ARGS[@]}" "${EXTRA_ARGS[@]}"
