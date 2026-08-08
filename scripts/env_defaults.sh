# Shared path defaults for framework scripts.
# Source from bash:  source "$(dirname "$0")/env_defaults.sh"
#
# Override any variable before sourcing, or export MODEL_PATH=... before running scripts.

_ENV_DEFAULTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_ENV_DEFAULTS_REPO_ROOT="$(cd "${_ENV_DEFAULTS_DIR}/.." && pwd)"

# Scripts launch EasyR1 from `EasyR1/`, so these defaults are intentionally
# repo-relative from that working directory. Export absolute paths to override.
: "${DATA_ROOT:=../data}"
: "${MODEL_ROOT:=../models}"
: "${MODEL_PATH:=${MODEL_ROOT}/Qwen/Qwen2.5-VL-3B-Instruct}"
: "${MIND2WEB_ROOT:=${DATA_ROOT}/Mind2Web}"
: "${MIND2WEB_DATA:=${MIND2WEB_ROOT}/data}"
: "${SCORE_FILE:=${MIND2WEB_ROOT}/src/scores_all_data.pkl}"
: "${ANDROID_CONTROL_DATA:=${DATA_ROOT}/AndroidControl}"
: "${OMNIACT_DATA:=${DATA_ROOT}/omniact}"
: "${SCREENSPOT_PRO_DATA:=${DATA_ROOT}/ScreenSpot-Pro}"
: "${VAL_FILE:=${MIND2WEB_DATA}/test_task/test_task_0.json}"
# RAY_TMPDIR must be SHORT: Ray creates AF_UNIX sockets under
# <RAY_TMPDIR>/session_*/sockets/<name>, and the kernel caps that path at ~107
# chars. A repo-relative default under a deep home path overflows it and makes
# the raylet time out at startup, so use a short /tmp dir.
: "${RAY_TMPDIR:=/tmp/ray_${USER:-rl}}"

# Keep Hugging Face / datasets cache and temporary files off the container root
# filesystem, which is often much smaller than the mounted data disk.
: "${TMPDIR:=${RAY_TMPDIR}/tmp}"
: "${HF_HOME:=${_ENV_DEFAULTS_REPO_ROOT}/outputs/hf_home}"
: "${HF_DATASETS_CACHE:=${HF_HOME}/datasets}"
: "${HF_HUB_CACHE:=${HF_HOME}/hub}"

# vLLM/flashinfer JIT-compile CUDA kernels at runtime and need a host compiler
# with gcc >= 9 (torch 2.8 headers reject older). The system gcc here is 8.5, so
# point torch's cpp_extension at the gcc 12 from the isolated fa-build env. torch
# passes os.getenv("CC") as nvcc's -ccbin. Only matters when a kernel isn't already
# cached under ~/.cache/flashinfer; harmless otherwise. := keeps any user override.
_FA_BUILD="${HOME}/miniconda3/envs/fa-build"
if [[ -x "${_FA_BUILD}/bin/x86_64-conda-linux-gnu-gcc" ]]; then
  : "${CC:=${_FA_BUILD}/bin/x86_64-conda-linux-gnu-gcc}"
  : "${CXX:=${_FA_BUILD}/bin/x86_64-conda-linux-gnu-g++}"
  export CC CXX
fi

# Optional: export TRAIN_FILES / VAL_FILES to override yaml (e.g. train/*.json).
