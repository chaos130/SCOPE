#!/bin/bash
# Download benchmark data into repo-relative data directories.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
: "${PYTHON_BIN:=python3}"
[[ -x "${PYTHON_BIN}" ]] || PYTHON_BIN="$(command -v python3)"

cd "${REPO_ROOT}"

: "${MIND2WEB_OUT:=data/Mind2Web}"
: "${ANDROID_CONTROL_OUT:=data/AndroidControl}"
: "${OMNIACT_OUT:=data/omniact}"
: "${SCREENSPOT_PRO_OUT:=data/ScreenSpot-Pro}"
: "${ANDROID_CONTROL_ROUTE:=hf}"
: "${SCREENSPOT_PRO_ROUTE:=hf}"

"${PYTHON_BIN}" benchmarks/mind2web/download_mind2web.py --out "${MIND2WEB_OUT}"
"${PYTHON_BIN}" benchmarks/android_control/download_android_control.py --route "${ANDROID_CONTROL_ROUTE}" --out "${ANDROID_CONTROL_OUT}"
"${PYTHON_BIN}" benchmarks/omniact/download_omniact.py --out-dir "${OMNIACT_OUT}"
"${PYTHON_BIN}" benchmarks/screenspot_pro/download_screenspot_pro.py --route "${SCREENSPOT_PRO_ROUTE}" --out "${SCREENSPOT_PRO_OUT}"

bash scripts/verify_all_benchmarks.sh
