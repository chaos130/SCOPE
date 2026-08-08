#!/bin/bash
# Verify benchmark data schemas in repo-relative data directories.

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

"${PYTHON_BIN}" benchmarks/mind2web/download_mind2web.py --verify-only "${MIND2WEB_OUT}"
"${PYTHON_BIN}" benchmarks/android_control/download_android_control.py --verify-only "${ANDROID_CONTROL_OUT}"
"${PYTHON_BIN}" benchmarks/omniact/download_omniact.py --verify-only "${OMNIACT_OUT}"
"${PYTHON_BIN}" benchmarks/screenspot_pro/download_screenspot_pro.py --verify-only "${SCREENSPOT_PRO_OUT}"
