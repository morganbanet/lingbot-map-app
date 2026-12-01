#!/usr/bin/env bash
# Start the worker inside WSL. Extra arguments go to worker/server.py, e.g.
#   wsl -d Ubuntu-24.04 -u mapper -- bash /mnt/c/.../scripts/run-worker.sh --mock
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ROCm on WSL: route GPU calls through librocdxg to the Windows Radeon driver.
export HSA_ENABLE_DXG_DETECTION=1
export LD_LIBRARY_PATH="/opt/rocm/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
# Compiled GPU kernels are cached here, so only the first run pays for them.
export MIOPEN_USER_DB_PATH="${HOME}/phone-mapper/cache/miopen"
export MIOPEN_CUSTOM_CACHE_DIR="${HOME}/phone-mapper/cache/miopen"
mkdir -p "${MIOPEN_USER_DB_PATH}"

# shellcheck disable=SC1091
source "${HOME}/phone-mapper/venv/bin/activate"
cd "${HERE}/../worker"
exec python "${PHONE_MAPPER_ENTRY:-server.py}" "$@"
