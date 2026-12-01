#!/usr/bin/env bash
# One-time worker setup inside the Ubuntu-24.04 WSL distro. Run as the mapper user:
#   wsl -d Ubuntu-24.04 -u mapper -- bash /mnt/c/.../scripts/setup-worker.sh
set -euo pipefail

HOME_DIR="${HOME}/phone-mapper"
VENV="${HOME_DIR}/venv"
UPSTREAM="${HOME_DIR}/lingbot-map-v2"
UPSTREAM_COMMIT="${UPSTREAM_COMMIT:-}"
WHEELS="https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2.1"
TORCH_WHL="${WHEELS}/torch-2.9.1%2Brocm7.2.1.lw.gitff65f5bc-cp312-cp312-linux_x86_64.whl"
# torch pins AMD's own triton build, which only exists on repo.radeon.com.
TRITON_WHL="${WHEELS}/triton-3.5.1%2Brocm7.2.1.gita272dfa8-cp312-cp312-linux_x86_64.whl"

mkdir -p "${HOME_DIR}"
if [ ! -d "${VENV}" ]; then
    python3 -m venv "${VENV}"
fi
# shellcheck disable=SC1091
source "${VENV}/bin/activate"
pip install --quiet --upgrade pip wheel

if ! python -c "import torch" 2>/dev/null; then
    pip install "${TORCH_WHL}" "${TRITON_WHL}"
fi
pip install --quiet numpy pillow opencv-python-headless einops websockets \
    huggingface_hub pytest

if [ ! -d "${UPSTREAM}/.git" ]; then
    git clone --quiet https://github.com/Robbyant/lingbot-map-v2.git "${UPSTREAM}"
fi
if [ -n "${UPSTREAM_COMMIT}" ]; then
    git -C "${UPSTREAM}" checkout --quiet "${UPSTREAM_COMMIT}"
fi
# --no-deps keeps the NVIDIA-only flashinfer-python package out of the environment.
pip install --quiet --no-deps -e "${UPSTREAM}"

# Model weights (4.6 GB); upstream's script verifies their SHA-256.
CHECKPOINT="${HOME_DIR}/checkpoints/base-streaming"
if [ ! -f "${CHECKPOINT}/model_weights.pt" ]; then
    python "${UPSTREAM}/download_model.py" --source hf --output "${CHECKPOINT}"
fi

echo "--- upstream commit"
git -C "${UPSTREAM}" log -1 --format='%H %cd'
echo "--- python packages"
pip list 2>/dev/null | grep -i -E '^(torch|numpy|opencv|einops|websockets|lingbot)'
echo "setup-worker: done"
