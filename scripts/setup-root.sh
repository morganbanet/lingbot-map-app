#!/usr/bin/env bash
# One-time system setup inside the Ubuntu-24.04 WSL distro. Run as root:
#   wsl -d Ubuntu-24.04 -u root -- bash /mnt/c/.../scripts/setup-root.sh
#
# Installs AMD's ROCm 7.2.1 runtime libraries (about 5 GB to download, 18 GB on
# disk) and librocdxg, the bridge between ROCm and the Windows Radeon driver.
set -euo pipefail

ROCM_VERSION="${ROCM_VERSION:-7.2.1}"
ROCDXG_VERSION="${ROCDXG_VERSION:-1.2.0}"
ROCDXG_DEB="rocdxg-roct_${ROCDXG_VERSION}_amd64.deb"
ROCDXG_URL="https://github.com/ROCm/librocdxg/releases/download/v${ROCDXG_VERSION}/${ROCDXG_DEB}"

export DEBIAN_FRONTEND=noninteractive
apt-get update -y
apt-get install -y --no-install-recommends \
    python3 python3-venv python3-pip git wget ca-certificates gnupg libgomp1

# Unprivileged account that owns and runs the worker.
if ! id mapper >/dev/null 2>&1; then
    useradd --create-home --shell /bin/bash mapper
fi
if ! grep -q '^default=mapper' /etc/wsl.conf 2>/dev/null; then
    printf '\n[user]\ndefault=mapper\n' >> /etc/wsl.conf
fi

# AMD's apt repository for ROCm.
mkdir -p /etc/apt/keyrings
wget -q -O - https://repo.radeon.com/rocm/rocm.gpg.key \
    | gpg --dearmor --yes -o /etc/apt/keyrings/rocm.gpg
echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/rocm.gpg] https://repo.radeon.com/rocm/apt/${ROCM_VERSION} noble main" \
    > /etc/apt/sources.list.d/rocm.list
printf 'Package: *\nPin: release o=repo.radeon.com\nPin-Priority: 600\n' \
    > /etc/apt/preferences.d/rocm-pin-600
apt-get update -y

# ROCm must own /opt/rocm (a symlink to /opt/rocm-<version>) before librocdxg
# installs into it, so drop a librocdxg that was installed first.
if dpkg -s rocdxg-roct >/dev/null 2>&1 && [ ! -L /opt/rocm ]; then
    dpkg -r rocdxg-roct
    rm -rf /opt/rocm
fi

# The libraries AMD's PyTorch wheel links against (it does not bundle them).
apt-get install -y --no-install-recommends rocm-ml-libraries roctracer

if ! dpkg -s rocdxg-roct >/dev/null 2>&1; then
    tmp="$(mktemp -d)"
    wget -q -O "${tmp}/${ROCDXG_DEB}" "${ROCDXG_URL}"
    dpkg -i "${tmp}/${ROCDXG_DEB}" || apt-get install -y -f
    rm -rf "${tmp}"
fi

echo "--- /opt/rocm"
ls -ld /opt/rocm /opt/rocm-* 2>/dev/null || true
ls -l /opt/rocm/lib/librocdxg.so* 2>/dev/null || true
echo "setup-root: done"
