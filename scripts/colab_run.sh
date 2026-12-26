#!/usr/bin/env bash
# Run the control experiments on a Colab GPU runtime.
#
# Usage: bash scripts/colab_run.sh DRIVE_DIR N_EPISODES SEED [SEED ...]
# Results are copied to DRIVE_DIR every 5 minutes and restored from there, so after a
# disconnect the same command continues with the unfinished conditions.
# DRIVE_DIR="" keeps them in outputs/ only. JOBS sets the number of parallel runs.
set -euo pipefail
cd "$(dirname "$0")/.."

DRIVE="$1"; N_EP="$2"; shift 2
VENV="${VENV:-/content/venv}"
[ -z "$DRIVE" ] || [ -d "$(dirname "$DRIVE")" ] || { echo "Google Drive is not mounted: $DRIVE"; exit 1; }
mkdir -p ${DRIVE:+"$DRIVE"} outputs

if [ ! -f "$VENV/.ready" ]; then
  apt-get -qq update
  apt-get -qq install -y libegl1 libopengl0 libgl1 ffmpeg cmake rsync > /dev/null
  command -v uv > /dev/null || pip install -q uv
  uv venv --python 3.12 "$VENV"
  VIRTUAL_ENV="$VENV" uv pip install -q setuptools
  VIRTUAL_ENV="$VENV" uv pip install -q -r requirements-controls.txt
  touch "$VENV/.ready"
fi
# Without this file libEGL does not find the NVIDIA driver and renders on the CPU.
VENDOR=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
[ -f "$VENDOR" ] || { mkdir -p "$(dirname "$VENDOR")"; echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}' > "$VENDOR"; }

source "$VENV/bin/activate"
export MUJOCO_GL=egl LD_LIBRARY_PATH="/usr/lib64-nvidia${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=4
python -c 'from libero.libero import get_assets_path; get_assets_path()' < /dev/null

save() { [ -z "$DRIVE" ] || rsync -a --no-perms --no-owner --no-group --exclude='*.mp4' outputs/ "$DRIVE/"; }
[ -z "$DRIVE" ] || rsync -a "$DRIVE/" outputs/
( while sleep 300; do save || true; done ) &
SAVER=$!
trap 'kill $SAVER 2>/dev/null; save' EXIT

# One job per seed and condition; baselines first. An L4 has room for two at a time.
CONDITIONS="baseline in out reset10 mid10 mid6 mid3 noise noise_vel noise_late stop noise06 noise10"
for SEED in "$@"; do ONLY=none bash scripts/run_controls.sh "$SEED" "$N_EP"; done
for C in $CONDITIONS; do for SEED in "$@"; do echo "$SEED $C"; done; done |
  xargs -P "${JOBS:-2}" -L 1 bash -c 'ONLY="$2" bash scripts/run_controls.sh "$1" "$0"' "$N_EP"
save
for SEED in "$@"; do bash scripts/run_controls.sh "$SEED" "$N_EP" > /dev/null; done
echo "ALL DONE"
