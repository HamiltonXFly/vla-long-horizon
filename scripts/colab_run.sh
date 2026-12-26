#!/usr/bin/env bash
# Run the control experiments on a Colab GPU runtime.
#
# Usage: bash scripts/colab_run.sh DRIVE_DIR N_EPISODES SEED [SEED ...]
# Results are copied to DRIVE_DIR every 5 minutes and restored from there, so after a
# disconnect the same command continues with the first unfinished condition.
set -euo pipefail
cd "$(dirname "$0")/.."

DRIVE="$1"; N_EP="$2"; shift 2
VENV="${VENV:-/content/venv}"
[ -d "$(dirname "$DRIVE")" ] || { echo "Google Drive is not mounted: $DRIVE"; exit 1; }
mkdir -p "$DRIVE" outputs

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
export MUJOCO_GL=egl
python -c 'from libero.libero import get_assets_path; get_assets_path()' < /dev/null

save() { rsync -a --no-perms --no-owner --no-group --exclude='*.mp4' outputs/ "$DRIVE/"; }
rsync -a "$DRIVE/" outputs/
( while sleep 300; do save || true; done ) &
SAVER=$!
trap 'kill $SAVER 2>/dev/null; save' EXIT

for SEED in "$@"; do
  bash scripts/run_controls.sh "$SEED" "$N_EP"
  save
done
