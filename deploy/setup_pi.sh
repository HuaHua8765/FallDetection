#!/usr/bin/env bash
# One-time setup on KNEO Pi (Arch Linux ARM).
# IMPORTANT: NEVER run `pacman -Syu` on KNEO Pi — vendor repos are pinned for KL730 drivers & kp.
#
# Usage (inside ~/kneo-fall-guard on KNEO Pi):
#   bash deploy/setup_pi.sh
set -euo pipefail

cd "$(dirname "$0")/.."
APP_DIR="$(pwd)"

say()  { printf '\n\033[1;36m== %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33m!! %s\033[0m\n' "$*"; }

say "System info"
uname -m
. /etc/os-release 2>/dev/null && echo "${PRETTY_NAME:-Linux}" || true
python3 --version
hostname -I 2>/dev/null | awk '{print "LAN IP(s):", $0}' || true

say "Python virtual environment (preserving system OpenCV, NumPy & Kneron PLUS kp)"
PY="$APP_DIR/.venv/bin/python"
[[ -x "$PY" ]] || python3 -m venv --system-site-packages .venv

# Install only packages missing from system site-packages so prebuilt cv2/numpy/kp stay untouched
MISSING=()
for pair in "cv2:opencv-python>=4.8,<5" "numpy:numpy>=1.24" "yaml:PyYAML>=6.0" "requests:requests>=2.31"; do
  mod="${pair%%:*}"
  pkg="${pair#*:}"
  if ! "$PY" -c "import $mod" 2>/dev/null; then
    MISSING+=("$pkg")
  fi
done
if (( ${#MISSING[@]} > 0 )); then
  echo "Installing missing pure/runtime packages: ${MISSING[*]}"
  "$PY" -m pip install -q "${MISSING[@]}"
else
  echo "All required Python packages already available."
fi

"$PY" -c "import cv2, numpy, requests, yaml; print('OpenCV', cv2.__version__, '| numpy', numpy.__version__)"
if "$PY" -c "import kp; print('Kneron PLUS kp: OK')" 2>/dev/null; then
  true
else
  warn "Kneron PLUS (kp) not importable; use --backend cut_onnx or check system Python packages"
fi

say "Config & secrets"
[[ -f config.yaml ]] || { cp config.example.yaml config.yaml; warn "Created config.yaml from config.example.yaml"; }
[[ -f .env ]] || { cp .env.example .env; chmod 600 .env; warn "Created .env from .env.example — edit LINE credentials"; }
chmod 600 .env
grep -q '^LINE_CHANNEL_ACCESS_TOKEN=.\+' .env || warn "LINE_CHANNEL_ACCESS_TOKEN is empty in .env"
grep -q '^LINE_TO=.\+' .env || warn "LINE_TO is empty in .env"

say "Model & firmware check"
FW_PATH=$("$PY" -c "import yaml; print(yaml.safe_load(open('config.yaml'))['detector']['firmware_path'])" 2>/dev/null || echo "models/kp_firmware.tar")
NEF_PATH=$("$PY" -c "import yaml; print(yaml.safe_load(open('config.yaml'))['detector']['nef_path'])" 2>/dev/null || echo "models/pose_730.nef")
[[ -f "$FW_PATH" ]] && echo "Firmware ($FW_PATH): OK" || warn "Missing firmware: $FW_PATH"
[[ -f "$NEF_PATH" ]] && echo "NEF model ($NEF_PATH): OK" || warn "Missing NEF model: $NEF_PATH (can test with --backend cut_onnx first)"

say "Done"
echo "Dry run : $PY -m fall_guard --dry-run --stream 8080"
echo "Live run: $PY -m fall_guard --stream 8080"
