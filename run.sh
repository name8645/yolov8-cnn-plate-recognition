#!/usr/bin/env bash
# ============================================================
#  One-click runner for bash users (Git Bash / WSL / macOS / Linux)
#    ./run.sh                     recognize demo image
#    ./run.sh data/scenes         recognize a directory
#    ./run.sh data/scenes --debug recognize + dump debug crops
#    ./run.sh --doctor            environment / data / weights check
# ============================================================
set -euo pipefail

cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8

# ---------- 1. locate interpreter ----------
PY=""
for cand in "${PYTHON:-}" "D:/Anaconda3/python.exe" "python3" "python"; do
    [ -n "$cand" ] || continue
    if command -v "$cand" >/dev/null 2>&1 || [ -x "$cand" ]; then
        PY="$cand"
        break
    fi
done
if [ -z "$PY" ]; then
    echo "[ERROR] Python not found. Install Python 3.10+ or set PYTHON=/path/to/python" >&2
    exit 1
fi
echo "[1/3] Python: $PY"
"$PY" -c "import sys; print('      version', sys.version.split()[0])"

# ---------- 2. dependencies ----------
echo "[2/3] Checking dependencies ..."
if "$PY" -c "import torch, torchvision, cv2, numpy, PIL" >/dev/null 2>&1; then
    echo "      core packages present"
else
    echo "      missing packages, installing from requirements.txt ..."
    "$PY" -m pip install -r requirements.txt
fi
"$PY" -c "import ultralytics" >/dev/null 2>&1 \
    && echo "      ultralytics present (YOLO detection on)" \
    || echo "      ultralytics missing (detection falls back to HSV)"

# ---------- 3. run ----------
if [ "${1:-}" = "--doctor" ]; then
    echo "[3/3] doctor"
    exec "$PY" cli.py doctor
fi

TARGET="${1:-data/demo/Car.jpg}"
shift || true
echo "[3/3] recognize: $TARGET"
"$PY" cli.py recognize --image "$TARGET" "$@"

echo
echo "============================================================"
echo " Done. Debug crops (with --debug) go to runs/debug"
echo "============================================================"
