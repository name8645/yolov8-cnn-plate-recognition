#!/usr/bin/env bash
# ============================================================
#  One-click runner for plate_system (Git Bash / macOS / Linux)
#    ./run.sh                                  recognize ../src/Car.jpg
#    ./run.sh ../src/plateData300/images/green_138.jpg
#    ./run.sh ../src/plateData300/test/yellow   (a directory works too)
#  First run trains both models automatically if weights are missing.
# ============================================================
set -euo pipefail

cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8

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

echo "[2/3] Checking weights ..."
if [ ! -f weights/color_net.pth ]; then
    echo "      color_net.pth missing, training color classifier ..."
    "$PY" train_color.py
fi
if [ ! -f weights/char_net.pth ]; then
    echo "      char_net.pth missing, training character recognizer ..."
    "$PY" train_char.py
fi
echo "      weights ready"

echo "[3/3] Running pipeline ..."
if [ $# -eq 0 ]; then
    "$PY" run.py
else
    "$PY" run.py --image "$@"
fi
