#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="$ROOT/.venv-linux/bin/python"
if [ ! -x "$PYTHON" ]; then
  echo "Create a Python 3.9 Linux virtual environment at $ROOT/.venv-linux first." >&2
  exit 1
fi
"$PYTHON" -c 'import sys; assert sys.version_info[:2] == (3, 9), "Python 3.9 is required"'
"$PYTHON" -m pip install --no-index --find-links "$ROOT/offline/wheels" \
  'torch==2.6.0+cu124' 'torchvision==0.21.0+cu124' 'ultralytics==8.3.228'
"$PYTHON" -m pip check
"$PYTHON" -c 'import torch, ultralytics; print("torch", torch.__version__, "ultralytics", ultralytics.__version__, "CUDA", torch.cuda.is_available()); assert torch.cuda.is_available(), "CUDA unavailable"'
