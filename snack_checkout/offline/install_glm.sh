#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BASE_PYTHON="${GLM_PYTHON:-/data/anaconda3/envs/glm/bin/python}"
ENV_DIR="$ROOT/.venv-glm"
if [ ! -x "$BASE_PYTHON" ]; then
    echo "Base Python not found: $BASE_PYTHON" >&2
    exit 1
fi
if [ ! -x "$ENV_DIR/bin/python" ]; then
    "$BASE_PYTHON" -m venv --system-site-packages "$ENV_DIR"
fi
"$ENV_DIR/bin/python" -m pip install --no-index --no-deps --find-links "$ROOT/offline/wheels" \
  'ultralytics==8.3.228' 'ultralytics-thop==2.2.5' 'polars==1.36.1' 'polars-runtime-32==1.36.1'
"$ENV_DIR/bin/python" -c 'import torch, torchvision, cv2, ultralytics, polars; print("torch", torch.__version__, "CUDA", torch.version.cuda, "available", torch.cuda.is_available(), "ultralytics", ultralytics.__version__); assert torch.cuda.is_available()'
