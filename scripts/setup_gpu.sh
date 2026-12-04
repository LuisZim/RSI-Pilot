#!/usr/bin/env bash
# One-time setup on a fresh rented GPU box (Ubuntu + CUDA image, e.g. RunPod/Lambda "PyTorch").
# Run from the repo root:  bash scripts/setup_gpu.sh
set -euo pipefail

nvidia-smi

if ! command -v uv >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

uv venv --python 3.11
# shellcheck disable=SC1091
source .venv/bin/activate
uv pip install -e ".[gpu,dev]"

python -c "import torch; assert torch.cuda.is_available(); print('CUDA OK:', torch.cuda.get_device_name(0))"
python -m pytest -q

if [ ! -f .env ]; then
    cp .env.example .env
    echo
    echo "Created .env: fill in ANTHROPIC_API_KEY and HF_TOKEN, then run the smoke test:"
else
    echo
    echo "Setup done. Next, the smoke test:"
fi
echo "  source .venv/bin/activate && python -m rsi_pilot.loop --config configs/smoke.yaml"
