#!/usr/bin/env bash
# Run ON THE POD once after sync_up.sh:
#   cd /workspace/Research_implementations && bash scripts/cloud/bootstrap.sh
# Installs uv + Python 3.13, recreates .venv from uv.lock, checks CUDA, runs
# the test suite and a 1-epoch smoke run.  Safe to re-run.
set -euo pipefail
cd /workspace/Research_implementations
command -v tmux >/dev/null && command -v rsync >/dev/null || \
  (apt-get update -qq && apt-get install -y -qq tmux rsync git >/dev/null)
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv python install 3.13
uv sync --frozen
.venv/bin/python - <<'PY'
import torch
assert torch.cuda.is_available(), 'CUDA not available: wrong torch wheel or no GPU'
print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0))
PY
git config --global --add safe.directory "$PWD"
git status --short | head -5; echo "HEAD $(git rev-parse --short HEAD)"
.venv/bin/python -m pytest tests -q -x 2>&1 | tail -2
# short smoke run on CUDA, outside every study root
OMP_NUM_THREADS=4 M5_DEVICE=cuda .venv/bin/python scripts/train_stage1.py --model mlp_global \
  --config configs/stride_s5_cov.yaml --origin O1 --seed 42 \
  --artifacts-dir /tmp/smoke_mlp 2>&1 | grep -E "WRMSSE|PHASE|Error|Traceback" || true
echo "BOOTSTRAP OK — now: tmux new -s queue 'bash scripts/cloud/queue.sh'"
