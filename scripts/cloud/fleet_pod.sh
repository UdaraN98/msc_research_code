#!/usr/bin/env bash
# Run ON THE POD, after bootstrap.sh, inside tmux:
#   tmux new -s fleet 'bash scripts/cloud/fleet_pod.sh 6 2'
# (6 workers for the fast families, 2 for Mamba.)  Builds the other stores' data
# first (about 20 s each; needs the raw M5 files that sync_up.sh copies).
set -euo pipefail
cd /workspace/Research_implementations
[ -f artifacts/review_runs/CODE_SHA ] || { echo "run scripts/cloud/fleet_sync.sh on the Mac first"; exit 1; }
.venv/bin/python scripts/prepare_store.py CA_2 CA_3 CA_4 TX_1 TX_2 TX_3 WI_1 WI_2 WI_3 2>&1 | grep -E "shape|rror" || true
exec .venv/bin/python scripts/fleet.py work --host pod --workers "${1:-6}" --mamba-workers "${2:-2}"
