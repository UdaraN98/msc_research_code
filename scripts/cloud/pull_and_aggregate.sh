#!/usr/bin/env bash
# Pull the pod's results to this Mac and rebuild every CUDA results table.
#   scripts/cloud/pull_and_aggregate.sh [ssh-host=runpod] [port=22029]
# Results:  artifacts/stride_cuda/          (raw runs, git-ignored)
# Tables:   artifacts/stride_study_cuda/*.md (kept apart from the Mac/MPS tables)
# Safe to run while the queue is still going: unfinished runs have no
# stage1_summary.json yet and are simply not counted.
set -uo pipefail
HOST=${1:-runpod}; PORT=${2:-22029}
cd "$(dirname "$0")/../.."
scripts/cloud/sync_down.sh "$HOST" "$PORT" | tail -2
OUT=artifacts/stride_study_cuda; mkdir -p "$OUT"
PY=.venv/bin/python; export M5_DEVICE=cpu
echo '== M5 (all families, paired effects, vs baselines)'
$PY scripts/aggregate_stride_study.py --root artifacts/stride_cuda --out "$OUT" 2>&1 | tail -3
for D in electricity nn5; do
  if [ -d "artifacts/stride_cuda/$D" ]; then
    echo "== $D"
    $PY scripts/aggregate_electricity_stride.py --dataset "$D" \
      --root "artifacts/stride_cuda/$D" --out "$OUT/${D}_stride.md" 2>&1 | tail -3
  fi
done
echo '== seed dispersion'
$PY scripts/covariate_dispersion.py --stride-root artifacts/stride_cuda \
  --out "$OUT/covariate_dispersion.md" | head -12
echo "tables in $OUT/"
