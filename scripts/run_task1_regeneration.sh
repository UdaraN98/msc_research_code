#!/usr/bin/env bash
# Task 1 item 3: regenerate the Part I ablation for seeds 42, 1, 7 from a
# cleared cache in a single code state.
#
# Writes to artifacts/regen/ rather than artifacts/, so the original June
# forecasts survive for the before/after comparison the brief asks for.
# Uses configs/default.yaml deliberately: this reproduces the ORIGINAL
# experiment (stride 7, no covariates) under one commit -- it is not the
# corrected model.
set -uo pipefail
cd "$(dirname "$0")/.."

LOG=/tmp/task1_regen.log
: > "$LOG"

if [ -n "$(git status --porcelain)" ]; then
  echo "REFUSING: working tree is dirty; manifests would record a -dirty SHA" | tee -a "$LOG"
  exit 1
fi
SHA=$(git rev-parse HEAD)
echo "$(date '+%F %T')  TASK1 REGEN START  sha=$SHA" | tee -a "$LOG"

for SEED in 42 1 7; do
  echo "$(date '+%F %T')  === seed ${SEED} ===" | tee -a "$LOG"
  if uv run python scripts/run_mamba_ablation.py \
        --seed "$SEED" --force --config configs/task1_regen.yaml \
        --artifacts-dir artifacts/regen >>"$LOG" 2>&1; then
    echo "$(date '+%F %T')  seed ${SEED}: OK" | tee -a "$LOG"
  else
    echo "$(date '+%F %T')  seed ${SEED}: FAILED (rc=$?)" | tee -a "$LOG"
  fi
done

echo "$(date '+%F %T')  TASK1 REGEN COMPLETE" | tee -a "$LOG"
