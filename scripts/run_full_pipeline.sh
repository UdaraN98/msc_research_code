#!/usr/bin/env bash
# Full multi-seed pipeline: Stage-1 retrain + reconciliation study per seed.
#
# All seeds use the SAME config (15 epochs) so multi-seed spread measures seed
# variance and nothing else.  Seed 42 is re-run at 15 epochs even though a
# 30-epoch run exists, because mixing epoch counts would confound the two — and
# the comparison doubles as the control on whether dropping epochs was safe.
set -uo pipefail
cd "$(dirname "$0")/.."

CFG=configs/exp_G_phasefix.yaml
LOG=/tmp/pipeline.log
: > "$LOG"

# Wait for any in-flight study to finish so runs never contend for the GPU.
while pgrep -f "run_reconciliation_study" >/dev/null; do sleep 30; done
echo "$(date '+%F %T')  PIPELINE START" | tee -a "$LOG"

for SEED in 42 1 7; do
  ART="artifacts/G15_seed${SEED}"
  echo "$(date '+%F %T')  === seed ${SEED}: Stage-1 ===" | tee -a "$LOG"
  if uv run python scripts/train_stage1.py \
        --config "$CFG" --artifacts-dir "$ART" --seed "$SEED" \
        --include-aggregates --aggregate-oversample 25 >>"$LOG" 2>&1; then
    echo "$(date '+%F %T')  seed ${SEED}: Stage-1 OK" | tee -a "$LOG"
  else
    echo "$(date '+%F %T')  seed ${SEED}: Stage-1 FAILED — skipping study" | tee -a "$LOG"
    continue
  fi

  echo "$(date '+%F %T')  === seed ${SEED}: study ===" | tee -a "$LOG"
  if uv run python scripts/run_reconciliation_study.py \
        --seed "$SEED" --config "$CFG" \
        --weights "${ART}/mamba_global_weights.pt" \
        --artifacts-dir artifacts/G15_study >>"$LOG" 2>&1; then
    echo "$(date '+%F %T')  seed ${SEED}: study OK" | tee -a "$LOG"
  else
    echo "$(date '+%F %T')  seed ${SEED}: study FAILED" | tee -a "$LOG"
  fi
done

echo "$(date '+%F %T')  PIPELINE COMPLETE" | tee -a "$LOG"
