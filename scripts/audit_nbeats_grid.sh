#!/usr/bin/env bash
# N-BEATS loss / scaler / training-budget grid for the baseline audit
# (artifacts/audit/BASELINE_AUDIT.md).  CPU only.  Usage:
#   [ONLY="tag1 tag2"] scripts/audit_nbeats_grid.sh [DEPT|ALL] [SEED]
# Outputs: artifacts/audit/nbeats_<DEPT>_<tag>[_s<seed>]/results.csv and a log each.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-/Users/udaranilupul/Desktop/Research/Research_implementations/.venv/bin/python}
D=${1:-FOODS_1}
SEED=${2:-42}
DEPT_ARG=(--dept "$D"); [ "$D" = ALL ] && DEPT_ARG=()
SUF=""; [ "$SEED" != 42 ] && SUF="_s$SEED"

ONLY=${ONLY:-}   # e.g. ONLY="mse_es mse_std_es" to run a subset of tags

run() {
  local tag=$1; shift
  if [ -n "$ONLY" ] && [[ " $ONLY " != *" $tag "* ]]; then return; fi
  local log=artifacts/audit/nb_${D}_${tag}${SUF}.log
  "$PY" scripts/rerun_baseline.py --model nbeats "${DEPT_ARG[@]}" --seed "$SEED" \
      --tag "${tag}${SUF}" --set "$@" > "$log" 2>&1
  echo "$tag ${SUF} $(tail -1 "$log" | cut -c1-160)"
}

run june         models.nbeats.max_steps=15
run mae_1000     models.nbeats.max_steps=1000
run mse_15       models.nbeats.max_steps=15   models.nbeats.loss=mse
run mse_1000     models.nbeats.max_steps=1000 models.nbeats.loss=mse
run mse_es       models.nbeats.max_steps=3000 models.nbeats.loss=mse \
                 models.nbeats.early_stop_patience_steps=5 models.nbeats.val_check_steps=50
run mse_std_1000 models.nbeats.max_steps=1000 models.nbeats.loss=mse models.nbeats.scaler_type=standard
run mse_id_1000  models.nbeats.max_steps=1000 models.nbeats.loss=mse models.nbeats.scaler_type=identity
run mae_id_1000  models.nbeats.max_steps=1000 models.nbeats.scaler_type=identity
run mse_std_es   models.nbeats.max_steps=3000 models.nbeats.loss=mse models.nbeats.scaler_type=standard \
                 models.nbeats.early_stop_patience_steps=5 models.nbeats.val_check_steps=50
