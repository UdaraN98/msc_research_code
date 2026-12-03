#!/usr/bin/env bash
# Task 1 item 3: regenerate the Part I ablation for seeds 42, 1, 7 from a
# cleared cache, in a single code state, with ONE INTERPRETER PER VARIANT.
#
# Writes to artifacts/regen/ rather than artifacts/, so the original June
# forecasts survive for the before/after comparison the brief asks for.
# Uses the original experiment's settings (stride 7, no covariates) via
# configs/task1_regen.yaml: this reproduces the ORIGINAL experiment under one
# commit -- it is not the corrected model.
#
# ── Why one process per variant ──────────────────────────────────────────────
# The first attempt ran all ten variants inside a single interpreter and
# produced entirely-NaN forecasts for every variant from the sixth onward
# (levelwise_wls, sharq_inspired, feat_wrmsse, feat_levelwise); the tenth never
# finished. That was originally read as the Stage-1 budget being too low for
# Stage-2 to stay stable. It is not: on those same 10-epoch weights,
# `wrmsse` and `levelwise_wls` -- algebraically the same objective on this data
# -- both open Stage-2 at 2.08719, and `levelwise_wls` run on its own trains to
# completion without diverging. What differed in the failed run was not the
# weights but everything the five preceding variants left behind in the
# process. Re-seeding per variant (added earlier in Task 1) resets RNG but not
# allocator or library state, so a variant that runs sixth was never running
# under the same conditions as one that runs first.
#
# One interpreter per variant removes the variant-order confound outright,
# which is also what "every row comes from one code state" is supposed to mean.
set -uo pipefail
cd "$(dirname "$0")/.."

ART=${ART:-artifacts/regen}
CONFIG=${CONFIG:-configs/task1_regen.yaml}
SEEDS=${SEEDS:-42 1 7}
LOG=${LOG:-artifacts/task1_regen.log}

# Order is immaterial now that each runs in its own process; kept as the
# published order so the regenerated table lines up row-for-row with Part I.
RAW_VARIANTS="diff_mint_log wrmsse levelwise projection_ols erm levelwise_wls sharq_inspired"
FEAT_VARIANTS="wrmsse levelwise sharq_inspired"

mkdir -p "$(dirname "$LOG")"
: > "$LOG"
say(){ echo "$(date '+%F %T')  $*" | tee -a "$LOG"; }

if [ -n "$(git status --porcelain)" ]; then
  say "REFUSING: working tree is dirty; manifests would record a -dirty SHA"
  exit 1
fi
say "TASK1 REGEN START  sha=$(git rev-parse HEAD)  config=$CONFIG  artifacts=$ART"

step(){  # step <seed> <label> <extra run_mamba_ablation.py args...>
  local seed=$1 label=$2 rc; shift 2
  local t0=$SECONDS
  uv run python -u scripts/run_mamba_ablation.py \
      --seed "$seed" --config "$CONFIG" --artifacts-dir "$ART" "$@" >>"$LOG" 2>&1
  rc=$?
  if [ $rc -eq 0 ]; then
    say "  seed ${seed}  ${label}: OK ($((SECONDS - t0))s)"
  else
    say "  seed ${seed}  ${label}: FAILED rc=${rc} ($((SECONDS - t0))s)"
  fi
  return $rc
}

for SEED in $SEEDS; do
  say "=== seed ${SEED} ==="
  rm -rf "${ART}/seed_${SEED}"        # cleared cache: nothing survives into this run

  if ! step "$SEED" "stage1" --stage1-only; then
    say "  seed ${SEED}: Stage-1 failed; skipping this seed's variants"
    continue
  fi
  for v in $RAW_VARIANTS;  do step "$SEED" "$v"      --only "$v"      || true; done
  for v in $FEAT_VARIANTS; do step "$SEED" "feat:$v" --only "feat:$v" || true; done

  # The scoring pass trains anything it finds missing, and several missing
  # variants would then share one interpreter again -- the condition this whole
  # rewrite exists to remove. Only score once every variant is on disk.
  missing=0
  for v in $RAW_VARIANTS;  do
    [ -f "${ART}/seed_${SEED}/mamba_recon_${v}_forecasts.csv" ]      || { say "  seed ${SEED}: missing mamba_recon_${v}";      missing=$((missing+1)); }
  done
  for v in $FEAT_VARIANTS; do
    [ -f "${ART}/seed_${SEED}/mamba_recon_feat_${v}_forecasts.csv" ] || { say "  seed ${SEED}: missing mamba_recon_feat_${v}"; missing=$((missing+1)); }
  done

  if [ "$missing" -eq 0 ]; then
    step "$SEED" "score" || true      # no --only: accumulate, WRMSSE, DM, write table
  else
    say "  seed ${SEED}: ${missing} variant(s) missing — SKIPPING the scoring pass so it"
    say "  seed ${SEED}: cannot retrain them in one shared process. Re-run the failed"
    say "  seed ${SEED}: variants individually with --only, then re-run this script."
  fi

  uv run python scripts/check_regen_health.py "${ART}/seed_${SEED}" 2>&1 | tee -a "$LOG"
done

say "TASK1 REGEN COMPLETE"
