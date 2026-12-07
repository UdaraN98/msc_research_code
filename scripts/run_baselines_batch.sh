#!/usr/bin/env bash
# Batch C: the four baselines on the rolling origins, with seeds, so the paper
# can compare them with the stride-study Mamba runs at the same origins.
#
#   MODELS   lightgbm clustered_lstm ets_mint nbeats   (default: all four)
#   ORIGINS  O1 O2                                     (dev; O3 sealed, below)
#   SEEDS    42 1 7
#
# ONE INTERPRETER PER (model, origin, seed) run: scripts/rerun_baseline.py
# (see run_task1_regeneration.sh for why: shared-process state silently
# corrupted runs in the first regeneration).  Every run is CPU only: N-BEATS
# with accelerator=cpu, the clustered LSTM with models.clustered_lstm.device=cpu,
# LightGBM and ETS never touch torch.  So batch C can share the machine with a
# GPU (MPS) batch.
#
# ETS+MinT is deterministic (no training randomness), so it runs ONCE per
# origin, under the FIRST seed of SEEDS (seed_42 by default); its summary.json
# says "deterministic": true and scripts/aggregate_stride_study.py pairs it
# with every Mamba seed.
#
# Corrected baseline settings (artifacts/audit/BASELINE_AUDIT.md):
#   ets_mint       models.ets_mint.reconciliation=mint_wls n_jobs=6
#   nbeats         loss=mse scaler_type=robust max_steps=3000
#                  early_stop_patience_steps=5 val_check_steps=50
#   lightgbm       configs/default.yaml (Kaggle M5 parameters), seed = run seed
#   clustered_lstm configs/default.yaml (15 epochs), device=cpu, context = train+val
#
# Output, one directory per run:
#   ${ART}/<model>/<origin>/seed_<s>/   (ART default artifacts/baselines)
#     <model>_forecasts.csv, <model>_per_series_rmsse.csv (+ manifests),
#     results.csv, run.log, and summary.json, written LAST (model, origin, seed,
#     git_sha, wrmsse, per_level, runtime_s, ...).
#
# Order is seed -> origin -> model, so a complete seed-42 slice (every model,
# every origin, ETS included) exists after the first third of the run.
#
# Usage
#   ./scripts/run_baselines_batch.sh                              # O1 O2 x 42 1 7 x 4 models
#   RESUME=1 ./scripts/run_baselines_batch.sh                     # skip completed runs
#   MODELS="lightgbm ets_mint" SEEDS=42 ./scripts/run_baselines_batch.sh
#   ORIGINS=O3 UNSEAL_O3=1 ./scripts/run_baselines_batch.sh       # at the freeze
#   ART=/tmp/bc EXTRA="--dept HOBBIES_2" ./scripts/run_baselines_batch.sh   # smoke test
#
# EXTRA is appended to every rerun_baseline.py call (smoke tests only, e.g.
# EXTRA="--dept HOBBIES_2 --set models.clustered_lstm.epochs=1").  A --set in
# EXTRA adds to the per-model settings above and wins on a clash.
#
# The final origin O3 is sealed until the freeze: it is NOT in the default
# ORIGINS, and running it requires UNSEAL_O3=1.
#
# ── Frozen code ─────────────────────────────────────────────────────────────
# Same design as scripts/run_stride_study.sh: the batch runs from a detached
# worktree at the launch SHA (.worktrees/<sha>, features.parquet symlinked in,
# the main .venv's interpreter), so manifests and summaries carry a clean SHA
# while development continues here.  The runner re-executes from the worktree
# copy, and its whole body is a function, so bash has parsed everything before
# running anything (bash reads scripts incrementally; editing a running runner
# once made it re-execute an `rm -rf` of a finished run).  One batch per output
# tree (mkdir lock); a refused launch never truncates a running batch's log.
set -uo pipefail

# Per-model --set overrides (the audit's corrected settings).
model_sets() {
  case "$1" in
    ets_mint)       echo "models.ets_mint.reconciliation=mint_wls models.ets_mint.n_jobs=6" ;;
    nbeats)         echo "models.nbeats.loss=mse models.nbeats.scaler_type=robust models.nbeats.max_steps=3000 models.nbeats.early_stop_patience_steps=5 models.nbeats.val_check_steps=50" ;;
    clustered_lstm) echo "models.clustered_lstm.device=cpu" ;;
    lightgbm)       echo "" ;;
  esac
}

main() {
ART=${ART:-artifacts/baselines}
MODELS=${MODELS:-lightgbm clustered_lstm ets_mint nbeats}
ORIGINS=${ORIGINS:-O1 O2}
SEEDS=${SEEDS:-42 1 7}
RESUME=${RESUME:-0}
EXTRA=${EXTRA:-}          # smoke tests only, e.g. EXTRA="--dept HOBBIES_2"
ENTRY=scripts/rerun_baseline.py

if [ -z "${BASELINES_FROZEN:-}" ]; then
  # ── launcher: runs in the live tree, then hands over to the frozen copy ──
  cd "$(dirname "$0")/.."
  local MAIN; MAIN=$(pwd)
  case "$ART" in /*) ;; *) ART="${MAIN}/${ART}" ;; esac
  ROOT="$ART"
  LOG=${LOG:-${ROOT}/baselines_batch.log}
  case "$LOG" in /*) ;; *) LOG="${MAIN}/${LOG}" ;; esac
  mkdir -p "$ROOT"
  say(){ echo "$(date '+%F %T')  $*" | tee -a "$LOG"; }

  if [ -n "$(git status --porcelain)" ]; then
    say "REFUSING: working tree is dirty; manifests would record a -dirty SHA"; exit 1
  fi
  local m o
  for m in $MODELS; do
    case "$m" in
      lightgbm|clustered_lstm|ets_mint|nbeats) ;;
      *) say "REFUSING: unknown model ${m} (lightgbm|clustered_lstm|ets_mint|nbeats)"; exit 1 ;;
    esac
  done
  for o in $ORIGINS; do
    case "$o" in
      O1|O2) ;;
      O3) if [ "${UNSEAL_O3:-0}" != 1 ]; then
            say "REFUSING: O3 is the sealed final origin; set UNSEAL_O3=1 at the freeze"; exit 1
          fi ;;
      *) say "REFUSING: unknown origin ${o} (O1|O2|O3)"; exit 1 ;;
    esac
  done
  [ -n "$SEEDS" ] || { say "REFUSING: SEEDS is empty"; exit 1; }
  if [ ! -e "data/processed/features.parquet" ]; then
    say "REFUSING: data/processed/features.parquet is missing"; exit 1
  fi

  local SHA WT; SHA=$(git rev-parse HEAD); WT="${MAIN}/.worktrees/${SHA:0:12}"
  if [ ! -d "$WT" ]; then
    git worktree add --detach "$WT" "$SHA" >/dev/null 2>&1 \
      || { say "REFUSING: could not create worktree $WT"; exit 1; }
  fi
  ln -sf "${MAIN}/data/processed/features.parquet" "${WT}/data/processed/features.parquet"
  # One batch per output tree. mkdir is atomic; the frozen runner removes the
  # lock on exit.  A stale lock (crash) is removed by hand after checking.
  if ! mkdir "${ROOT}/.lock" 2>/dev/null; then
    say "REFUSING: ${ROOT}/.lock exists — another batch is running into ${ROOT}"; exit 1
  fi
  # Truncate only now: a refused launch must not wipe a running batch's log.
  [ "$RESUME" = 1 ] || : > "$LOG"
  BASELINES_FROZEN=1 MAIN="$MAIN" SHA="$SHA" WT="$WT" ART="$ART" LOG="$LOG" \
    MODELS="$MODELS" ORIGINS="$ORIGINS" SEEDS="$SEEDS" RESUME="$RESUME" EXTRA="$EXTRA" \
    ROOT="$ROOT" \
    exec bash "${WT}/scripts/run_baselines_batch.sh"
fi

# ── frozen runner: executing the worktree copy at $SHA ──────────────────────
say(){ echo "$(date '+%F %T')  $*" | tee -a "$LOG"; }
trap 'rmdir "${ROOT}/.lock" 2>/dev/null' EXIT
cd "$WT"
if [ "$(git rev-parse HEAD)" != "$SHA" ] || [ -n "$(git status --porcelain)" ]; then
  say "REFUSING: frozen worktree $WT is not a clean checkout of $SHA"; exit 1
fi
local PY="${MAIN}/.venv/bin/python"
local FIRST_SEED; FIRST_SEED=${SEEDS%% *}
say "BASELINES BATCH START  sha=${SHA}  worktree=${WT}  root=${ROOT}  extra=[${EXTRA}]  models=[${MODELS}]  origins=[${ORIGINS}]  seeds=[${SEEDS}]  resume=${RESUME}"

local n_ok=0 n_fail=0 n_skip=0 SEED O M dir tag t0 rc el w sets
for SEED in $SEEDS; do
  for O in $ORIGINS; do
    for M in $MODELS; do
      # Deterministic: once per origin, under the first seed.
      if [ "$M" = ets_mint ] && [ "$SEED" != "$FIRST_SEED" ]; then
        continue
      fi
      dir="${ROOT}/${M}/${O}/seed_${SEED}"
      tag="seed ${SEED}  ${O}  ${M}"
      if [ "$RESUME" = 1 ] && [ -f "${dir}/summary.json" ]; then
        # Only reuse a run made from this exact commit.
        if grep -q "\"git_sha\": \"${SHA}\"" "${dir}/summary.json"; then
          say "  ${tag}: done, skipping"; n_skip=$((n_skip+1)); continue
        fi
        say "  ${tag}: summary is from another commit, re-running"
      fi
      rm -rf "$dir"; mkdir -p "$dir"
      sets=$(model_sets "$M")
      t0=$SECONDS
      # shellcheck disable=SC2086  # word splitting of sets / EXTRA is intended
      "$PY" -u "$ENTRY" --model "$M" --origin "$O" --seed "$SEED" --out "$dir" \
          ${sets:+--set $sets} $EXTRA >>"${dir}/run.log" 2>&1
      rc=$?
      el=$((SECONDS - t0))
      if [ $rc -eq 0 ] && [ -f "${dir}/summary.json" ]; then
        w=$("$PY" -c "import json,sys;d=json.load(open(sys.argv[1]));print(d.get('wrmsse'),'runtime_s',d.get('runtime_s'))" "${dir}/summary.json")
        say "  ${tag}: OK (${el}s)  wrmsse ${w}"
        n_ok=$((n_ok+1))
      else
        say "  ${tag}: FAILED rc=${rc} (${el}s) — see ${dir}/run.log"
        n_fail=$((n_fail+1))
      fi
    done
  done
done

say "BASELINES BATCH COMPLETE  ok=${n_ok}  failed=${n_fail}  skipped=${n_skip}"
[ "$n_fail" -eq 0 ]
}

main "$@"
