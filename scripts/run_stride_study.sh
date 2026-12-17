#!/usr/bin/env bash
# Stride study: Stage-1 direct multi-step models over stride cells.
#   batch A: Mamba, 2x2  stride {7, 5}  x  known-future covariates {off, on}
#   batch B: + MODEL in {s4_global, lstm_global, mlp_global}, and cells
#            s8_* (P+1), s14_* (g=7, half the windows), s{5,7}_cov_cm
#            (count-matched via train.max_windows)
# over rolling origins x seeds, ONE INTERPRETER PER RUN (see
# run_task1_regeneration.sh for why: shared-process state silently corrupted
# `erm` and NaN'd four other variants in the first regeneration).
#
# Every cell uses configs/stride_<cell>.yaml: held-out val + early stopping,
# 10-epoch cap, bottom series only (no synthetic aggregates).
#
# Order is seed -> origin -> cell, so a complete seed-42 slice (all cells, all
# origins) exists after the first ~quarter of the run and is analysable early.
#
# Usage
#   ./scripts/run_stride_study.sh                           # O1 O2 x 42 1 7 x 4 cells
#   RESUME=1 ./scripts/run_stride_study.sh                  # skip completed runs
#   ORIGINS=O3 CELLS="s7_nocov s5_cov" ./scripts/run_stride_study.sh   # Day-10 unseal
#   MODEL=lstm_global CELLS="s7_cov s5_cov" ./scripts/run_stride_study.sh  # batch B
#   MODEL=lstm_global CELLS="s7r_nocov s7r_cov s7u_nocov s7u_cov" \
#       ./scripts/run_stride_study.sh                   # remedy comparison
#   MODEL=mlp_global CELLS="s1_nocov s1_cov" ./scripts/run_stride_study.sh
#       (stride 1: fast families only, 7x the windows of s7)
#
# MODEL (batch B) picks the network family passed to train_stage1.py --model:
# mamba_global (default) | s4_global | lstm_global | mlp_global | patchtst_global
# (transformer family).  Output root:
#   mamba_global : ${ART}/${O}/${C}/seed_${SEED}          (unchanged: batch A
#                  and RESUME depend on this exact layout)
#   any other    : ${ART}/${MODEL}/${O}/${C}/seed_${SEED}
# The lock and the default LOG live in that root, so a batch for one model
# never blocks, or truncates the log of, a batch for another model.
#
# DATASET picks the data set: m5 (default; everything above is unchanged) or
# electricity (hourly UCI load, P = 24, scripts/train_electricity.py, configs
# configs/elec_stride_<cell>.yaml, default cells s{24,12,8,25,23}_{nocov,cov}).
# Electricity output root, for EVERY model including Mamba:
#   ${ART}/electricity/${MODEL}/${O}/${C}/seed_${SEED}
# so it can never collide with an M5 tree.  EXTRA="--n-series N" sets the
# client count (train_electricity.py default: 100).
#   DATASET=electricity MODEL=lstm_global ./scripts/run_stride_study.sh
# MLP, LSTM and S4 run all 10 default electricity cells.  Mamba (the costliest
# family) runs only s24 vs s25, with and without covariates:
#   DATASET=electricity MODEL=mamba_global \
#       CELLS="s24_nocov s24_cov s25_nocov s25_cov" ./scripts/run_stride_study.sh
# Each electricity run trains once and forecasts from all 24 hours of the test
# day (issue-hour evaluation, scripts/train_electricity.py); test days are the
# Tuesdays 2014-11-18 / 11-25 / 12-02 (O1 / O2 / O3).
#
# DATASET=nn5: NN5 daily ATM withdrawals (P = 7), scripts/train_nn5.py, configs
# configs/nn5_stride_<cell>.yaml, default cells s{7,5,8,14}_{nocov,cov}, output
# ${ART}/nn5/${MODEL}/${O}/${C}/seed_${SEED} for every model.  Each run issues
# 28-day forecasts from all 7 days of the test week (Mondays 1997-11-03 /
# 1998-01-19 / 1998-02-23 for O1 / O2 / O3).  Needs data/raw/nn5 (Zenodo
# 4656117).  M5_DEVICE=cpu keeps a batch off the GPU (m5_baselines/device.py).
#
# The final origin O3 is sealed until the freeze: it is NOT in the default
# ORIGINS, and running it requires UNSEAL_O3=1.
#
# ── Frozen code ─────────────────────────────────────────────────────────────
# The batch runs for days while development continues in this tree. Manifests
# record git_sha() at write time, so running from the live tree would stamp
# every run after the first edit "-dirty" (and RESUME would stop matching).
# Each batch therefore runs from a detached worktree at the launch SHA
# (.worktrees/<sha>), with the ignored features.parquet symlinked in and the
# main .venv's interpreter. Outputs go to absolute paths under this tree.
#
# The runner itself also re-executes from the worktree copy, and its whole body
# is a function, so bash has parsed everything before running anything. Bash
# reads scripts incrementally: editing a running runner made a validation run
# re-execute its `rm -rf` of a finished run and then die on a syntax error.
set -uo pipefail

main() {
ART=${ART:-artifacts/stride}
ORIGINS=${ORIGINS:-O1 O2}
SEEDS=${SEEDS:-42 1 7}
DATASET=${DATASET:-m5}
# Per-dataset entry script, config prefix, default cells and the summary key
# the progress line reports.
case "$DATASET" in
  m5)          ENTRY=scripts/train_stage1.py;      CFG_PREFIX=stride_;      METRIC=wrmsse
               DEFAULT_CELLS="s7_nocov s7_cov s5_nocov s5_cov" ;;
  electricity) ENTRY=scripts/train_electricity.py; CFG_PREFIX=elec_stride_; METRIC=mean_rmsse
               DEFAULT_CELLS="s24_nocov s24_cov s12_nocov s12_cov s8_nocov s8_cov s25_nocov s25_cov s23_nocov s23_cov" ;;
  # NN5 daily ATM withdrawals (P = 7, H = 28, 7 issue days per test week):
  # every family runs all 8 cells; output ${ART}/nn5/${MODEL}/...
  nn5)         ENTRY=scripts/train_nn5.py;         CFG_PREFIX=nn5_stride_;  METRIC=mean_rmsse
               DEFAULT_CELLS="s7_nocov s7_cov s5_nocov s5_cov s8_nocov s8_cov s14_nocov s14_cov" ;;
  *) echo "REFUSING: unknown DATASET=${DATASET} (m5|electricity|nn5)" >&2; exit 1 ;;
esac
CELLS=${CELLS:-$DEFAULT_CELLS}
MODEL=${MODEL:-mamba_global}
RESUME=${RESUME:-0}
STORE=${STORE:-}          # M5 only: another store, e.g. TX_1 (scripts/prepare_store.py)
EXTRA=${EXTRA:-}          # smoke tests only, e.g. EXTRA="--n-series 100 --epochs 2"

if [ -z "${STRIDE_FROZEN:-}" ]; then
  # ── launcher: runs in the live tree, then hands over to the frozen copy ──
  cd "$(dirname "$0")/.."
  local MAIN; MAIN=$(pwd)
  case "$ART" in /*) ;; *) ART="${MAIN}/${ART}" ;; esac
  case "$MODEL" in
    mamba_global) ROOT="$ART" ;;
    s4_global|lstm_global|mlp_global|patchtst_global) ROOT="${ART}/${MODEL}" ;;
    *) echo "REFUSING: unknown MODEL=${MODEL} (mamba_global|s4_global|lstm_global|mlp_global|patchtst_global)" >&2
       exit 1 ;;
  esac
  # Electricity: its own subtree for every model (the M5 layout above is untouched).
  [ "$DATASET" = electricity ] && ROOT="${ART}/electricity/${MODEL}"
  [ "$DATASET" = nn5 ] && ROOT="${ART}/nn5/${MODEL}"
  if [ -n "$STORE" ]; then
    [ "$DATASET" = m5 ] || { echo "REFUSING: STORE is for DATASET=m5 only" >&2; exit 1; }
    [ -f "data/processed/stores/${STORE}/features.parquet" ] || {
      echo "REFUSING: no data for ${STORE}; run scripts/prepare_store.py ${STORE}" >&2; exit 1; }
    ROOT="${ART}/stores/${STORE}/${MODEL}"
    EXTRA="--store ${STORE} ${EXTRA}"
  fi
  LOG=${LOG:-${ROOT}/stride_study.log}
  case "$LOG" in /*) ;; *) LOG="${MAIN}/${LOG}" ;; esac
  mkdir -p "$ROOT"
  say(){ echo "$(date '+%F %T')  $*" | tee -a "$LOG"; }

  if [ -n "$(git status --porcelain)" ]; then
    say "REFUSING: working tree is dirty; manifests would record a -dirty SHA"; exit 1
  fi
  case " $ORIGINS " in
    *" O3 "*) if [ "${UNSEAL_O3:-0}" != 1 ]; then
                say "REFUSING: O3 is the sealed final origin; set UNSEAL_O3=1 at the freeze"; exit 1
              fi ;;
  esac
  for c in $CELLS; do
    [ -f "configs/${CFG_PREFIX}${c}.yaml" ] || { say "REFUSING: no configs/${CFG_PREFIX}${c}.yaml"; exit 1; }
  done
  if [ "$DATASET" = electricity ] && [ ! -e "data/raw/electricity" ]; then
    say "REFUSING: data/raw/electricity is missing (see m5_baselines/data/electricity.py)"; exit 1
  fi
  if [ "$DATASET" = nn5 ] && [ ! -e "data/raw/nn5" ]; then
    say "REFUSING: data/raw/nn5 is missing (see m5_baselines/data/nn5.py)"; exit 1
  fi

  local SHA WT; SHA=$(git rev-parse HEAD); WT="${MAIN}/.worktrees/${SHA:0:12}"
  if [ ! -d "$WT" ]; then
    git worktree add --detach "$WT" "$SHA" >/dev/null 2>&1 \
      || { say "REFUSING: could not create worktree $WT"; exit 1; }
  fi
  ln -sf "${MAIN}/data/processed/features.parquet" "${WT}/data/processed/features.parquet"
  # Other M5 stores (git-ignored as a whole).
  [ -n "$STORE" ] && ln -sfn "${MAIN}/data/processed/stores" "${WT}/data/processed/stores"
  # Electricity raw data (git-ignored).  -n: replace an existing link to the
  # directory instead of creating a link inside it.  The hourly parquet cache
  # is rebuilt inside the worktree by its first run.
  if [ "$DATASET" = electricity ]; then
    ln -sfn "${MAIN}/data/raw/electricity" "${WT}/data/raw/electricity"
  fi
  [ "$DATASET" = nn5 ] && ln -sfn "${MAIN}/data/raw/nn5" "${WT}/data/raw/nn5"
  # One batch per output tree. mkdir is atomic; the frozen runner removes the
  # lock on exit.  A stale lock (crash) is removed by hand after checking.
  if ! mkdir "${ROOT}/.lock" 2>/dev/null; then
    say "REFUSING: ${ROOT}/.lock exists — another batch is running into ${ROOT}"; exit 1
  fi
  # Truncate only now: a refused launch must not wipe a running batch's log.
  [ "$RESUME" = 1 ] || : > "$LOG"
  STRIDE_FROZEN=1 MAIN="$MAIN" SHA="$SHA" WT="$WT" ART="$ART" LOG="$LOG" \
    ORIGINS="$ORIGINS" SEEDS="$SEEDS" CELLS="$CELLS" RESUME="$RESUME" EXTRA="$EXTRA" \
    MODEL="$MODEL" ROOT="$ROOT" DATASET="$DATASET" \
    exec bash "${WT}/scripts/run_stride_study.sh"
fi

# ── frozen runner: executing the worktree copy at $SHA ──────────────────────
say(){ echo "$(date '+%F %T')  $*" | tee -a "$LOG"; }
trap 'rmdir "${ROOT}/.lock" 2>/dev/null' EXIT
cd "$WT"
if [ "$(git rev-parse HEAD)" != "$SHA" ] || [ -n "$(git status --porcelain)" ]; then
  say "REFUSING: frozen worktree $WT is not a clean checkout of $SHA"; exit 1
fi
local PY="${MAIN}/.venv/bin/python"
say "STRIDE STUDY START  dataset=${DATASET}  model=${MODEL}  sha=${SHA}  worktree=${WT}  root=${ROOT}  extra=[${EXTRA}]  origins=[${ORIGINS}]  seeds=[${SEEDS}]  cells=[${CELLS}]  resume=${RESUME}"

local n_ok=0 n_fail=0 n_skip=0 SEED O C dir tag t0 rc el w
for SEED in $SEEDS; do
  for O in $ORIGINS; do
    for C in $CELLS; do
      dir="${ROOT}/${O}/${C}/seed_${SEED}"
      tag="seed ${SEED}  ${O}  ${C}"
      if [ "$RESUME" = 1 ] && [ -f "${dir}/stage1_summary.json" ]; then
        # Only reuse a run made from this exact commit.
        if grep -q "\"git_sha\": \"${SHA}\"" "${dir}/stage1_summary.json"; then
          say "  ${tag}: done, skipping"; n_skip=$((n_skip+1)); continue
        fi
        say "  ${tag}: summary is from another commit, re-running"
      fi
      rm -rf "$dir"; mkdir -p "$dir"
      t0=$SECONDS
      "$PY" -u "$ENTRY" \
          --model "$MODEL" --config "configs/${CFG_PREFIX}${C}.yaml" --origin "$O" --seed "$SEED" \
          --artifacts-dir "$dir" $EXTRA >>"${dir}/run.log" 2>&1
      rc=$?
      el=$((SECONDS - t0))
      if [ $rc -eq 0 ] && [ -f "${dir}/stage1_summary.json" ]; then
        w=$("$PY" -c "import json,sys;d=json.load(open(sys.argv[1]));print(d.get(sys.argv[2]),'best_epoch',d.get('best_epoch'),'shift',d.get('best_shift'))" "${dir}/stage1_summary.json" "$METRIC")
        say "  ${tag}: OK (${el}s)  ${METRIC} ${w}"
        n_ok=$((n_ok+1))
      else
        say "  ${tag}: FAILED rc=${rc} (${el}s) — see ${dir}/run.log"
        n_fail=$((n_fail+1))
      fi
    done
  done
done

say "STRIDE STUDY COMPLETE  ok=${n_ok}  failed=${n_fail}  skipped=${n_skip}"
[ "$n_fail" -eq 0 ]
}

main "$@"
