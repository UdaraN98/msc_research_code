#!/usr/bin/env bash
# Series-embedding ablation (review of 19 Dec, concern 4; prediction P7 in
# artifacts/stride_study/PRESPEC_REVIEW_EXPERIMENTS.md).  72 runs:
# {mlp, lstm} x {s7, s7r, s5}_emb_{nocov, cov} x {O1, O2} x seeds {42, 1, 7}.
#
#   scripts/run_embedding_ablation.sh [parallel=4]
#
# Runs from a clean worktree of HEAD, so every run is stamped with a commit;
# refuses a dirty tree.  Skips runs that already have a stage1_summary.json, so
# it can be restarted.  Results: artifacts/embedding_ablation/<model>/<origin>/<cell>/seed_<s>/
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
PAR=${1:-4}
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "REFUSING: commit first"; exit 1; }
SHA=$(git rev-parse HEAD)
WT=$ROOT/.worktrees/${SHA:0:12}
[ -d "$WT" ] || git worktree add --detach "$WT" "$SHA"
for rel in data/processed/features.parquet data/processed/S_matrix.npz \
           data/processed/series_ordering.json data/processed/hierarchy_levels.json; do
  [ -e "$WT/$rel" ] || { mkdir -p "$(dirname "$WT/$rel")"; ln -s "$ROOT/$rel" "$WT/$rel"; }
done
OUT=$ROOT/artifacts/embedding_ablation
mkdir -p "$OUT"
jobs() {
  for seed in 42 1 7; do for o in O1 O2; do for m in mlp_global lstm_global; do
    for c in s7r_emb_nocov s5_emb_nocov s7_emb_nocov s7r_emb_cov s5_emb_cov s7_emb_cov; do
      d=$OUT/$m/$o/$c/seed_$seed
      [ -f "$d/stage1_summary.json" ] || echo "$m $c $o $seed"
    done; done; done; done
}
run() {
  set -- $1
  local d=$OUT/$1/$3/$2/seed_$4
  mkdir -p "$d"
  if (cd "$WT" && "$ROOT/.venv/bin/python" -u scripts/train_stage1.py --model "$1" \
        --config "configs/stride_$2.yaml" --origin "$3" --seed "$4" \
        --artifacts-dir "$d" > "$d/run.log" 2>&1); then
    echo "$(date '+%F %T')  OK      $1 $2 $3 seed $4"
  else
    echo "$(date '+%F %T')  FAILED  $1 $2 $3 seed $4 (see $d/run.log)"
  fi
}
export -f run; export OUT WT ROOT OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
echo "$(date '+%F %T')  START sha=${SHA:0:12} runs=$(jobs | wc -l) parallel=$PAR"
jobs | xargs -P "$PAR" -I{} bash -c 'run "{}"'
echo "$(date '+%F %T')  END"
