# Stride aliasing in deep forecasters, and SSM baselines on M5

Code for an MSc-by-research project (University of Moratuwa) and two papers:

| Paper | Source | Question |
|---|---|---|
| **Main:** "Calendar Covariates Cannot Repair Stride Aliasing" | [`paper/main.tex`](paper/main.tex) (thesis chapter 5) | What happens when the training-window stride shares a factor with the seasonal period, and why calendar covariates do not fix it |
| **Secondary:** "Parity, Not Superiority: State Space Models, LightGBM and Hierarchical Reconciliation on One M5 Store" | [`paper_secondary/main.tex`](paper_secondary/main.tex), notes in [`paper_secondary/NOTES.md`](paper_secondary/NOTES.md) | Can state space models match LightGBM on hierarchical M5 data, and does reconciliation help |

To cite the code, see [`CITATION.cff`](CITATION.cff).

> **Results history.** The sections below "Project history" record earlier
> work. Every SSM number there was produced before the stride bug was found and
> is superseded (see the warning in that section). The current numbers are in
> the papers and in `artifacts/stride_study/`.

---

## 1. Setup

1. Install [uv](https://docs.astral.sh/uv/) (`brew install uv` or `pip install uv`).
2. From the repository root:

   ```bash
   uv sync                       # Python 3.13; versions pinned in uv.lock
   uv run pytest tests/ -q       # unit tests
   ```

3. Pick a device for training with `M5_DEVICE=cpu|mps|cuda`. The papers' runs
   used Apple MPS and NVIDIA CUDA.
   - CPU works but is slow for Mamba.
   - The simple benchmarks and every analysis script need only a CPU.

Every command below is run from the repository root, as
`uv run python scripts/<name>.py`.

## 2. Data

None of the datasets is redistributed here. `data/` is filled locally.

- **M5** (Kaggle, "M5 Forecasting - Accuracy").
  1. Accept the competition rules on Kaggle.
  2. Put an API token in `~/.kaggle/kaggle.json`.
  3. Download, by either route:

     ```bash
     # either: download and build CA_1 in one step
     uv run python scripts/run_pipeline.py
     # or: download by hand
     kaggle competitions download -c m5-forecasting-accuracy -p data/raw
     unzip data/raw/m5-forecasting-accuracy.zip -d data/raw
     ```

  The files used are `sales_train_evaluation.csv`, `calendar.csv` and
  `sell_prices.csv`.
  - `run_pipeline.py` builds `data/processed/` for store CA_1: features, S
    matrix, series ordering and hierarchy levels.
  - Build the other nine stores with:

    ```bash
    uv run python scripts/prepare_store.py CA_2 CA_3 CA_4 TX_1 TX_2 TX_3 WI_1 WI_2 WI_3
    ```

    This writes `data/processed/stores/<STORE>/`. Existing files are kept.
- **NN5** (Zenodo record 4656117, 111 ATMs, daily) and **electricity**
  (UCI ElectricityLoadDiagrams20112014, hourly) download on first use. The
  code is in `m5_baselines/data/nn5.py` and `m5_baselines/data/electricity.py`,
  and the files go to `data/raw/nn5/` and `data/raw/electricity/`.

**Evaluation windows.** These are 28-day test windows for M5 and NN5, and 24
hours for electricity.

| Dataset | Windows | Role |
|---|---|---|
| M5 | O1 = d_1858–1885, O2 = d_1886–1913 | development |
| M5 | O4, O5 | added later for replication; not confirmatory |
| M5 | O3 = d_1914–1941 | Kaggle public leaderboard window; not used in the main paper |
| NN5 | test weeks from Mon 1997-11-03 (O1), 1998-01-19 (O2), 1998-02-23 (O3) | O1, O2 development; O3 held out |
| Electricity | O1, O2 = 2014-11-18 / 11-25; O3 = 2014-12-02 | development; O3 held out |

The confirmatory tests and their held-out windows were fixed in advance in
[`artifacts/stride_study/PRESPEC_REVIEW_EXPERIMENTS.md`](artifacts/stride_study/PRESPEC_REVIEW_EXPERIMENTS.md).

## 3. Reproducing the main paper (stride aliasing)

Training writes to `artifacts/` (git-ignored). Each run directory holds:
- a `stage1_summary.json`;
- the forecasts;
- a provenance manifest (git SHA, config, seed).

Every analysis step reads only these saved files, so steps 3.4–3.7 can be
rerun without retraining. The summaries they produce are committed under
`artifacts/stride_study/`, `artifacts/mechanism/` and `artifacts/detection/`.

**Cells.** Each cell is one training configuration. The config file is
`configs/stride_<cell>.yaml` for M5, `nn5_stride_<cell>.yaml` for NN5 and
`elec_stride_<cell>.yaml` for electricity.

| Cell | Meaning |
|---|---|
| `s7_nocov`, `s7_cov` | stride 7 (aliased with the week), without / with calendar covariates |
| `s5_*`, `s8_*` | coprime strides |
| `s14_*` | stride 14 (g = 7, half the windows) |
| `s1_*` | stride 1 |
| `s7r_*`, `s7u_*` | stride 7 with random or uniform window offsets (remedies) |
| `*_wd` | weekday covariates only |
| `*_emb_*` | with a learned series embedding |
| electricity `s24`, `s12`, `s8` / `s25`, `s23` | aliased / coprime with P = 24 |

**Model families** (`--model` / `MODEL=`): `mlp_global`, `lstm_global`,
`s4_global` (S4D), `patchtst_global` and `mamba_global`.

### 3.1 Synthetic study (CPU)

```bash
uv run python scripts/synthetic_phase_lock.py          # --quick for a smoke test
```

→ `artifacts/synthetic/phase_lock_summary.md`. This covers dose-response and
the exact rotation for P = 7, 12 and 24.

### 3.2 Training runs

Each run uses its own Python interpreter. Shared process state once silently
corrupted a sweep (see "Reproducible regeneration" under Project history).
- The driver refuses to start on a dirty git tree, so that every manifest
  records an exact commit. Commit first.
- `RESUME=1` skips completed runs.

```bash
# M5 store CA_1, default: Mamba, cells s7/s5 x nocov/cov, windows O1 O2, seeds 42 1 7
./scripts/run_stride_study.sh
MODEL=lstm_global CELLS="s7_nocov s7_cov s5_nocov s5_cov" ./scripts/run_stride_study.sh
# another M5 store (after prepare_store.py)
STORE=TX_1 MODEL=mlp_global ./scripts/run_stride_study.sh
# NN5 and electricity
DATASET=nn5 MODEL=lstm_global ./scripts/run_stride_study.sh
DATASET=electricity MODEL=lstm_global ./scripts/run_stride_study.sh
# one run by hand
uv run python scripts/train_stage1.py --model lstm_global \
    --config configs/stride_s5_cov.yaml --origin O1 --seed 42 --artifacts-dir <dir>
```

The header of [`scripts/run_stride_study.sh`](scripts/run_stride_study.sh)
documents `MODEL`, `CELLS`, `ORIGINS`, `SEEDS`, `STORE`, `DATASET` and the
output layout.

**Pre-specified runs.** These are the nine other stores, windows O3–O5,
PatchTST and ten seeds. They run from a single job list that can be shared
between machines:

```bash
uv run python scripts/fleet.py init                     # once, on a clean tree
uv run python scripts/fleet.py work --host mac --workers 2
uv run python scripts/fleet.py work --host pod --workers 6 --mamba-workers 2
uv run python scripts/fleet.py status
```

Finished runs land in `artifacts/review_runs/runs/`. Training runs from a
worktree of the frozen commit, so editing the tree meanwhile cannot change the
code. For a single machine, use one host and ignore `scripts/cloud/`.

**Series-embedding ablation:**

```bash
./scripts/run_embedding_ablation.sh
```

**Scale.** The paper uses about 3,600 runs: 10 M5 stores, NN5 and
electricity, five families, and 3–10 seeds. Mamba is by far the slowest
family.

### 3.3 Simple benchmarks (CPU, about 25 minutes)

```bash
uv run python scripts/simple_benchmarks.py              # --stores / --origins / --methods / --n-jobs
```

This fits weekly seasonal naive and `statsforecast` AutoETS (season 7) per
item for 10 stores × O1/O2. It scores them with the same WRMSSE code and
weights as the deep models.

→ `artifacts/stride_study/simple_benchmarks.{csv,md}`. The seasonal-naive
references for NN5 and electricity are stored in each run's summary.

### 3.4 Confirmatory tests and result tables

```bash
uv run python scripts/confirmatory_check.py \
    --root artifacts/review_runs/runs --root artifacts/stride --root artifacts/stride_cuda
uv run python scripts/aggregate_stride_study.py
uv run python scripts/aggregate_electricity_stride.py                  # electricity
uv run python scripts/aggregate_electricity_stride.py --dataset nn5    # NN5
uv run python scripts/dispersion_tests.py
uv run python scripts/covariate_dispersion.py
uv run python scripts/aligned_control.py
uv run python scripts/level_table.py
uv run python scripts/embedding_summary.py
```

| Script | Output |
|---|---|
| `confirmatory_check.py` | `review_experiments.md`: all 24 pre-specified tests, plus the ten-store tables |
| `aggregate_stride_study.py` | `stride_study.md`, `cells.csv`, `runs.csv`, `vs_baselines*.csv` |
| `aggregate_electricity_stride.py` | `artifacts/stride_study/<dataset>/` (issue-hour / issue-day tables) |
| `dispersion_tests.py`, `covariate_dispersion.py` | seed and store dispersion of the covariate effect |
| `aligned_control.py` | `aligned_control.md`: stride 7 issued from its trained weekday |
| `level_table.py` | `level_table.md`: error by hierarchy level |
| `embedding_summary.py` | `embedding_ablation.md` |

All outputs are in `artifacts/stride_study/` unless shown otherwise.

### 3.5 Theory checks on trained models (CPU)

```bash
uv run python scripts/identifiability_check.py          # null space of the real calendar designs
uv run python scripts/nullspace_surgery.py --discover --out artifacts/stride_study/surgery/surgery_all.csv
uv run python scripts/surgery_summary.py                # -> artifacts/stride_study/surgery.md
uv run python scripts/analyse_covariate_mechanism.py --stride-root artifacts/stride   # -> artifacts/mechanism/
```

### 3.6 Detection

```bash
uv run python scripts/phase_test_calibration.py         # synthetic calibration -> artifacts/detection/
uv run python scripts/phase_test_apply.py               # NN5 -> artifacts/detection/phase_test_nn5.md
# audit any saved forecast for a phase shift
uv run python scripts/audit_phase.py forecasts.csv --actuals actuals.csv --period 7 --stride 7
```

### 3.7 Figures, bibliography and packaging

```bash
uv run python scripts/make_figures.py                   # paper/figures/ and thesis/figures/; checks plotted values against the tables
uv run python scripts/paper_bib.py                      # paper/refs.bib from thesis/refs.bib
uv run python scripts/table_widths.py paper/main.tex --textwidth-cm 16 --class-pt 12   # table widths without TeX
uv run python scripts/make_anonymous.py --out <dir>     # anonymised copy for double-blind review
uv run python scripts/make_supplement.py                # anonymised code supplement zip
```

- **Main paper:** compile `paper/main.tex` with pdfLaTeX and BibTeX (for
  example on Overleaf). It uses the `elsarticle` class and `elsarticle-harv.bst`.
- **Thesis:** the source is in `thesis/`.

## 4. Reproducing the secondary paper (SSMs vs LightGBM, reconciliation)

This paper uses store CA_1 only.

1. **Corrected SSM runs.** These are the stride-5 + covariate cells of Mamba,
   S4D, LSTM and MLP on O1/O2. They are the same runs as section 3.2
   (`CELLS="s5_cov"`).
2. **Baselines on the same windows:** LightGBM, clustered LSTM, ETS+MinT and
   N-BEATS. Each run uses its own interpreter, on CPU only. The corrected
   settings are listed in `artifacts/audit/BASELINE_AUDIT.md`.

   ```bash
   ./scripts/run_baselines_batch.sh                     # O1 O2 x seeds 42 1 7 -> artifacts/baselines/
   ```

3. **Reconciliation study** (window O3). It compares five post-hoc methods
   and seven trainable Stage-2 losses against bottom-up, on a phase-corrected
   Mamba backbone. Seeds 42, 1 and 7 are run.
   - `run_full_pipeline.sh` trains the backbone with
     `configs/exp_G_phasefix.yaml`, writing to `artifacts/G15_seed<seed>/`.
   - It then runs `run_reconciliation_study.py` on it, writing to
     `artifacts/G15_study/seed_<seed>/`.

   ```bash
   ./scripts/run_full_pipeline.sh
   uv run python scripts/aggregate_reconciliation_seeds.py --study-dir artifacts/G15_study --seeds 42 1 7
   uv run python scripts/rescore_reconciliation_r2.py              # exact-WRMSSE significance test
   ```

   Caveat: the study loops over the trainable losses in one interpreter, so it
   predates the one-process-per-run rule (see `paper_secondary/NOTES.md`).

4. **Paper analyses** (rescore saved forecasts; no training):

   ```bash
   uv run python paper_secondary/analysis/families_vs_baselines.py
   uv run python paper_secondary/analysis/level_means.py
   uv run python paper_secondary/analysis/verify_o3_parity.py
   ```

   [`paper_secondary/NOTES.md`](paper_secondary/NOTES.md) maps every number in
   that paper to its source file and lists known inconsistencies.

## 5. Repository layout

```
m5_baselines/     package: data loaders, hierarchy (S matrix), features, models
                  (SSMGlobalBase + Mamba / S4D / LSTM / MLP / PatchTST, baselines),
                  WRMSSE and significance tests, provenance manifests
scripts/          every entry point above
configs/          YAML configs: stride_*, nn5_stride_*, elec_stride_* (stride study),
                  default.yaml (shared base), exp_* (earlier experiments)
tests/            pytest suite
artifacts/        run outputs (git-ignored) and committed summaries:
                  stride_study/, mechanism/, detection/, synthetic/, audit/
paper/            main paper (elsarticle); figures/ are generated by make_figures.py
paper_secondary/  secondary paper, its analysis scripts and derived tables
thesis/           MSc thesis
supplement/       README for the anonymised code supplement
```

---

# Project history (June–September 2026)

The sections below describe the original baseline and SSM work packages. The
code they describe is still used. Their **results are superseded**: see the
warning under "Phase 4 — Summary".

## Baselines implemented

| Model | Description | Kaggle evidence |
|---|---|---|
| **ETS + MinT** | Per-series Holt-Winters ETS with MinTrace-WLS hierarchical reconciliation | Standard statistical baseline; used in all M5 reconciliation papers |
| **LightGBM (global)** | Single cross-learning GBDT with Kaggle-winning features | 1st-place M5 accuracy (sylt); 6 of top-10 solutions used LightGBM |
| **Clustered LSTM** | One LSTM per department cluster, trained on normalised sales | Representative neural RNN baseline |
| **N-BEATS-I / N-HiTS** | Interpretable N-BEATS (trend + seasonality) or N-HiTS fallback | Top-3 neural-only M5 submission |

---

## SSM / Mamba models implemented

A pure-PyTorch, MPS-compatible Mamba (selective SSM) with a parallel
sequential-scan recurrence, plus seven differentiable hierarchical
reconciliation losses applied in a Stage-2 fine-tuning step.

| Model | File | Description |
|---|---|---|
| **mamba_global** | `m5_baselines/models/mamba_global.py` | Raw Mamba on bottom-level sales only (1-dim input). No reconciliation. |
| **mamba_feat** | `m5_baselines/models/mamba_feat.py` | Mamba + 22 "safe" features (`SSM_SAFE_FEATURE_COLS` in `ssm_base.py`: lags, rolling stats, price, calendar/SNAP — no target leakage). 23-dim input. |
| **mamba_recon_\*** | `m5_baselines/models/mamba_recon.py` | Two-stage: Stage 1 = `mamba_global` pre-training, Stage 2 = differentiable reconciliation fine-tuning. `recon_method` selects one of 7 losses (below). |
| **mamba_recon_feat_\*** | `m5_baselines/models/mamba_recon_feat.py` | Same as `mamba_recon_*` but Stage 1 = `mamba_feat` (feature-augmented, 23-dim input). |

Shared base class `m5_baselines/models/ssm_base.py` provides `set_seed()`,
the raw/feature input-construction logic, and the `SEQ_LEN` /
`SSM_SAFE_FEATURE_COLS` constants used by every SSM model.

### Reconciliation losses (`m5_baselines/models/reconciliation_losses.py`)

All losses project bottom-level forecasts to every hierarchy level via the
summing matrix `S` and compare against the projected actuals:

| `recon_method` | Idea |
|---|---|
| `diff_mint_log` | log1p-MSE across the full hierarchy (original method) |
| `wrmsse` | Differentiable WRMSSE surrogate (MSE / per-series MASE denominator²) |
| `levelwise` | Per-level MSE normalised by per-level training variance |
| `projection_ols` | Fixed MinT/OLS orthogonal projection onto the coherent subspace |
| `erm` | Learnable reconciliation matrix `G`, OLS-initialised, trained jointly |
| `levelwise_wls` | Per-series MSE weighted by `1/d²_i` (WLS-style) |
| `sharq_inspired` | Per-level MAE normalised by per-level variance (outlier-robust) |

---

## Data setup

Source: [M5 Forecasting — Accuracy (Kaggle)](https://www.kaggle.com/competitions/m5-forecasting-accuracy)

**Subset chosen:** `CA_1` (one Walmart store in California)  
→ 3,049 bottom-level item-store series, all 12 M5 hierarchy levels populated.  
→ Full pipeline runs in ~15 min on a MacBook M-series chip.

**Why CA_1 only?** The hierarchy is fully populated (item → dept → category → store → state → total) with a single store. Three stores (~9,000 series) give no additional hierarchy depth but are 3× slower. Expand `configs/default.yaml` to `[CA_1, CA_2, CA_3]` if you want the state-level node richer.

### Prerequisites

1. `uv` installed (`pip install uv` or `brew install uv`)
2. Kaggle API token at `~/.kaggle/kaggle.json`

```bash
uv sync
```

---

## Running the pipeline

```bash
uv run python scripts/run_pipeline.py
```

This runs all stages end-to-end:

1. **Download** raw CSVs via Kaggle API (skips if already present).
2. **Hierarchy** — builds `S_matrix.npz` + `series_ordering.json` + `hierarchy_levels.json`.
3. **Features** — engineers the Kaggle-informed feature set (see below); cached to `data/processed/features.parquet`.
4. **Train** each enabled model.
5. **Evaluate** with proper WRMSSE (see below).
6. **Output** — `artifacts/benchmark_results.{csv,md}`, per-series RMSSE CSVs, `dm_tests.csv`.

> **To regenerate features** after changing `engineering.py`: delete `data/processed/features.parquet` then rerun. Run `run_pipeline.py` first — the Mamba ablation below reuses `data/processed/features.parquet`, `S_matrix.npz`, `series_ordering.json`, and `hierarchy_levels.json`.

### Mamba ablation + multi-seed robustness study

```bash
# single seed (default seed=42, writes to artifacts/seed_42/)
uv run python scripts/run_mamba_ablation.py

# a specific seed / output dir
uv run python scripts/run_mamba_ablation.py --seed 1 --artifacts-dir artifacts

# ignore caches and retrain everything from scratch
uv run python scripts/run_mamba_ablation.py --seed 42 --force

# after running seeds 42, 1, 7 — aggregate into CI tables
uv run python scripts/aggregate_seeds.py --seeds 42 1 7
```

`run_mamba_ablation.py` trains/evaluates all 12 Mamba variants (2 baselines +
7 `mamba_recon_*` + 3 `mamba_recon_feat_*`) for one seed:

- Stage-1 weights are cached to `artifacts/seed_{seed}/mamba_{global,feat}_weights.pt`.
- Per-variant forecasts are cached to `artifacts/seed_{seed}/{variant}_forecasts.csv` —
  if present, that variant is skipped entirely (`--force` retrains everything).
- Writes `mamba_ablation_results.{csv,md}` (per-level WRMSSE for all 12
  variants) and `mamba_ablation_dm_tests.csv` (pairwise Diebold-Mariano tests).

#### Reproducible regeneration (one process per variant)

Running the whole sweep in a single interpreter is **not** reproducible. The
first regeneration attempt did exactly that and produced entirely-NaN forecasts
for every variant from the sixth onward, while the first five came out clean —
the variants that failed were not the ones with unstable objectives, they were
the ones that ran late. Re-seeding per variant resets RNG but not allocator or
library state, so a variant running sixth is not running under the same
conditions as one running first.

For any result that has to be attributable to a single commit, use the isolated
flow instead, which gives each row its own interpreter:

```bash
# Stage-1 base models only (mamba_global, mamba_feat), then exit
uv run python scripts/run_mamba_ablation.py --seed 42 --stage1-only

# one variant, in its own process — raw arm, then feature arm
uv run python scripts/run_mamba_ablation.py --seed 42 --only levelwise_wls
uv run python scripts/run_mamba_ablation.py --seed 42 --only feat:wrmsse

# once every variant is on disk: accumulate, score, write the table
uv run python scripts/run_mamba_ablation.py --seed 42

# all of the above for seeds 42, 1, 7, with a clean-SHA guard and health check
./scripts/run_task1_regeneration.sh
```

`scripts/check_regen_health.py artifacts/regen/seed_42` verifies afterwards that
every variant is present, none is NaN, and all provenance manifests agree on one
git SHA. Two guards now make the original failure loud rather than silent:
Stage-2 refuses to step an optimiser on a non-finite loss, and no forecast
containing NaN can be written to the cache.

`aggregate_seeds.py` reads `artifacts/seed_{42,1,7}/mamba_ablation_*` and
writes seed-aggregated confidence-interval tables to `artifacts/`:
`multi_seed_leaderboard.{csv,md}`, `multi_seed_level_wrmsse.{csv,md}`,
`multi_seed_dm_tests.{csv,md}`.

---

## Feature engineering (Kaggle-informed)

Key additions over a naive lag baseline, drawn from top M5 Kaggle solutions:

| Feature | Source / rationale |
|---|---|
| `release` | Days since item first appeared — top-ranked feature in multiple winning solutions; captures ramp-up in demand |
| `lag_{28,35,42,56,91,182}` | Safe lags (≥ horizon) — avoids test-period leakage in direct multi-step forecasting |
| `rolling_{mean,std}_{7,14,28,56}` | Applied to `lag_28` (leakage-safe); captures short and long-run demand levels |
| `rolling_trend` | Ratio of 7-day to 56-day rolling mean — detects growth/decline trends |
| `price_momentum` | Week-over-week relative price change — key signal for price-elasticity response |
| `price_changed` | Binary flag for any price change in the last day |
| `price_norm` | (sell_price − min) / (max − min) within item history |
| `has_event`, `is_{sporting,cultural,national,religious}` | Event-type dummies; event interactions are the largest calendar signal in M5 |
| `snap_foods` | SNAP × FOODS category interaction — SNAP drives disproportionate food demand |
| `year`, `week_of_year`, `day_of_month`, `quarter` | Calendar features used by all top solutions |

---

## WRMSSE methodology

The official M5 metric is implemented in `m5_baselines/evaluation/metrics.py`:

```
WRMSSE = (1/12) × Σ_{l=1}^{12} Σ_i  w_{l,i} × RMSSE_{l,i}

where:
  w_{l,i}    = dollar_sales_{l,i} / Σ_j dollar_sales_{l,j}
             (last 28 training days, per level)
  RMSSE_{l,i} = sqrt( MSE(forecast, actuals) / mean(diff(train_active)²) )
  train_active = training history from first non-zero sale day
```

**Subset note:** Weights are recomputed within this subset and are **not directly comparable** to full-dataset M5 leaderboard scores. This is documented in the benchmark output.

Aggregation at levels above item-store uses `S_matrix.npz`:
```
forecasts_all_levels = S @ forecasts_bottom_level
```

---

## HR-Mamba: native hierarchical reconciliation (Phases 0–4)

Second work package: make coherent reconciliation *native* to the Mamba
backbone rather than a Stage-2 fine-tune, after first making the codebase
fast on Apple Silicon. All new behavior is config-gated; the default
MSE / `scan_mode: parallel` / no-conditioning path is unchanged.

### Phase 0 — Apple Silicon (MPS) integration

- `m5_baselines/mps_selective_scan.py` — `selective_scan()` (Hillis-Steele
  prefix scan, linear space) and `selective_scan_chunked()` (same recurrence,
  processed in `scan_chunk`-sized windows to bound peak memory; carries state
  between chunks; correct for chunk sizes that don't evenly divide L).
  Deliberately linear-space, not the `exp(cumsum(log A))` trick — that
  overflows fp32 for longer sequences and MPS has no float64 fallback.
- `m5_baselines/device.py` — `setup_device()` (cuda > mps > cpu),
  `autocast_ctx()` (mixed precision; the scan itself stays fp32 regardless),
  `try_compile()` (`torch.compile` with inductor → aot_eager → eager
  fallback; never crashes training).
- `SelectiveSSM` now supports `scan_mode ∈ {sequential, parallel, chunked}`
  (config: `models.mamba_global.scan_mode` / `scan_chunk`, default
  `parallel` / `256`, unchanged from before this change).
- `train.autocast` / `train.compile` (both default `false`) added to
  `configs/default.yaml`.
- Tests: `tests/test_mps_scan.py` — parallel/chunked vs sequential-reference
  forward equivalence (incl. non-divisible chunk sizes), gradient
  equivalence, optional `D` skip connection, and full-`MambaNet`
  scan-mode-at-init equivalence. 7 tests, all passing alongside the existing
  27 (`uv run pytest tests/ -q` → 34 passed).

**Benchmark (task 0.7)**, `uv run python -m m5_baselines.mps_selective_scan`,
on this Mac (`mps` device), training-scale shapes (B=256, L=56, d_inner=128,
d_state=16):

| mode | ms/iter | vs sequential |
|---|---:|---:|
| sequential | 17.8 | 1.00x |
| parallel   | 68.3 | 0.26x (slower) |
| chunked (chunk=16) | 54.9 | 0.32x (slower) |

Numerically both match the sequential reference to ~7.6e-6 max abs diff.
**Contrary to the acceptance assumption, `parallel`/`chunked` are slower
than `sequential` on this MPS backend at L=56.**

Root-caused by scaling batch size at fixed L=56/d_inner=128/d_state=16
(`/tmp/scan_diag.py`, ad hoc — not committed):

| B | sequential | parallel (cat) | parallel (in-place buffers) |
|---:|---:|---:|---:|
| 1   | 1.87ms | 0.47ms (2x **faster**) | 0.65ms |
| 32  | 2.98ms | 8.81ms (3x slower) | 9.96ms |
| 256 | 17.8ms | 68.3ms (3.8x slower) | 77.5ms |

Parallel cost scales roughly **linearly with B**, not as a fixed per-launch
overhead — that rules out kernel-dispatch/`cat`-allocation cost as the
cause (an in-place-buffer variant that avoids `cat` entirely is no faster,
confirming this). The real cause is **work-inefficiency**: naive
Hillis-Steele does O(L·log L) elementwise ops (≈6 rounds × full-size
tensors for L=56) vs. the sequential loop's O(L); at B=256 the extra
compute dominates MPS's compute/bandwidth budget, whereas at B=1 there's so
little work either way that fewer sequential kernel launches wins.
`torch.compile` on the scan (fusing the per-round ops) recovers most of the
gap: 68.3ms → 22.2ms at B=256, close to sequential's 17.8ms, for free via
the existing `train.compile: true` flag — no algorithm change needed.

**Update after Phase 1 (F1 run): this escalated from a speed preference to
a hard blocker.** Running `mamba_recon_learned_mint`'s Stage-2 fine-tune
(the full n_bottom=3049-series context in one gradient-tracked forward
pass — no mini-batching, see `mamba_recon.py::_reconciliation_finetune`)
under `scan_mode="parallel"` **OOM'd at 26.7 GiB** on this Mac
(`RuntimeError: MPS backend out of memory ... Tried to allocate 1.28 GiB
on shared pool`). Cause: autograd retains every one of the ~6 Hillis-Steele
rounds' (3049, 56, 128, 16) intermediate tensors for backward (not just the
final result, unlike the `torch.no_grad()` benchmark above) — at
n_bottom=3049 (12x the B=256 microbenchmark) that's tens of GB, not
hundreds of MB. This is a correctness/feasibility issue, not just
wall-clock: **every future Stage-2 fine-tune (F1, F1b, and — via the same
full-batch pattern — any future recon experiment) would hit this under
`parallel`.**

Also found while wiring this up: `MambaDiffReconModel.__init__` sourced
`scan_mode`/`scan_chunk` only from `models.mamba_global`, silently ignoring
any `models.mamba_recon.scan_mode` override — so a per-experiment Stage-2
override was impossible before this fix. Both issues are now fixed:
`mamba_recon.py` lets `models.mamba_recon.scan_mode`/`scan_chunk` override
`models.mamba_global`'s for Stage-2 specifically, and **the default in
`configs/default.yaml` is now `scan_mode: "sequential"`** for both
`mamba_global` and `mamba_recon` (previously `parallel`). This changes the
*compute path*, not model semantics — sequential/parallel/chunked are
numerically equivalent per the Phase 0 test suite — but it does mean
default runs no longer produce bit-identical floats to before this change
(a deliberate, documented exception to "default path unchanged," driven by
this OOM, not a preference call). `parallel`/`chunked` remain available and
correct via config, and may still be the better choice for architectures
with much longer L (e.g. if Phase 2's TreeScan needs long sequences) or on
CUDA — just not for this Mac's Stage-2 full-batch shape.

### Phase 1 — Learned-weight MinTrace projection head (Exp F1)

`m5_baselines/models/learned_mint.py` — `LearnedMinTProjection`:
`y~ = S(SᵀWS)⁻¹SᵀWŷ`, `W = diag(softplus(w)+eps)`, coherent for any `w` by
construction. `tying="level"` (F1, n_levels params) vs `"node"` (F1b, n_all
params) — testing whether the ERM lesson (free-form learned G underperforms
fixed OLS) generalizes to a much more regularized learned weighting.
`solver="cg"` (15 unrolled CG iterations, implicit matvec, default off-CUDA)
avoids materializing the (3049×3049) `SᵀWS` matrix; `"cholesky"` factorizes
it directly (default on CUDA). softplus(w)=1 at init exactly reproduces
`ProjectionOLSLoss`. Registered as `recon_method: "learned_mint"` in the
existing Stage-2 machinery. Tests: `tests/test_learned_mint.py` (10 tests —
coherence for random w, init-equivalence to projection_ols, CG-vs-Cholesky
agreement, gradient flow).

**Infrastructure fixes found while wiring this in** (both real bugs, not
new-feature scope creep):
1. `scripts/run_mamba_ablation.py`'s Stage-2 loop always overwrote
   `recon_method` from the hardcoded `RECON_METHODS` list — so
   `--config` could never actually select a method outside that list.
   This silently affected Exp B (`composite_tweedie`) from the prior
   session too: it was never reachable through `main()`, despite the
   config, `--calibrate-lambda` flag, and loss-computation code all being
   in place. Fixed generically: an out-of-list `recon_method` requested
   via `--config` now runs as one extra Stage-2 variant alongside the
   fixed 7, instead of being silently dropped.
2. `MambaDiffReconModel.__init__` sourced `scan_mode`/`scan_chunk` only
   from `models.mamba_global`, ignoring `models.mamba_recon`'s — see the
   Phase 0 OOM note above. Fixed so `mamba_recon` can override Stage-2's
   compute path independently.

**Result (seed 42):** `mamba_recon_learned_mint` = **0.90945** WRMSSE.
Not significantly different from `projection_ols` (0.90099, p=0.23),
`wrmsse` (0.9038, p=0.18), or `levelwise` (0.90385, p=0.39) — but
significantly better than `mamba_global` (p=0.0007), `erm` (p=0.0007), and
`levelwise_wls` (p=0.0048). A clean null result: learning the per-level
weight does not beat the fixed OLS projection — the ERM lesson (more
learned flexibility in the projection doesn't help on this data) holds
even under much heavier regularization (12 params vs ERM's full
3049×9180 matrix).

**F1b result (seed 42):** `mamba_recon_learned_mint_node` (`tying="node"`,
9180 free weights vs F1's 12) = **0.90945** — statistically and numerically
indistinguishable from F1 (identical to 5 decimal places, per-level and
epoch-loss trajectory too). Unlike ERM, it does *not* reproduce a
degradation — but the likely reason is budget, not architecture: Stage-2
runs only 10 epochs at lr×0.1, and gradient signal is 765x more diluted
across 9180 params than F1's 12, so the per-node weights barely moved off
their `softplus(w)=1` init. This isn't evidence node-tying is *safe* at
scale, just that this budget can't tell F1 and F1b apart — a longer Stage-2
run or a separate learning rate for the projection weights (mirroring
ERM's own separate-param-group treatment) would be needed to actually test
whether free per-node weighting degrades given enough steps to move.
(Naming note: found and fixed a second bug while running this — F1 and F1b
both set `recon_method: "learned_mint"`, so they collided on the same
`mamba_recon_learned_mint` cache file; `run_mamba_ablation.py` now supports
an explicit `variant_suffix` config key so same-method variants stay
distinct cache entries.)

### Phase 2 — TreeScan cross-level state exchange (Exp F2)

`m5_baselines/models/hierarchy_tree.py` — `build_hierarchy_tree(S_matrix)`:
derives a single-parent tree over all n_all=9180 nodes directly from the S
matrix (parent = smallest strictly-enclosing support set), rather than
hardcoding M5's level semantics. This matters because M5's 12 levels are a
*grouped* (crossed) hierarchy, not a strict tree, and CA_1 being a
single-store subset makes several levels numerically degenerate aliases of
each other (state ≡ store ≡ total's single member, etc.). Verified on the
real CA_1 S matrix: 3 independent roots (`Total`, `CA`, `CA_1` — the
degenerate aliases, a documented simplification affecting exactly those 3
of 9180 nodes), no cycles, builds in 22ms, every bottom node reaches a root
in exactly 3 hops.

`m5_baselines/models/treescan.py` — `TreeScanBlock`: bottom-up (children's
mean → parent, via `index_add`, so sibling order never matters) then
top-down (parent → children) pass, gated by `sigmoid(g)` (init −6) through
a zero-init single-linear MLP — double safety, so it's an *exact* identity
at init, not just approximately. Wired into `MambaNet` as a single shared
block (fewer params, same regularization preference as F1's level-tying)
invoked between temporal Mamba blocks only when `forward(...,
apply_treescan=True)` — default `False`, so a treescan-capable network is
bit-identical to a plain one unless a tree-shaped batch (all n_all nodes
from one time window) is explicitly requested. Tests:
`tests/test_treescan.py` (10 tests — tree structure on tiny + larger
synthetic hierarchies incl. no-cycles check, identity-at-init at both the
block and full-`MambaNet` level, sibling-order permutation invariance,
leaf/zero-children NaN guard, gradient flow, and that `apply_treescan=True`
actually changes output once the gates move off init).

`m5_baselines/models/mamba_treescan.py` — `MambaTreeScanModel`: adds a
Stage T between Stage 1 (bottom-only MSE pretrain) and Stage 2 (e.g. F1's
learned_mint). Stage T "grafts" TreeScan onto the trained backbone
(`load_state_dict(..., strict=False)` — matching weights copied, new
`TreeScanBlock` params at their own identity-at-init) and jointly
fine-tunes on sampled full-hierarchy time windows (all n_all nodes, one
window per step) against a per-level WRMSSE-style loss computed directly
on the network's own all-level output — no `S @ pred_bottom` projection
needed, since with `apply_treescan=True` the network predicts every level
natively. `predict()` is intentionally not overridden: standard per-series
inference never passes `apply_treescan=True`, so Stage T's effect on
forecasts flows entirely through the jointly-tuned shared weights.
Registered in `run_mamba_ablation.py` via `models.mamba_recon.treescan.enabled`
(swaps in `MambaTreeScanModel` in place of `MambaDiffReconModel` for that
variant only).

`configs/exp_F2_treescan.yaml` = F1 config + `treescan.enabled: true`,
`variant_suffix: "treescan"`. Ships with conservative smoke-scale defaults
(`n_windows: 3, epochs: 3`) for a first correctness run — Phase 4 should
scale these up (e.g. 15–20 / 10) for the reported result.

**OOM found + fixed during the first real run:** even under `scan_mode:
sequential`, a tree-mode forward pass (B=n_all=9180) retaining all 4
Mamba blocks' L=56-step recurrent activations simultaneously for backward
OOM'd (~27GB). Fixed with `torch.utils.checkpoint` on each block during
`apply_treescan=True` passes only (gated on the same flag, so Stage 1/2 and
inference are unaffected) — recomputes each block's forward during
backward instead of storing it, ~n_layers-times less peak memory, same
output/gradients (verified: `tests/test_treescan.py::test_gradient_checkpointing_matches_uncheckpointed_grads`,
also checked ad hoc against a manual uncheckpointed replay before writing
that test).

**Result (seed 42, smoke-scale: 3 windows × 3 Stage-T epochs):**
`mamba_recon_learned_mint_treescan` = **0.85104** WRMSSE — a new overall
best, beating every other variant tested so far, including F1 itself
(`mamba_recon_learned_mint`, 0.90945; DM stat=3.77, **p=0.0002**) and all 7
fixed Stage-2 baselines (best of those, `projection_ols` 0.90099; DM
stat=2.15, p=0.032). ~5.6% relative WRMSSE improvement over the prior best,
achieved with a training budget an order of magnitude smaller than a
"real" run would use — cross-level state exchange during training is a
substantially bigger lever than the Stage-2 output-projection reconciliation
methods (F1 included) tested so far. Strong motivation to prioritize
scaling Stage T up in Phase 4 rather than treating it as "one more variant."

**Aggregation gap found + fixed:** each `--config` run's `extra_recon_methods`
only contains that run's own requested variant, so F1 → F1b → F2 run in
sequence caused each new run's `mamba_ablation_results.csv`/`dm_tests.csv`
to silently drop every OTHER run's row instead of accumulating them (F2's
run initially made F1/F1b's rows vanish from the aggregate table, though
their underlying forecast caches were untouched). Fixed with a Phase 3b
step that globs `artifacts/seed_{seed}/mamba_recon_*_forecasts.csv` for any
cached variant not already in the current run's results and folds it in —
confirmed by re-running with no `--config` (all cache hits) and recovering
all 15 accumulated variants, including the F1-vs-F2 comparison above.

### Phase 3 — Hierarchy-conditioned selective dynamics (Exp F3)

`conditioning.py` extended: `_parse_m5_id` now also extracts store/state
(`build_conditioning_maps` returns `store_to_idx`/`state_to_idx`;
degenerate — size 1 each — for the single-store CA_1 subset, but correct
and forward-compatible with a multi-store subset). New `LevelEmbedding` +
`build_level_idx(all_ids, hierarchy_levels)` for per-hierarchy-level FiLM,
meaningful only inside Stage T's tree-mode forward pass (standard
bottom-only batches are all the same level, so there's nothing for it to
distinguish there).

`MambaNet` gets a `hier_film` flag deliberately **decoupled from
`film_selectivity`**: enabling it alone gives the blocks FiLM capability
(`s_dim > 0`) without also flipping on `conditioning_enabled`'s bottom-level
item/dept/cat `SeriesEmbedding` path. That decoupling matters — reusing
`film_selectivity` for this would have meant `predict()` (which only checks
`conditioning_enabled`) starts passing `series_idx` and injecting an
untrained, wrong-purpose item/dept/cat-derived `s` into FiLM weights that
Stage T only ever trained against a level-derived `external_s`. Caught and
fixed before running anything, via `TestHierFilmIsolatedFromBottomLevelConditioning`
in `tests/test_conditioning.py` (12 new tests total, 65 passing overall).

`mamba_treescan.py`'s Stage T recomputes `external_s = net.level_emb(level_idx)`
every training step (not hoisted out of the loop) since it depends on
`level_emb`'s current weights, which change every step.

`configs/exp_F3_full.yaml` = F2 config + `conditioning.hier_film: true`
(`film_selectivity` explicitly left `false`, per the note above).

**Bug found + fixed before this could even run:** `MambaDiffReconModel.__init__`
reconstructs a minimal config dict for its `super().__init__()` call
(`{'models': {'mamba_global': cfg}}`), which silently dropped the top-level
`loss`/`conditioning`/`train` sections — `SSMGlobalBase` reads those from
the config root, not from `models.mamba_global`. Pre-existing (not
introduced this session), latent because Stage-1 is always skipped for
recon variants (cached weights) and the prior D1–D3/Tweedie experiments
never combined conditioning/loss flags with a `mamba_recon_*` variant.
Phase 3 is the first thing that needed a top-level flag (`hier_film`) to
reach a `MambaDiffReconModel`/`MambaTreeScanModel` instance, which is how
it surfaced: the first F3 run trained with `hier_film` silently inactive —
caught from the graft log line missing `level_emb.*`, before any result was
recorded. Killed that run, fixed the forwarding, added a regression test
(`tests/test_mamba_recon_config.py`, 4 tests) confirming `loss`/`conditioning`/`train`
reach the instance and defaults are unaffected when absent, then re-ran.
Confirmed harmless to F1/F1b/F2's already-recorded results: their configs
set conditioning all-`false`/loss `mse` explicitly, matching what the old
(buggy) path already defaulted to.

**Result (seed 42, smoke-scale, same budget as F2):**
`mamba_recon_learned_mint_hier_film` = **0.85105** WRMSSE — statistically
and numerically indistinguishable from F2 (0.85104; DM stat=0.99,
**p=0.32**). A clean null result: hierarchy-level FiLM conditioning adds
nothing on top of TreeScan's cross-level state exchange at this budget.
Consistent with F1b's story — Stage 2's loss trajectory was virtually
identical to F2's (hier_film's `s` is always `None` during Stage 2 by
design; see the isolation property above), and 3 windows × 3 Stage-T epochs
may simply be too little for `LevelEmbedding`'s near-zero-init gates to
move enough to matter. Both F2 and F3 remain dramatically ahead of F1 and
every fixed Stage-2 baseline.

### Phase 4 — Summary

> ## ⚠️ SUPERSEDED — read `PHASE0_FINDINGS.md` and `STAGE1_RESULTS.md` first
>
> Every SSM number below this line was produced with a **weekly-phase bug**.
> `STRIDE = 7` emitted one training window per week, so every window's context
> ended on the same weekday; with no calendar features the network encoded
> day-of-week *positionally*, and inference — whose context ends at a different
> residue — rotated the entire weekly pattern by exactly 2 days.
>
> Consequences for everything below:
>
> * `mamba_global` goes from **1.2821 → 0.4896** once the phase is fixed and
>   horizon-aligned calendar covariates are supplied (DM p ≈ 0). That is
>   **parity with LightGBM** (0.4946, DM p = 0.12), reached with raw sales plus
>   15 calendar covariates instead of 48 engineered features.
> * The Stage-2 reconciliation losses were substantially **compensating for the
>   bug**. On a corrected backbone they make things *worse*: `projection_ols`
>   0.87176, `levelwise` 0.87449, `wrmsse` 0.88663 — all far above the 0.4896
>   they started from.
> * The "F2 TreeScan is a new overall best at 0.851" claim below does **not**
>   survive: a plain `mamba_global` with the phase fixed scores 0.4896 and uses
>   no reconciliation at all.
> * The seven-loss ablation ranked losses that mostly collapse to the same
>   Stage-2 attractor (~0.87-0.89) regardless of Stage-1 quality, so those
>   rankings were largely noise around a fixed point set by the procedure.
>
> The tables below are retained as the record of what was run, not as current
> results.

**Master results table — every model trained, all reporting periods.**
WRMSSE is CA_1 subset, h=28, dollar-sales-weighted, lower is better.
"Multi-seed" = mean ± std over seeds {1, 7, 42} where that check was run;
`†` flags relative std > 5% (unstable across seeds). Detailed per-level
breakdowns and pairwise DM significance for each group are in the
corresponding section above.

| Model | WRMSSE (seed 42) | Multi-seed (mean ± std) | Note |
|---|---:|---:|---|
| **Classical / gradient-boosted baselines** | | | |
| LightGBM (global, 48 feat.) | **0.495** | — | best overall, all periods |
| Clustered LSTM (7×, raw) | 0.760 | — | |
| ETS + MinTrace | 2.589 | — | category-level anomaly |
| **Neural sequence baseline (N-BEATS-I)** | | | |
| N-BEATS-I (15 steps) | 1.602 | — | |
| N-BEATS-I (1000 steps) | 1.674 | — | worse w/ more training |
| **Raw-sales SSM (no reconciliation)** | | | |
| S4D-Real | 1.367 | — | |
| Mamba (`mamba_global`) | 1.282 | 1.279 ± 0.007 | most seed-stable variant tested |
| **Feature-augmented SSM (22 safe features, no reconciliation)** | | | |
| S4D-Real + feat | 1.345 | — | |
| Mamba + feat (`mamba_feat`) | 1.190 | 1.155 ± 0.041 | |
| **Mamba + Stage-2 reconciliation, raw input (ablation)** | | | |
| `diff_mint_log` (original method) | 1.335 | 1.338 ± 0.013 | not sig. vs. unreconciled |
| `levelwise_wls` | 1.164 | 1.109 ± 0.047 | harmful weighting |
| `erm` (learned matrix G) | 1.119 | 1.128 ± 0.037 | free-form underperforms closed-form |
| `sharq_inspired` | 0.972 | 1.066 ± 0.085 † | seed-unstable |
| `wrmsse` | 0.904 | 0.907 ± 0.038 | |
| `levelwise` | 0.904 | 0.900 ± 0.036 | |
| `projection_ols` | 0.901 | 0.898 ± 0.037 | best prior closed-form method |
| **Mamba + Stage-2 reconciliation, feature input (ablation)** | | | |
| `feat_sharq_inspired` | 1.198 | 1.147 ± 0.062 † | seed-unstable |
| `feat_wrmsse` | 1.113 | 1.100 ± 0.080 † | seed-unstable |
| `feat_levelwise` | 1.087 | 1.091 ± 0.071 † | seed-unstable; feat+recon sub-additive |
| **HR-Mamba (this reporting period, seed 42 only, smoke-scale budget)** | | | |
| F1 `learned_mint` (level-tied W) | 0.909 | — | ≈ `projection_ols`, p=0.23 not sig. |
| F1b `learned_mint_node` (per-node W) | 0.909 | — | ≈ F1 (budget-limited) |
| F3 `learned_mint_hier_film` | 0.851 | — | ≈ F2, p=0.32 not sig. |
| F2 `learned_mint_treescan` | **0.851** | — | **new overall best (Mamba family)**, p=0.032 vs. `projection_ols` |

All 15 variants tried this session are accumulated in
`artifacts/seed_42/mamba_ablation_results.{csv,md}` /
`mamba_ablation_dm_tests.csv` (regenerate/refresh anytime with
`uv run python scripts/run_mamba_ablation.py --seed 42`, no `--config` —
every prior variant's forecast cache is picked up via the Phase 3b
accumulation step, nothing is retrained).

**Headline finding:** cross-level state exchange *inside* the network
during training (TreeScan, F2) is a substantially bigger lever than
Stage-2-only output-projection reconciliation (F1) — a ~6.4% relative
WRMSSE improvement over F1, and ~5.6% over the previous best closed-form
method — and it was achieved at a training budget (3 sampled windows × 3
epochs) an order of magnitude smaller than a tuned run would use. Adding
learned hierarchy-level selectivity on top (F3) does not help further at
this budget; whether it would with more training is untested.

**Not done — explicit scope boundary, not an oversight:**
- **Scaling up Stage T** (`treescan.n_windows`/`epochs`, currently 3/3 — the
  configs' own comments flag 15–20/10 as a more realistic target) and
  re-running F1b/F2/F3 to see whether the still-open questions (does
  free per-node MinT weighting diverge given enough steps? does hier_film
  help with more budget?) resolve differently.
- **Multi-seed reproduction** (seeds {0, 1, 2} for the winning chain, per
  the original plan) — everything above is seed 42 only.
- **F4** (F3 + best-p Tweedie Stage-1 loss from Exp A) — Exp A's own
  p-sweep (`configs/exp_A_p1.{1,2,3,5}.yaml`) has not been run this
  session either, so there is no empirical "best p" to plug in yet.
- README's Experiment A–E table (Tweedie/conditioning phases from the
  prior session) is still all `TBD` — untouched this session.

See the HR-Mamba implementation guide for the full original spec.

---

## Experiment suite (Phases A–E)

New experiments adding Tweedie likelihood and static identity conditioning.
All new behaviors are **behind config flags** — existing MSE experiments are
unchanged.

### Experiment A — Tweedie head (p-sweep)

```bash
# Train mamba_global with Tweedie NLL; sweep p ∈ {1.1, 1.2, 1.3, 1.5}
uv run python scripts/run_mamba_ablation.py --config configs/exp_A_p1.1.yaml
uv run python scripts/run_mamba_ablation.py --config configs/exp_A_p1.2.yaml
uv run python scripts/run_mamba_ablation.py --config configs/exp_A_p1.3.yaml
uv run python scripts/run_mamba_ablation.py --config configs/exp_A_p1.5.yaml
```

Loss function: Tweedie NLL in log-space (`m5_baselines/losses.py`).
Config keys: `loss.type: tweedie`, `loss.tweedie_p: <p>`.
Stage-2 reconciliation disabled (`models.mamba_recon.enabled: false`).

### Experiment B — Composite Stage-2 loss

```bash
# Update tweedie_p in exp_B_composite.yaml to the best p from Exp A, then:
uv run python scripts/run_mamba_ablation.py --config configs/exp_B_composite.yaml \
    --calibrate-lambda
```

Loss: `L = tweedie_nll(bottom) + λ * Σ_l w_l * MSE(level-l aggregates)`.
The `--calibrate-lambda` flag logs `‖∇tweedie‖ / ‖∇recon‖` before epoch 1
to suggest a numerically balanced λ.
Config key: `models.mamba_recon.recon_method: composite_tweedie`.

### Experiment C — Features + Tweedie

```bash
uv run python scripts/run_mamba_ablation.py --config configs/exp_C_feat_tweedie.yaml
```

Best-p Tweedie loss with the 22 SSM-safe feature columns (mamba_feat variant).

### Experiment D — Static identity conditioning

```bash
uv run python scripts/run_mamba_ablation.py --config configs/exp_D1.yaml  # per-series affine
uv run python scripts/run_mamba_ablation.py --config configs/exp_D2.yaml  # embedding bias
uv run python scripts/run_mamba_ablation.py --config configs/exp_D3.yaml  # FiLM selectivity
```

Each conditioning type is independently toggleable. All are zero/identity
initialized so training starts from the unconditioned model's behavior.

| Config | Type | Where injected |
|---|---|---|
| `exp_D1.yaml` | `per_series_affine` | per-item scalar ×z + b on head output |
| `exp_D2.yaml` | `embedding_bias` | item/dept/cat emb → input projection |
| `exp_D3.yaml` | `film_selectivity` | static s → Δ/B/C inside SelectiveSSM |

### Experiment E — LightGBM + MinTrace baseline

```bash
# Requires LightGBM forecasts from run_pipeline.py first
uv run python scripts/run_pipeline.py        # produces lightgbm_forecasts.csv

# Apply offline MinTrace reconciliation
uv run python scripts/run_lgbm_mint.py --method ols
uv run python scripts/run_lgbm_mint.py --method wls_struct
```

Offline post-hoc MinTrace via `hierarchicalforecast.methods.MinTrace`.
Output: `artifacts/seed_{seed}/lgbm_mint_{method}_{forecasts,wrmsse}.{csv,json}`.

### Experiment results table

| Experiment | Model | Loss | Conditioning | WRMSSE |
|---|---|---|---|---|
| Baseline | mamba_global (MSE) | MSE | — | TBD |
| A | mamba_global (Tweedie p=1.1) | Tweedie | — | TBD |
| A | mamba_global (Tweedie p=1.2) | Tweedie | — | TBD |
| A | mamba_global (Tweedie p=1.3) | Tweedie | — | TBD |
| A | mamba_global (Tweedie p=1.5) | Tweedie | — | TBD |
| B | mamba_recon_composite_tweedie | Tweedie+Level-MSE | — | TBD |
| C | mamba_feat (Tweedie best-p) | Tweedie | — | TBD |
| D1 | mamba_global + per_series_affine | Tweedie | per-series scale+bias | TBD |
| D2 | mamba_global + embedding_bias | Tweedie | item/dept/cat emb | TBD |
| D3 | mamba_global + film_selectivity | Tweedie | FiLM Δ/B/C | TBD |
| E | LightGBM + MinT-OLS | — | — | TBD |

Replace TBD with actual values after running each experiment.

---

## Known gaps / not yet reconstructed

A previous loss of source files affected several model files; the Mamba
family above has been fully restored. The following were **not** part of
that restoration — `artifacts/` still holds forecasts/results from when they
last ran, but the source is currently missing:

- `m5_baselines/models/s4_feat.py` — feature-augmented S4 (analogous to `mamba_feat.py`). Historical output: `artifacts/s4_feat_*`.
- `m5_baselines/models/nbeats_full.py` — full-hierarchy N-BEATS variant. Historical output: `artifacts/nbeats_full_*`.
- Possible minor accompanying tweaks to `s4_global.py` / `nbeats.py`.
- `scripts/run_multiseed_benchmark.py` and `scripts/validate_ets_mint.py` — referenced by historical artifacts but no longer present; `scripts/aggregate_seeds.py` (present, see above) covers multi-seed aggregation.

**Deliberate additions** beyond the original `run_mamba_ablation.py`: the
`--seed` and `--artifacts-dir` CLI flags (and the `artifacts/seed_{seed}/`
output layout) were added during reconstruction so the script lines up with
`aggregate_seeds.py` and the existing `artifacts/seed_{42,1,7}/` directories.
The pre-loss version may have hardcoded `artifacts/` and seed 42.

---

## Assumptions and design decisions

| Decision | Value | Justification |
|---|---|---|
| Subset | CA_1 only | 3,049 series; all 12 M5 hierarchy levels populated; full pipeline in ~15 min |
| Lags | ≥ 28 (horizon) | Avoids test-period leakage in direct multi-step forecasting |
| WRMSSE weights | Recomputed on subset | Full-dataset weights would give meaningless scores for a subset |
| LightGBM loss | Tweedie (power=1.1) | Zero-inflated sparse demand; used by 1st-place M5 solution |
| ETS seasonal periods | 7 | Weekly seasonality dominates retail demand |
| LSTM clusters | By `dept_id` | 7 stable clusters; avoids instability of k-means on short series |
| MinTrace variant | WLS-structural | Diagonal W = per-series in-sample error variance; tractable for 3 k+ series |

---

## Output files

```
artifacts/
  benchmark_results.csv          # Overall WRMSSE / RMSSE per model (non-SSM baselines)
  benchmark_results.md           # Human-readable Markdown table
  dm_tests.csv                   # Diebold-Mariano pairwise significance
  lgbm_feature_importance.csv    # LightGBM feature gain/split ranking
  {model}_forecasts.csv          # Point forecasts: series_id, date, point_forecast, lower, upper
  {model}_per_series_rmsse.csv   # Per-series RMSSE at all 12 hierarchy levels

  seed_{42,1,7}/                 # Per-seed Mamba ablation output (run_mamba_ablation.py --seed N)
    mamba_{global,feat}_weights.pt
    {variant}_forecasts.csv
    {variant}_per_series_rmsse.csv
    mamba_ablation_results.{csv,md}
    mamba_ablation_dm_tests.csv

  multi_seed_leaderboard.{csv,md}    # aggregate_seeds.py: mean ± std WRMSSE per model across seeds
  multi_seed_level_wrmsse.{csv,md}   # aggregate_seeds.py: per-level mean ± std for representative models
  multi_seed_dm_tests.{csv,md}       # aggregate_seeds.py: seed-robust DM significance

data/processed/
  S_matrix.npz                   # Sparse summing matrix (n_all × n_bottom)
  series_ordering.json           # Canonical series ordering (reused by all models)
  hierarchy_levels.json          # Series IDs per level
  features.parquet               # Cached feature set
```
