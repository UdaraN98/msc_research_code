# M5 Hierarchical Forecasting Baselines

Implementations for:
> **"Benchmarking Structured State-Space Models for Hierarchical Retail Demand Forecasting on the M5 Dataset"**  
> PGDip Research — Udara Nilupul

---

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
