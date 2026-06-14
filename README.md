# M5 Hierarchical Forecasting Baselines

Baseline non-SSM implementations for:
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

SSM/Mamba models and differentiable reconciliation are **not** implemented here — see `TODO` stubs.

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

> **To regenerate features** after changing `engineering.py`: delete `data/processed/features.parquet` then rerun.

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

## Extension points for SSM work

All extension points are marked with `# TODO` in the code:

- **`scripts/run_pipeline.py`**: add `MambaSSMModel` to `model_registry`; the model receives `S_matrix` directly for differentiable reconciliation.
- **`m5_baselines/models/base.py`**: `BaseModel` is the base class; SSM models should accept `S_matrix` in `__init__`.
- **`data/processed/series_ordering.json`**: the `bottom` and `all` lists define the canonical ordering — every model must produce forecasts in this order for the evaluator to aggregate correctly.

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
  benchmark_results.csv          # Overall WRMSSE / RMSSE per model
  benchmark_results.md           # Human-readable Markdown table
  dm_tests.csv                   # Diebold-Mariano pairwise significance
  lgbm_feature_importance.csv    # LightGBM feature gain/split ranking
  {model}_forecasts.csv          # Point forecasts: series_id, date, point_forecast, lower, upper
  {model}_per_series_rmsse.csv   # Per-series RMSSE at all 12 hierarchy levels
data/processed/
  S_matrix.npz                   # Sparse summing matrix (n_all × n_bottom)
  series_ordering.json           # Canonical series ordering (must be reused by SSM work)
  hierarchy_levels.json          # Series IDs per level
  features.parquet               # Cached feature set
```
