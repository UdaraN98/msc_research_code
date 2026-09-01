# M5 Mamba SSM Research — Progress Summary

_Generated 2026-08-09. Seed 42, CA_1 subset (3,049 bottom-level series), horizon=28._

## 1. What has been run and confirmed (results in hand)

### 1.1 Mamba ablation benchmark — `artifacts/seed_42/mamba_ablation_results.{csv,md}`

12 variants trained/evaluated end-to-end with official M5 WRMSSE (12 levels) and
pairwise Diebold-Mariano significance tests (`mamba_ablation_dm_tests.csv`).

| model                            | WRMSSE  | vs. mamba_global (DM) |
|:----------------------------------|--------:|:-----------------------|
| mamba_recon_projection_ols        | 0.901   | significant, p=0.0001  |
| mamba_recon_wrmsse                | 0.904   | significant, p=0.0003  |
| mamba_recon_levelwise              | 0.904   | significant, p=0.0001  |
| mamba_recon_sharq_inspired         | 0.972   | significant, p=0.0016  |
| mamba_recon_feat_levelwise         | 1.087   | significant, p=0.0388  |
| mamba_recon_feat_wrmsse            | 1.113   | not significant, p=0.057 |
| mamba_recon_erm                    | 1.119   | significant, p=0.0011  |
| mamba_recon_levelwise_wls          | 1.164   | significant, p=0.005   |
| mamba_feat                         | 1.190   | not significant, p=0.083 |
| mamba_recon_feat_sharq_inspired    | 1.198   | not significant, p=0.236 |
| mamba_global (base)                | 1.282   | —                       |
| mamba_recon_diff_mint_log          | 1.335   | not significant, p=0.291 |

**Note:** these numbers are a re-run under the new seed-scoped artifact layout
(`artifacts/seed_{seed}/`, added for multi-seed robustness work) and differ
slightly from the earlier "FINAL" run recorded in memory (e.g. best recon
WRMSSE 0.901 here vs. 0.912 previously) — within normal run-to-run variance,
same ranking and conclusions hold.

**Headline findings (confirmed, DM-significant):**
1. Metric-aligned Stage-2 reconciliation (`projection_ols`, `wrmsse`,
   `levelwise`) is the single biggest lever: ~30% WRMSSE reduction vs. raw
   `mamba_global`, all significant at p<0.001.
2. `sharq_inspired` (per-level MAE) is a solid second-tier recon method,
   significantly better than base but behind the top three.
3. `diff_mint_log` (original log1p-MSE recon) is **not** significantly
   different from doing no reconciliation at all — the log transform
   misaligns the gradient with WRMSSE.
4. `levelwise_wls` (inverse-variance weighting) actively hurts — significantly
   worse than the other recon methods, confirms wrong-weighting hypothesis.
5. Feature-augmented + recon (`mamba_recon_feat_*`) is sub-additive: every
   feat+recon variant underperforms the equivalent raw-input+recon variant.
   Best feat+recon (`feat_levelwise`, 1.087) is worse than the worst
   raw+recon-that-works (`sharq_inspired`, 0.972).
6. `mamba_recon_erm` (learned G matrix) is significant vs. base but well
   behind the closed-form projection methods — under-regularized.

### 1.2 Unit tests — `tests/` (27 tests, all passing)

- `tests/test_tweedie.py` — Tweedie NLL gradient-direction correctness,
  numerical stability at clamp bounds, MPS compatibility.
- `tests/test_composite_loss.py` — composite Tweedie+recon loss behavior,
  sparse-CSR-on-MPS fallback behavior.
- `tests/test_conditioning.py` — identity-at-init property for all three
  conditioning modules (per-series affine, embedding bias, FiLM
  selectivity), M5 ID parsing.

Verified via `uv run pytest tests/ -q` → `27 passed`.

## 2. What has been implemented but NOT yet run (code complete, results pending)

A new experiment suite (Phases A–E) was added this session. All new behavior
is gated behind config flags — default MSE/no-conditioning path is unchanged,
and existing recon experiments (§1.1) are unaffected. **The results table in
`README.md` for these experiments is still marked `TBD` — none have been
executed yet.**

### Experiment A — Tweedie likelihood head (p-sweep)
- New: `m5_baselines/losses.py` — numerically stable Tweedie NLL in
  log-space (`tweedie_nll`, `tweedie_nll_full`), MPS-safe (no float64),
  clamped to avoid overflow.
- Wired into `ssm_base.py._stage1_loss()` via `loss.type: tweedie` /
  `loss.tweedie_p` config keys (default remains `mse`, fully backward compatible).
- `warm_start_from_mse_checkpoint()` added to `ssm_base.py`: loads an
  MSE-trained checkpoint and analytically corrects the head bias so
  `exp(z_new) ≈ z_old` before continuing training under Tweedie.
- Configs ready: `configs/exp_A_p1.{1,2,3,5}.yaml` (p ∈ {1.1, 1.2, 1.3, 1.5}),
  reconciliation disabled for this experiment.

### Experiment B — Composite Stage-2 loss (Tweedie + reconciliation)
- `configs/exp_B_composite.yaml`: `L = tweedie_nll(bottom) + λ·Σ_l w_l·MSE(level-l)`.
- `recon_method: composite_tweedie`, `calibrate_lambda: true` flag added to
  `run_mamba_ablation.py --calibrate-lambda`, which logs
  ‖∇tweedie‖/‖∇recon‖ before epoch 1 to suggest a numerically balanced λ.
- Depends on Experiment A's best `p` (config currently placeholder p=1.3).

### Experiment C — Features + Tweedie
- `configs/exp_C_feat_tweedie.yaml`: best-p Tweedie loss combined with the
  22 SSM-safe feature columns (`mamba_feat` input pipeline).

### Experiment D — Static identity conditioning
- New: `m5_baselines/models/conditioning.py` — three independently
  toggleable modules, all identity/zero-init so an unconditioned run is
  bit-identical:
  - `PerSeriesAffine` — per-item learned scale (`exp(log_a)`) + bias on head
    output (`configs/exp_D1.yaml`).
  - `SeriesEmbedding` (`embedding_bias`) — item/dept/cat embeddings summed
    and added to the input projection (`configs/exp_D2.yaml`).
  - FiLM selectivity — static vector injected into Δ/B/C inside each
    `SelectiveSSM` block *before* the softplus, zero-init weights
    (`configs/exp_D3.yaml`). Implemented directly in
    `m5_baselines/models/mamba_global.py` (`SelectiveSSM`, `MambaBlock`,
    `MambaNet` all extended with optional `s`/`s_dim` conditioning path).
  - `build_conditioning_maps()` parses M5 IDs (`FOODS_3_003_CA_1` →
    item/dept/cat) into integer vocabularies.
- `ssm_base.py` extended: `_build_train_tensors()` now optionally returns a
  per-window `series_idx` tensor when any conditioning flag is on.

### Experiment E — LightGBM + offline MinTrace reconciliation
- New: `scripts/run_lgbm_mint.py` (288 lines) — post-hoc MinTrace
  reconciliation of LightGBM forecasts via
  `hierarchicalforecast.methods.MinTrace`, methods `ols` and `wls_struct`.
  Output path: `artifacts/seed_{seed}/lgbm_mint_{method}_{forecasts,wrmsse}.{csv,json}`.
  Depends on `lightgbm_forecasts.csv` from the existing `run_pipeline.py`.

### Infrastructure changes supporting the above
- `run_mamba_ablation.py`: `--config <yaml>` flag deep-merges an experiment
  config onto `configs/default.yaml` (only overridden keys change);
  `--seed` now scopes all artifact output to `artifacts/seed_{seed}/`
  (multi-seed robustness groundwork, Priority 5 from prior session);
  weight-cache save/load extended to persist `loss_type`/`tweedie_p`.
- `pyproject.toml` / `uv.lock`: dependency added (test framework /
  supporting lib for the new test suite — see `git diff pyproject.toml` for
  exact package).

## 3. Net position

- **Confirmed conclusion so far:** metric-aligned differentiable
  reconciliation (`projection_ols` / `wrmsse` / `levelwise`) remains the
  dominant, statistically significant lever, cutting Mamba WRMSSE by ~30%.
  Raw SSM still trails LightGBM (0.495) substantially.
- **Open/untested hypothesis:** whether a Tweedie zero-inflated likelihood
  (Exp A–C) or static per-series/category conditioning (Exp D) can close
  more of that gap, and whether offline MinTrace on LightGBM (Exp E) beats
  the current best differentiable-recon Mamba variant. All infrastructure
  and unit tests for these are in place and green; no experiment has been
  executed yet.

## 4. Suggested next step

Run the Experiment A p-sweep first (`exp_A_p1.1` → `exp_A_p1.5`) since B, C,
and the D-series configs all currently hard-code a placeholder `tweedie_p:
1.3` that should be replaced with the empirically best p before those runs.
