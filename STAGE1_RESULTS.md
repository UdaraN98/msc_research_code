# Stage-1 retrain (Experiment G) — phase fix + known-future covariates

**Seed 42 · CA_1 · full 28-day horizon · 429 min training**

## Result

| model | WRMSSE | Level_1 | Level_4 | Level_10 |
|---|---|---|---|---|
| **mamba_global + phase fix** | **0.4896** | 0.2941 | **0.4031** | **0.7868** |
| lightgbm (48 engineered features) | 0.4946 | **0.2907** | 0.4188 | 0.7947 |
| clustered_lstm | 0.7601 | 0.7298 | 0.7394 | 0.8043 |
| F2 treescan *(previous best)* | 0.8510 | 0.8659 | 0.8704 | 0.8025 |
| mamba_global *(as published)* | 1.2821 | 1.4982 | 1.4333 | 0.8306 |
| nbeats | 1.6016 | 1.9528 | 1.8433 | 0.8396 |
| ets_mint | 2.5895 | 0.4915 | 4.3079 | 1.4441 |

**1.2821 → 0.4896, a 62% reduction**, from two changes: breaking the weekly
phase lock (`stride` 7 → 5) and supplying horizon-aligned calendar covariates.

## Significance (Diebold-Mariano)

| comparison | DM | p | verdict |
|---|---|---|---|
| phase-fix vs lightgbm | −1.556 | 0.1198 | **not significant** — parity, not a win |
| published vs phase-fix | +8.559 | ~0 | phase-fix better, **highly significant** |

The correct claim is **parity with LightGBM**, reached with raw sales plus 15
calendar covariates rather than 48 engineered features. The improvement over
the original SSM is unambiguous.

## Configuration

```
stride: 5                    # coprime with 7 — breaks the phase lock
future_covariates: enabled   # 15 dims: dow one-hot, snap, 4 event flags, month sin/cos
include_aggregates: true     # 11 distinct aggregates, oversampled x25 (8.3% of series)
epochs: 30                   # NOTE: converged by ~epoch 15
```

## The covariates are doing the work

Zeroing the covariate head at inference (weights otherwise identical):

| | WRMSSE | Level_1 | bias | forecast std (actual 927) |
|---|---|---|---|---|
| covariate head active | **0.4896** | 0.2941 | +1.3% | 943 |
| covariate head zeroed | 3.5197 | 4.6363 | −80.5% | 204 |

Once `stride=5` removes the positional shortcut, the calendar covariates are
the *only* channel through which the network can express weekly seasonality —
so it depends on them completely. That is the intended design, but it means
the covariate path must never silently fail. It did, twice; see below.

## Two silent-failure modes found and fixed

1. **Covariate table did not span the horizon.** Built in `fit()` from
   train+val, it was then asked for test dates and *clamped* every horizon day
   onto the last training row — all 28 days reporting one weekday. `rows_for`
   now raises; `extend()` folds in the horizon's calendar (legitimate: calendar
   is deterministic and known in advance).
2. **The first saved forecasts were stale.** The training process imported
   `ssm_base.py` at launch, before that fix landed, so `predict()` at the end
   of the run still used the clamping path and scored **1.3029**. Re-predicting
   with the fixed code gives **0.4896**. The weights were never at fault.

Both produced plausible-looking numbers, which is what made them dangerous.

## Caveats

- **Single seed.** Seeds 1 and 7 not yet run.
- **Converged early.** Loss was flat from ~epoch 15 (0.01698 at epochs 28-30),
  so ~3.5 h of the 7.15 h bought nothing measurable. Future seeds can likely
  use 15 epochs. There is still no validation metric in the training loop,
  which is why this can only be inferred from training loss.
- **CA_1 level degeneracy** (levels 1/2/3, 4/6/8, 5/7/9, 10/11/12 collapse)
  still means 25% of WRMSSE rests on a single series.
