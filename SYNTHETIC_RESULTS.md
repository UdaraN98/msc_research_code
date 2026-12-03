# P1 — Synthetic stride-aliasing study

**2026-12-03 · commit `b463ff2` code · MLP direct multi-step forecaster · 3 seeds ·
periods 7 / 12 / 24 · 3,000 gradient steps per configuration · CPU, 13 min**

Reproduce: `uv run python scripts/synthetic_phase_lock.py` → `artifacts/synthetic/`.

## Setup

200 Poisson series share one calendar-anchored, asymmetric seasonal profile of
period P (as M5 items share weekdays). A direct multi-step MLP (context
L = 2H…4P, horizon H) is trained on windows sampled at stride s, with or
without horizon-aligned phase covariates (one-hot phase of each target step,
the analogue of the M5 calendar covariates). Every configuration gets the
**same 3,000 gradient steps**, so stride changes which windows exist, not how
much training happens. Each model then forecasts from P inference origins, one
ending on every phase. Error is relative RMSE against the noise-free mean.

Theory (`m5_baselines/phase_lock.py`): training contexts end on only P/g of the
P phases, g = gcd(s, P), and an inference context is offset from the trained
set by (e − L) mod g.

## Result 1 — error is a monotone function of g

Mean relative RMSE per model (averaged over its P inference origins), no
covariates:

| P | g=1 | 2 | 3 | 4 | 6 | 8 | 12 | 24 |
|---|---|---|---|---|---|---|---|---|
| 7  | **0.066** | | | | | | | g=7: **0.397** |
| 12 | **0.071** | 0.123 | 0.164 | 0.202 | 0.254 | | 0.337 | |
| 24 | **0.076** | 0.093 | 0.116 | 0.137 | 0.171 | 0.210 | 0.262 | 0.357 |

A stride coprime with the period is the only safe choice; every common factor
costs accuracy, roughly in proportion to how few phases training sees. At full
aliasing (g = P) the model is **5–6× worse** than at g = 1.

## Result 2 — at g = P the rotation is exactly the predicted one

At g = P, inference origins on the trained phase score like g = 1 (0.049–0.065).
Every other origin is badly wrong (0.36–0.48), and the measured rotation
(best circular shift of the aggregate forecast) equals `expected_offset` in
**100% of runs** across all three periods. The day-of-week correlation at
shift 0 is negative (−0.04 to −0.14). That is the same inverted weekly profile
that M5 CA_1 showed. This is the M5 bug reproduced from first principles.

For 1 < g < P the model must partly read the context (training covers several
phases), so the failure is real (0.16–0.25 at untrained phases) but not a clean
rotation: the prediction matches only ~44% of the time.

## Result 3 — covariates do not fix aliasing; they make partial aliasing worse

| P | covariates | g = 1 | 1 < g < P | g = P |
|---|---|---|---|---|
| 12 | off | 0.071 | 0.189 | 0.338 |
| 12 | on  | **0.057** | 0.234 | 0.331 |
| 24 | off | 0.076 | 0.165 | 0.357 |
| 24 | on  | **0.052** | 0.284 | 0.390 |

- **g = P:** covariates are inert. Every training window sees the identical
  covariate block, so they carry no information.
- **1 < g < P:** covariates make things **worse** (P = 24: 0.165 → 0.284). The
  model learns to read phase from the covariates, but only for the P/g phase
  patterns it trained on. At an unseen phase it gets an out-of-distribution
  covariate block and trusts it.
- **g = 1:** covariates help modestly (0.076 → 0.052).

This refutes the original hypothesis H3 ("covariates remove the dependence
when g < P"). **The fix is the stride; covariates are a refinement that is only
safe once the stride is coprime with the period.** On M5 the two were changed
together (stride 7→5 plus covariates, 1.282 → 0.4914), so this result predicts
that most of that gain is the stride. The M5 2×2 batch (`s5_nocov` vs
`s5_cov`, `s7_cov` vs `s7_nocov`) tests exactly that.

## Caveats

- One model family (MLP) and an idealised single-period profile. The M5 batch
  and the planned extra dataset carry the claim to real data and to SSM, LSTM
  and S4D models.
- Phase 0 predicted that stride 5 *without* covariates would collapse to a flat
  weekly profile. In this synthetic setting it does not (g = 1, no covariates,
  is near the best cell). The M5 `s5_nocov` cell settles it for M5.
- Multiple seasonalities (weekly + yearly) are not modelled here. The rule
  generalises to "stride coprime with every seasonal period the model must
  learn positionally", which has not yet been tested.
