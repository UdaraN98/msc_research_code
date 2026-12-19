# Pre-specification of the reviewer-requested experiments

Written 17 December 2026, **before any of these runs**. The commit that adds this
file is the time stamp. Analysis code: `scripts/confirmatory_check.py` (same commit).

## What had been seen when this was written

- All results in the paper and thesis drafts (M5 CA_1, NN5 and electricity on O1/O2).
- Smoke runs while testing the code, one seed (42) each: PatchTST on NN5 (stride 7
  without covariates at O4; stride 5 with covariates at O5), electricity (stride 24
  with covariates, O1) and M5 CA_1 (stride 5 with covariates, O1); a 2-epoch MLP on
  store TX_1 at O4 and on CA_1 with weekday-only covariates at O1.
- **Never scored by any model in this project:** NN5 O3, electricity O3, the nine
  other M5 stores at O1/O2, and M5 CA_1 at O4/O5.
- M5 CA_1 O3 is **not** used. The defect was found on it.

## Runs

Families: MLP, LSTM, S4D and, new here, a PatchTST-style Transformer (P). Same
training settings as before (10 epochs, fixed, held-out validation).

| # | Reviewer's request | Data and windows | Cells | Families | Seeds |
|---|---|---|---|---|---|
| A | Untouched window | NN5 O3 | s7, s5, s8, each none/cov | all four | 10 |
| B | Untouched window | Electricity O3 | s24, s12, s8, s25, s23, each none/cov | all four | 10 |
| C | More NN5 windows | NN5 O4, O5 | as A | all four | 10 |
| D | 5-10 electricity seeds | Electricity O1, O2 | as B | MLP, LSTM, S4D | 3 -> 10 |
| E | Transformer | NN5 O1, O2; electricity O1, O2; M5 CA_1 O1, O2 | as A; as B; s7, s7a, s5 none/cov | P | 10; 10; 5 |
| F | Weekday-only covariates | M5 CA_1 O1, O2 | s7_wd, s5_wd | all four | 5 |
| G | More M5 periods | M5 CA_1 O4, O5 | s7, s7a, s5 none/cov | all four | 5 |
| H | Other M5 stores | CA_2-4, TX_1-3, WI_1-3 (all nine), O1, O2 | s7, s7a, s5 none/cov | all four | 3 |
| I | Mamba, if GPU time allows | F at O1/O2; G at O4; H at TX_1 and WI_1, O1; electricity O1/O2 (s24, s25) | 2x2 (F: weekday-only) | Mamba | 3 (electricity 3 -> 5) |

The job list is `build_jobs()` in `scripts/fleet.py`. Runs are shared between the Mac
(MPS) and a rented GPU (CUDA); earlier checks put the difference between the two at
2e-4 WRMSSE or less. Which machine takes a run depends only on availability.

## Predictions

Primary, one per family and window. "Aliased" is s7 (M5, NN5) or s24 (electricity);
"coprime" is s5 (M5, NN5) or the mean of s23 and s25 (electricity). Error is WRMSSE
(M5) or mean RMSSE over all issue times (NN5, electricity).

- **P1.** Without covariates, aliased error > coprime error.
- **P2.** With covariates, aliased error > coprime error.

Secondary:

- **P3 (rotation).** In the stride-7 runs without covariates the best shift of the
  total equals the predicted one: -2 days for every M5 store and window; on NN5 the
  predicted shift for each issue day.
- **P4 (on-phase).** From the trained phase the aliased model is no worse than the
  coprime one without covariates: M5 s7a <= s5; NN5 and electricity on the trained
  issue time, s7 or s24 against coprime.
- **P5 (weekday-only).** With weekday-only covariates on M5, s7_wd is still worse
  than s5_wd, so the failure does not depend on the SNAP, event or month columns.
- **P6 (seed dependence).** On M5 the across-seed SD of the covariate effect is
  larger at s7 than at s5. Seen before on CA_1, not on NN5, so no prediction for NN5.

**No prediction** is made for the sign of the covariate effect at an aliased stride.
Proposition 2 says it is not determined by the training data.

## Test

- Exact one-sided sign-flip test on paired differences, over all 2^n sign patterns.
- Unit for A and B: the training seed (n = 10). Windows are never pooled to create
  more units.
- Unit for H: the **store** (n = 9). Each store's difference is averaged over its
  three seeds and two windows first.
- Confirmatory set: A, B and H, P1 and P2, four families: 3 x 2 x 4 = 24 tests,
  Holm-corrected together at 0.05. The smallest possible p is 1/1024 (A, B) and
  1/512 (H), so all 24 can pass only if essentially every unit agrees.
- Limits, to be stated with the results. Seeds measure training randomness on one
  window, not variation between windows. The nine stores share a calendar and the
  same items, so their errors are correlated; the store test is evidence that the
  effect is general across stores, not that they are nine independent samples.
- P3-P6 and rows C-G and I are reported as counts, means and SDs, without a claim of
  confirmation.
- Every run is reported. A prediction that fails is reported as failed in the paper
  and the thesis. A run is repeated only if it crashed.

## Addendum, 19 Dec 2026: series identity and the random-offset remedy (written before any run)

A review asked whether the random-offset remedy (each series' stride-7 grid shifted
by its own random offset) still works when the model knows which series it is
looking at, as DeepAR-style models with item embeddings do. Without identity the
network cannot tell a series' trained phase from the input alone, so it has to read
the phase from the context. With identity it could store each series' phase and
keep a per-series positional shortcut.

**Design.** MLP and LSTM with a learned 16-dimensional series embedding
(`conditioning.series_embedding`; concatenated to the input, at every step for the
LSTM). Store CA_1, windows O1 and O2, seeds 42, 1, 7. Cells: s7, s7r and s5, each
with and without covariates (configs `stride_*_emb_*.yaml`), 72 runs. They are
compared with the existing runs of the same cells without an embedding (same
seeds, windows and window draws).

**Prediction (P7).** Without covariates the remedy fails with an embedding:
mean WRMSSE of s7r_emb exceeds that of s5_emb by more than 0.10, in both families.
Without an embedding the gap is about 0.01 (MLP) and 0.01 (LSTM).
Decision rule per family, fixed now: gap <= 0.05 means the remedy survives; gap
> 0.10 means it fails; in between is reported as partial. Means are over the three
seeds and two windows. With three seeds no significance test is attempted; every
run is reported.

**Checks.** s7_emb should stay aliased (WRMSSE far above s5_emb, shift -2), and
s5_emb should be close to s5 without an embedding. No prediction is made for the
cells with covariates.
