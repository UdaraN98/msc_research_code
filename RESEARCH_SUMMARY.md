# Research summary: State space models for hierarchical retail forecasting, and stride aliasing

*Self-contained summary of the project as of 8 December 2026 (updated after an
external review the same evening). All 24 M5 Mamba development runs are complete; the held-back final-window runs
are still outstanding.*

---

## 1. Context

- **Degree.** MSc by research, thesis due about May 2027.
- **Paper.** A Q1 journal paper is in preparation (target: *International
  Journal of Forecasting*).
- **Compute.** All experiments run on one Apple-silicon laptop (PyTorch, MPS
  backend). No CUDA.
- **Thesis title.** *Selective State Space Models for Hierarchical Retail Demand
  Forecasting: Stride Aliasing, Calendar Covariates and Reconciliation.*
- **Paper title.** *Stride Aliasing in State Space Forecasters: A Positional
  Shortcut, a Calendar-Covariate Interaction and a Forecast-Level Detection
  Test.*

### Research questions

| RQ | Question |
|---|---|
| RQ1 | Can state space models (S4D, Mamba) match strong forecasters (LightGBM) on hierarchical retail demand? |
| RQ2 | How does *stride aliasing* in windowed training affect deep forecasters? Why don't calendar covariates fix it, and how can it be detected? |
| RQ3 | Does hierarchical reconciliation (post-hoc or trainable) improve a deep forecaster on a single-store hierarchy? |
| RQ4 | What silent failure modes threaten such experiments, and what safeguards prevent them? |

---

## 2. Data and setup

### Datasets

| Dataset | Description | Period | Horizon |
|---|---|---|---|
| **M5, store CA_1** | Walmart daily item sales. 3,049 items; 12-level hierarchy, 9,180 series. | P = 7 | 28 days |
| **UCI Electricity** | Hourly load of 100 Portuguese clients. | P = 24 | 24 h |
| **NN5** | Daily cash withdrawals at 111 ATMs (Monash/Zenodo). | P = 7 | 28 days |
| **Synthetic** | Poisson series with a shared seasonal profile. | P = 7, 12, 24 | — |

- **Why one store.** M5 is limited to CA_1 for compute reasons.
- **Hierarchy caveat.** CA_1's 12 levels collapse to 4 distinct groups (store
  total, 3 categories, 7 departments, 3,049 items). Only 11 aggregate series are
  distinct, and 25% of WRMSSE is one series.

### Evaluation

- **Rolling origins.** Two development origins are used for all design
  decisions:
  - O1: test window 29 Feb – 27 Mar 2016;
  - O2: test window 28 Mar – 24 Apr 2016.

  The final window O3 (25 Apr – 22 May 2016, d_1914–1941) is the M5
  **public-leaderboard (validation)** window, not the private evaluation window
  (d_1942–1969, whose labels are not in the Kaggle release). It is held back
  from stride-study decisions, but the RQ1/RQ3 results were produced on it, so it
  is a *previously seen* window. Only the NN5 final origin is truly unseen.
- **Validation.** Training windows end before the validation window. Every
  experimental cell trains for a fixed 10 epochs. Early stopping was rejected
  because it confounded comparisons between cells.
- **Metric.** WRMSSE (the M5 metric), with weights recomputed within CA_1, so it
  is not comparable to the M5 leaderboard. Electricity and NN5 use mean RMSSE.
- **Significance.**
  - An exact-metric circular block bootstrap of the WRMSSE difference (7-day
    blocks), so the point estimate always equals the reported difference.
  - Effects are pooled across (origin, seed) pairs with sign and Wilcoxon tests,
    and Holm-adjusted for multiple comparisons.
  - A Diebold–Mariano test on bottom-level errors disagrees with WRMSSE, and
    the disagreement is itself a finding: item levels differ by only 6% between
    stride 7 and stride 5 (RMSSE 0.837 vs 0.790), while the store total differs
    2× (1.59 vs 0.82). Aliasing is mainly an aggregate-seasonality failure.
    Per-level RMSSE is reported alongside WRMSSE.
- **Phase fingerprint.** The circular shift of the aggregate forecast that best
  correlates with the actuals, reported modulo 7 on {−3…3}. 0 means correctly
  phased. (It has no null distribution yet; see the detection-test to-do.)
- **Seeds.** 42, 1 and 7.

### Models

- **Shared framework.** All neural models share one direct multi-step framework:
  - 56-step context, all H outputs emitted at once, per-slot output biases;
  - an optional zero-initialised calendar-covariate head, shared across output
    slots;
  - AdamW, learning rate 1e-3, cosine schedule, batch size 256.
- **Model families:**
  - Mamba (selective SSM; pure-PyTorch sequential scan);
  - S4D;
  - LSTM;
  - MLP;
  - a PatchTST-style transformer (implemented, not yet run).
- **Baselines:**
  - LightGBM (48 engineered features, Tweedie loss, M5-winner hyperparameters);
  - ETS + MinTrace;
  - clustered LSTM (one per department);
  - N-BEATS.

---

## 3. Stride aliasing: the core study

### What stride aliasing is

Training windows are cut every *s* steps. If *g* = gcd(*s*, *P*) > 1, training
contexts end on only *P/g* of the *P* seasonal phases.

- **Prior work.** This phase-support arithmetic, and the coprime-stride fix, were
  published by Saleem et al. (2026, MDPI *Forecasting* 8(6):124) for linear,
  tree and MLP models.
- **Our contribution.** What happens inside deep direct multi-step models, why
  calendar covariates fail, and how to detect the failure.

### How it was found

As first trained (stride 7, no calendar input), Mamba scored 1.282 WRMSSE against
LightGBM's 0.495.

- Its store-total forecast was **two days out of phase**: it peaked on Mon/Tue,
  while actual sales peak on Sat/Sun.
- The predicted offset was (history length − context length) mod 7 =
  (1731 − 56) mod 7 = 2. It matched the measured shift exactly.

### Theory (paper §3)

**Proposition 1: underspecification.** Under full aliasing (g = P), two
forecasters attain the minimum training loss and agree on every training window:
- one reads the phase from its input;
- one memorises the season by output position.

The data cannot tell them apart. If the network learns the positional one, a
forecast from an untrained phase is the true seasonal profile rotated by the
offset δ = (e* − e0) mod g. For windows anchored at the series end (as in Darts),
δ = (e* − T + H) mod g. An immediate forecast is then on-phase, so the failure
shows only in backtests.

**Proposition 2: identifiability of covariate effects.** The covariate head is
shared across slots and each slot keeps its own bias, so slot h outputs
b_h + v_phase, a two-way (slot × phase) additive model. In training, slot h meets
only the phases h + Φ.
- The bipartite slot–phase graph has **g connected components**.
- The covariate effects are identified only if g = 1.
- If g > 1, there are g − 1 free constants that the training loss never
  constrains.

**Corollary.** An off-phase forecast depends on exactly those unconstrained
constants. Under aliasing, the covariate effect is therefore set by the
optimisation path (random initial output biases, AdamW's preconditioning,
co-adaptation with the backbone), not by data. Weight decay (1e-4 at lr 1e-3)
pulls them toward zero only negligibly.

**Testable predictions.**
1. Under aliasing the covariate effect *may* vary across seeds; with a coprime
   stride it should be stable. Non-identification permits this but does not
   force it. Observed for Mamba on M5 (SD ratio 11.8); **not** observed for
   MLP/LSTM/S4D on NN5 (ratio < 1, effect ≈ 0 and stable).
2. **Sharp prediction:** from an *on-phase* origin (δ ≡ 0) the forecast does not
   involve the free constants, so the covariate effect must be seed-stable even
   at g = P. **Confirmed** by the phase-aligned control (SD 0.145 → 0.008).
3. Connection to known theory: Prop. 2 is the classical connectedness result
   for two-way additive (unbalanced) designs. Effects are estimable only within
   connected components (Bose; Searle, *Linear Models for Unbalanced Data*;
   Weeks & Williams 1964; cf. the AKM connected-set identification in labour
   economics). To cite in the paper.

### Results: synthetic (MLP, fixed 3,000 gradient steps, 3 seeds)

Relative RMSSE at P = 24, no covariates:

| g | 1 | 2 | 3 | 4 | 6 | 8 | 12 | 24 |
|---|---|---|---|---|---|---|---|---|
| RMSSE | 0.076 | 0.093 | 0.116 | 0.137 | 0.171 | 0.210 | 0.262 | 0.357 |

- **Rotation.** At g = P the rotation matches the prediction in **100%** of runs.
  Under partial aliasing it matches in about 40%.
- **Covariates.**
  - At g = P they make error 9% worse (0.357 → 0.390).
  - Under partial aliasing they make it worse (0.165 → 0.284).
  - At g = 1 they help (0.076 → 0.052).

### Results: M5 Mamba 2×2 (WRMSSE; seeds 42 / 1 / 7)

| Cell | O1 | O2 | Phase shift |
|---|---|---|---|
| Stride 7, no covariates | 1.365 / 1.381 / 1.355 | 1.348 / 1.353 / 1.351 | **−2 in every run** |
| Stride 7, covariates | 1.633 / 1.614 / 1.291 | 1.574 / 1.552 / 1.289 | −3 / −2 / −3 and −3 / −2 / −2 (the logged "+4" is −3 mod 7) |
| Stride 5, no covariates | 0.828 / 0.852 / 0.844 | 0.817 / 0.826 / 0.810 | 0 |
| Stride 5, covariates | 0.570 / 0.588 / 0.589 | 0.585 / 0.543 / 0.551 | 0 |

- **Stride effect.** Stride 7 → 5 without covariates lowers WRMSSE by 0.51–0.54
  (≈ −39%) on every pair, each significant.
- **Covariate effect, Δ WRMSSE (headline):**

| | Seed 42 | Seed 1 | Seed 7 |
|---|---|---|---|
| Stride 7, O1 | +0.268 | +0.233 | **−0.064** |
| Stride 7, O2 | +0.225 | +0.199 | **−0.062** |
| Stride 5, O1 | −0.258 | −0.264 | −0.254 |
| Stride 5, O2 | −0.232 | −0.283 | −0.259 |

- **At stride 7 the sign flips with the seed.** Each value is significant in its
  own direction.
- **At stride 5 the effect is consistently beneficial.** This is exactly
  Proposition 2's prediction.

### Phase-aligned control (new, 8 Dec; review point 2)

Every trained stride-7 Mamba model was re-forecast with the **same weights** from
a context trimmed by δ = 2 days, so it ends on the phase the training windows
ended on. All cells are scored on the first 26 test days. The trim costs 2 days
of recency, which biases against the aligned model.
(`scripts/aligned_control.py`, `artifacts/stride_study/aligned_control.md`)

| Effect (Δ WRMSSE) | Off-phase | On-phase |
|---|---|---|
| Covariates at stride 7: mean (across-seed SD) | +0.14 (0.145) | −0.014 (0.008) |
| Stride 7 − stride 5, no covariates | ≈ +0.5 | **−0.25** |
| Stride 7 − stride 5, covariates | ≈ +0.8 | ≈ 0 |

- Stride-7 WRMSSE falls from 1.34–1.58 to 0.51–0.58 with the same weights.
- **The whole stride penalty is off-phase.** On-phase, the positional stride-7
  model beats the stride-5 model without covariates, and the two strides tie
  with covariates. Aliasing does not make the model worse at its trained phase;
  it makes forecasts from the other phases wrong.
- **The seed dependence vanishes on-phase**, as Cor. 1 predicts.
- Reframes the risk as a **deployment** risk: retrained weekly but forecasting
  daily (6 of 7 origins off-phase), or backtests without retraining.

### NN5 replication of the on-phase/off-phase contrast
- On NN5 the start-anchored stride-7 grid already ends on the test-week Monday (offset 0), so the `s7a` cells are byte-identical to `s7`. That is a coincidence of series length, not a bug.
- The all-issue-day evaluation already contains the contrast:

| Family | s7: trained day | s7: other 6 days | s5 no-cov | s5 cov |
|---|---|---|---|---|
| MLP | 0.614 / 0.613 (cov) | 1.142 / 1.102 | 0.640 | 0.601 |
| LSTM | 0.615 / 0.617 | 1.195 / 1.201 | 0.854 | 0.621 |
| S4D | 0.634 / 0.615 | 1.208 / 1.168 | 0.870 | 0.620 |

- The M5 result replicates on a second dataset with 3 more families: on-phase, stride 7 matches or beats coprime stride 5. The penalty is entirely off-phase.
- On the trained day, the covariate effect is ≈ 0 for every family.
- To do: put this in paper §5 (NN5) and thesis Ch. 5.

### Dispersion with the seed as the unit (new, 8 Dec; review point 3)

O1 and O2 reuse seeds, so the independent units are 3 seeds, not 6 pairs.
(`scripts/covariate_dispersion.py`, `artifacts/stride_study/covariate_dispersion.md`)

| Dataset / model | SD aliased | SD coprime | Ratio | Exact perm. p |
|---|---|---|---|---|
| M5 / Mamba | 0.171 | 0.014 | 11.8 | 0.05 (minimum attainable) |
| NN5 / LSTM | 0.014 | 0.032 | 0.42 | 1.0 |
| NN5 / MLP | 0.011 | 0.018 | 0.60 | 0.90 |
| NN5 / S4D | 0.015 | 0.023 | 0.68 | 1.0 |

A seed's effect at O1 predicts its effect at O2 (r ≈ 0.95–1.0) even though the
origins train on different data, so the seed, not sampling noise, sets it.

### Mechanism (switching covariates off at inference, weights unchanged)

- **Stride 5.**
  - Switching them off costs +0.33 to +0.40 WRMSSE (6/6 runs).
  - The covariate term tracks the weekly pattern the backbone leaves out
    (correlation 0.92–0.96).
  - So the covariates carry the season.
- **Stride 7.**
  - Switching them off moves every run toward the no-covariate model: it
    improves the 4 runs where covariates hurt (seeds 42, 1; 10–52% of the gap)
    and worsens the 2 where they helped (seed 7).
  - The calendar term is uncorrelated with the error where covariates hurt
    (|r| ≤ 0.12) and weakly aligned where they helped (r = 0.31–0.36).
  - Most of the effect, in either direction, arises during training.

### Results: NN5 (mean RMSSE, 2 origins × 3 seeds)

| Cell (g) | MLP | LSTM | S4D |
|---|---|---|---|
| Stride 7 (7): none → covariates | 1.084 → 1.047 | 1.132 → 1.138 | 1.145 → 1.108 |
| Stride 14 (7): none → covariates | 1.122 → 1.096 | 1.170 → 1.161 | 1.184 → 1.169 |
| Stride 5 (1): none → covariates | 0.640 → **0.601** | 0.854 → **0.621** | 0.870 → **0.620** |
| Stride 8 (1): none → covariates | 0.698 → **0.627** | 0.928 → **0.643** | 0.940 → **0.666** |

- **Aliased strides** stay at about 1.1 with or without covariates.
- **Coprime strides** reach about 0.6, and covariates help by up to 30% there.
- **Covariates never repair aliasing**, on any family.

### Prevalence

- **Libraries.**
  - None of 6 major libraries uses an aliased stride by default.
  - neuralforecast's Auto* tuners search `step_size ∈ {1, h}` in 30/36 classes.
  - Vertex AI recommends stride 7 to target a weekday.
- **Published work and code.** 12 verified cases trained with aliased strides,
  8 of them in energy. They include:
  - the popular PyTorch DeepAR `stride_size=24` recipe and its descendants;
  - epftoolbox;
  - BuildingsBench fine-tuning;
  - Favorita Kaggle kernels with Wednesday-only origins.
- **Caveat.** Some cases align training with the deployment phase on purpose
  (day-ahead), which is legitimate. Phase coverage is "rarely discussed and
  usually undocumented", not "unrecognised".

---

## 4. Other thesis results

### RQ1: Mamba vs baselines

Final window O3 (historical protocol):

| Model | WRMSSE |
|---|---|
| **Mamba, stride 5 + covariates (3 seeds)** | **0.491 ± 0.004** |
| LightGBM (48 features) | 0.495 (no significant difference; p = 0.88, seed 42) |
| ETS + MinT (corrected) | 0.576 |
| N-BEATS (corrected, 3 seeds) | 0.791 ± 0.08 |
| Mamba as first trained (stride 7) | 1.282 |

Development windows (WRMSSE):

| Model | O1 | O2 |
|---|---|---|
| Mamba (stride 5 + covariates), 3 seeds | 0.582 ± 0.011 | 0.560 ± 0.022 |
| LightGBM | 0.638 ± 0.017 | **0.485 ± 0.023** |
| ETS + MinT | 0.620 | 0.556 |
| Clustered LSTM | 0.824 | 0.764 |
| N-BEATS | 0.834 | 0.796 |

- **vs LightGBM: parity on average.** Mamba is ahead at O1 on all 3 seeds (none significant, p = 0.19–0.42); LightGBM is ahead at O2 on all 3 (each significant). Pooled Δ = +0.009, sign p = 1.0.
- **vs ETS + MinT:** tie.
- **vs clustered LSTM and N-BEATS:** Mamba is significantly better on every pair.
- No SSM had previously been evaluated on M5, as far as the literature check
  found.

### RQ3: Reconciliation on CA_1 (O3, Mamba backbone, 3 seeds)

| Method | WRMSSE | Verdict vs bottom-up |
|---|---|---|
| Bottom-up | 0.491 | — |
| `wls_var` | 0.488 | tie |
| `mint_shrink` | 0.540 | not significant |
| `wls_struct` | 0.632 | significantly worse |
| `ols` | 0.741 | significantly worse |
| 7 trainable (Stage-2) losses | 0.865 – 1.804 | all significantly worse |

- An earlier "−30% from trainable reconciliation" was an artefact: the Stage-2
  losses were partly undoing the phase rotation of a defective backbone.
- The result is reported as CA_1-specific (only 11 distinct aggregates).

### RQ4: Silent failures found and fixed

- A results table assembled from several code states.
- Shared process state silently changing a result by 17%.
- NaN forecasts scored as blanks.
- A half-trained model reported as ready.
- Covariate tables clamped to the wrong dates.
- Stale code in a running process.
- Three broken baselines:

| Baseline | Defect | Before | After |
|---|---|---|---|
| ETS | Forecasts written under the wrong item IDs | 2.589 | 0.576 |
| N-BEATS | MAE default loss, and "epochs" passed as optimiser steps | 1.602 | 0.791 |
| Clustered LSTM | Forecast the validation window, labelled as test | 0.760 (O3, invalid) | 0.82 (O1) / 0.76 (O2) |

- Validation that wasn't held out.
- Early stopping confounding comparisons between cells.
- Edits to a running batch script corrupting it.
- Untracked outputs dirtying the provenance.

**Safeguards:** one process per run, frozen per-commit checkouts, provenance
manifests, loud failure on NaN, and a held-back final window. The test suite has
612 tests.

---

## 5. Findings by novelty

**New (paper):**
1. The positional shortcut / underspecification (Prop. 1).
2. Exact rotation and its anchoring dependence.
3. **The stride penalty is entirely off-phase** (phase-aligned control): with the
   same weights, an on-phase stride-7 model is as good as or better than a
   coprime one. Aliasing is a *deployment-phase* failure, not a worse model.
4. **The covariate effect is not identified under aliasing (Prop. 2).** From an
   on-phase origin it is seed-stable (SD 0.008); off-phase it is not (SD 0.145,
   sign flips across seeds for Mamba on M5). With a coprime stride it is
   consistently beneficial. Covariates never repair aliasing (M5 + NN5, 4
   families). This is the headline. Prop. 2 is to be presented as an instance
   of the classical connectedness theorem for two-way additive designs.
5. The mechanism split: inference path vs training path.
6. Aliasing is mainly an aggregate-seasonality failure (per-level breakdown);
   this explains why bottom-level tests miss it.
7. Prevalence evidence.
8. A detection tool (`scripts/audit_phase.py`). To become a proper test: a
   phase-stratified backtest with calibrated size and power (to do).

**Not ours:**
- the gcd phase-support arithmetic;
- the coprime-stride fix;
- the dose–response at P = 24 (Saleem et al. 2026).

**Thesis-level:**
- Mamba ≈ LightGBM, a first on M5 to our knowledge;
- the reconciliation negative result, with the bug-compensation explanation;
- the methodological pitfalls;
- the reproducibility catalogue.

---

## 6. Status and next steps

- **Writing.**
  - Thesis chapters 2–7 are drafted (LaTeX, about 47 pages). Chapters 1, 8 and 9
    come after the freeze.
  - The paper has an abstract, theory with proofs, design, and partial results.
- **Experiments still to run** (reordered after the 8 Dec review):
  1. Phase-aligned control at training time (`grid_anchor: end`, cells
     `s7a_*`), count- and step-matched cells (incl. new `s5_nocov_cm`), and
     stride 1, on the fast families (M5 + NN5).
  2. More seeds on the headline cells: fast families to 10, Mamba to 5.
  3. Electricity all-hour evaluation (the only real-data test of partial
     aliasing; if it slips, restrict partial-aliasing claims to synthetic).
  4. Phase-stratified detection test (code + synthetic size/power calibration),
     and an audit of N-BEATS and the clustered LSTM with it.
  5. Unseal the held-back window last.
  6. PatchTST only if time remains.
- **Open item:** the M5 private evaluation labels (d_1942–1969) are not in the
  Kaggle/Zenodo release. Check the MOFC site; if unavailable, report O3 as a
  previously seen window and rely on NN5's unseen final origin.
- **Risks.**
  - Partial aliasing on real data is now shown on electricity (MLP and LSTM,
    3 seeds): off-phase error grows with g, on-phase matches coprime. The
    covariate sign there differs by family (MLP worse, LSTM better), so
    "covariates worsen partial aliasing" is restricted to the MLP.
  - M5 now has 5 seeds for Mamba/MLP/LSTM at stride 7 (perm. p = 0.004 for
    the SD ratio in MLP/LSTM); S4D and some Mamba cells still have 3.
  - Seed dependence is not universal (NN5 fast families); the robust claims are
    the on-phase/off-phase contrast and "covariates never repair aliasing".
  - Saleem et al. list deep models as their future work. Our SSM and
    identifiability angles are the differentiators.
  - One M5 store.
- **Venue.**
  - First choice: IJF. Narrow the paper: Props 1–2, M5 + NN5, aligned control,
    prevalence, detection test, and the reconciliation artefact as a motivating
    example. RQ1 parity, PatchTST and the full RQ3 study go to the thesis.
  - Post an arXiv preprint before submission (priority vs Saleem et al.'s
    stated future work). This is the user's decision.
  - If a CS/AI Q1 category is required: *Neural Networks* or DMKD.
  - Avoid EAAI.
  - Realistic submission: January–February 2027.
