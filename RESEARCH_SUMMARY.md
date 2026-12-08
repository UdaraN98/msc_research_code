# Research summary: State space models for hierarchical retail forecasting, and stride aliasing

*Self-contained summary of the project as of 8 December 2026. Numbers marked
(prov.) are provisional: one M5 run and the sealed final-window runs are still
outstanding.*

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

  The final window O3 (25 Apr – 22 May 2016, the M5 evaluation window) stays
  sealed until the design freeze.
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
  - The Diebold–Mariano test on bottom-level errors was dropped: it contradicted
    the hierarchical metric.
- **Phase fingerprint.** The circular shift of the aggregate forecast that best
  correlates with the actuals. 0 means correctly phased.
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
constants. Under aliasing, the covariate effect is therefore set by
initialisation and optimisation, not by data.

**Testable prediction.** Under aliasing, the covariate effect should vary across
random seeds. With a coprime stride it should be stable. This was confirmed (see
the M5 results below).

### Results: synthetic (MLP, fixed 3,000 gradient steps, 3 seeds)

Relative RMSSE at P = 24, no covariates:

| g | 1 | 2 | 3 | 4 | 6 | 8 | 12 | 24 |
|---|---|---|---|---|---|---|---|---|
| RMSSE | 0.076 | 0.093 | 0.116 | 0.137 | 0.171 | 0.210 | 0.262 | 0.357 |

- **Rotation.** At g = P the rotation matches the prediction in **100%** of runs.
  Under partial aliasing it matches in about 40%.
- **Covariates.**
  - At g = P they leave error essentially unchanged (0.357 → 0.390).
  - Under partial aliasing they make it worse (0.165 → 0.284).
  - At g = 1 they help (0.076 → 0.052).

### Results: M5 Mamba 2×2 (WRMSSE; seeds 42 / 1 / 7)

| Cell | O1 | O2 | Phase shift |
|---|---|---|---|
| Stride 7, no covariates | 1.365 / 1.381 / 1.355 | 1.348 / 1.353 / 1.351 | **−2 in every run** |
| Stride 7, covariates | 1.633 / 1.614 / 1.291 | 1.574 / 1.552 / 1.289 | varies (−3, −2, +4) |
| Stride 5, no covariates | 0.828 / 0.852 / 0.844 | 0.817 / 0.826 / (prov.) | 0 |
| Stride 5, covariates | 0.570 / 0.588 / 0.589 | 0.585 / 0.543 / (prov.) | 0 |

- **Stride effect.** Stride 7 → 5 without covariates lowers WRMSSE by 0.51–0.54
  (≈ −39%) on every pair, each significant.
- **Covariate effect, Δ WRMSSE (headline):**

| | Seed 42 | Seed 1 | Seed 7 |
|---|---|---|---|
| Stride 7, O1 | +0.268 | +0.233 | **−0.064** |
| Stride 7, O2 | +0.225 | +0.199 | **−0.062** |
| Stride 5, O1 | −0.258 | −0.264 | −0.254 |
| Stride 5, O2 | −0.232 | −0.283 | (prov.) |

- **At stride 7 the sign flips with the seed.** Each value is significant in its
  own direction.
- **At stride 5 the effect is consistently beneficial.** This is exactly
  Proposition 2's prediction.

### Mechanism (switching covariates off at inference, weights unchanged)

- **Stride 5.**
  - Switching them off costs +0.35 WRMSSE (3/3 runs).
  - The covariate term tracks the weekly pattern the backbone leaves out
    (correlation 0.92–0.94).
  - So the covariates carry the season.
- **Stride 7.**
  - Switching them off improves 4/4 runs, but recovers only about 38% of the
    harm.
  - The covariate term moves the weekday profile but is uncorrelated with the
    error (|r| ≤ 0.12).
  - The remaining ~62% of the harm arises during training.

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
| Mamba (stride 5 + covariates) | 0.570–0.589 | 0.543–0.585 |
| LightGBM | 0.638 ± 0.017 | **0.485 ± 0.023** |
| ETS + MinT | 0.620 | 0.556 |
| Clustered LSTM | 0.824 | 0.764 |
| N-BEATS | 0.834 | 0.796 |

- **vs LightGBM: parity.** Mamba wins O1 and LightGBM wins O2.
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
manifests, loud failure on NaN, and a sealed final window. The test suite has
612 tests.

---

## 5. Findings by novelty

**New (paper):**
1. The positional shortcut / underspecification (Prop. 1).
2. Exact rotation and its anchoring dependence.
3. **The covariate effect is not identified under aliasing (Prop. 2), confirmed
   by seed-dependent sign flips on M5. With a coprime stride it is consistently
   beneficial. Covariates never repair aliasing (NN5, 3 families).** This is the
   headline.
4. The mechanism split: inference path vs training path.
5. Prevalence evidence.
6. A detection tool (`scripts/audit_phase.py`).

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
- **Experiments still to run** (GPU queue, about 4–5 days):
  1. M5 fast families (MLP/LSTM/S4D) on the 2×2, stride 8, stride 14 and the
     count-matched cells;
  2. Electricity: all-hour evaluation, to test partial aliasing on real data;
  3. Remedy comparison: random window offsets, uniform random windows, stride 1;
  4. PatchTST on M5 and electricity;
  5. Seeds 3 and 11 on the M5 headline cells;
  6. Unseal O3 for the headline cells and baselines.
- **Risks.**
  - Partial aliasing on real data is not yet shown (electricity pending).
  - Saleem et al. list deep models as their future work. Our SSM and
    identifiability angles are the differentiators.
  - One M5 store.
- **Venue.**
  - First choice: IJF.
  - If a CS/AI Q1 category is required: *Neural Networks* or DMKD.
  - Avoid EAAI.
  - Realistic submission: January–February 2027.
