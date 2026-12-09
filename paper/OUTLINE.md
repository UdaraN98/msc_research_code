# Paper outline — stride aliasing in state space forecasters

Working title: **Stride Aliasing in State Space Forecasters: A Positional Shortcut,
a Calendar-Covariate Paradox and a Forecast-Level Detection Test**

Target venue: *International Journal of Forecasting*. Its Q1 status is in
business/economics categories. If the programme requires a CS/AI category, go to
*Data Mining and Knowledge Discovery* or *Neural Networks* instead (see
`reports/Stride aliasing novelty check.md`).

Status key: ✅ evidence in hand · ⏳ running or queued · ❌ not started

---

## Abstract (draft, numbers provisional)

Deep forecasting models are usually trained on windows sampled at a fixed
stride. Saleem et al. (2026) showed that a stride sharing a factor g with the
seasonal period P lets training windows reach only P/g of the seasonal phases,
which biases evaluation. We explain what this does to direct multi-step deep
sequence models, and why the standard remedy fails.

- **Positional shortcut.** When g = P, the networks learn the season from output
  position, and a forecast issued from an untrained phase is rotated by an exact,
  computable offset.
- **On M5 retail data.** A Mamba state space model trained at stride 7 forecasts
  the store's weekly pattern two days out of phase.
- **Covariate paradox.** Adding known-future calendar covariates does not repair
  this. At stride 7 they make WRMSSE worse (+17–20%); at a coprime stride they
  improve it (−28–31%). In synthetic data they also make partial aliasing worse.
- **Detection.** A forecast-level phase test detects the failure without
  retraining, and depends on how a library anchors its windows.
- **The fix.** With a coprime stride and calendar covariates, the state space
  model reaches parity with a 48-feature LightGBM model.

Popular tooling exposes users to the failure: 30 of 36 automatic-tuning models in
a widely used library search a stride equal to the horizon.

---

## Contributions (and what we do NOT claim)

1. **Mechanism:** the positional shortcut in direct multi-step deep models under
   restricted phase support. ✅ synthetic · ✅ M5 (seed 42) · ⏳ seeds 1/7, electricity
2. **Exact rotation:** offset = (T − L) mod g for start-anchored windows, and
   (e − (T − H)) mod g for end-anchored ones. ✅ synthetic 100% at g = P · ✅ M5 O1/O2 ·
   ⏳ electricity
3. **Covariate paradox:** covariates are uninformative in training at g = P
   (harmful at inference on M5), harmful under partial aliasing, and helpful only
   at g = 1. ✅ synthetic · ✅ M5 seed 42 both origins · ⏳ seeds, electricity,
   other families.
   *Open question:* the electricity smoke run had stride-8 + covariates holding
   phase. This must be resolved before claiming harm under partial aliasing on
   real data.
4. **Detection test and offset calculator, aware of window anchoring.**
   ✅ implemented and tested (`m5_baselines/phase_lock.py`, `scripts/audit_phase.py`)
5. **Practical exposure:** library defaults and tuners. ✅ verified (library-defaults
   notes)

**Not claimed:**
- the gcd phase-support arithmetic and the coprime-stride fix (Saleem et al. 2026);
- that SSMs beat LightGBM (parity only);
- any reconciliation result (thesis only).

---

## Structure

### 1. Introduction
- Windowed training is ubiquitous, and stride is chosen for efficiency, often
  equal to the period or horizon.
- What Saleem et al. established, and the gap: no mechanism, no deep sequence
  models, no covariates, no detection.
- The M5 vignette: inverted weekly profile (Mon/Tue peak vs Sat/Sun actual).
- Contributions list.

### 2. Related work
- **Phase support:** Saleem et al. 2026. Use a term map, so it's clear we are
  not relabelling their concepts: stride ↔ origin stride q; context-end phase ↔
  issue phase.
- **Aliasing:** Zhang 2019 (shift invariance in CNNs); signal-processing aliasing.
- **Shortcut learning:** Geirhos et al. 2020.
- **Forecast evaluation pitfalls:** Hewamalage et al. 2023; Brigato et al. 2025;
  the `drop_last` data-loader bug.
- **Direct multi-step strategies:** Ben Taieb et al. 2012.
- **Known-future covariates:** DeepAR, TFT, TiDE, N-BEATSx.
- **SSMs for forecasting:** S4, Mamba, S-Mamba, Mamba4Cast. None evaluated on M5.

### 3. Theory
- Phase support and the coset structure (cite Saleem et al.).
- The positional shortcut: why a direct MIMO head can encode phase per output
  slot when g = P.
- Rotation offset under start and end anchoring; corollary for an immediate
  forecast under end anchoring.
- Covariates under aliasing: a covariate is constant per output slot when g = P,
  hence uninformative in training. It is also out of distribution at untrained
  phases when 1 < g < P.

### 4. Experimental design
- Synthetic: P ∈ {7, 12, 24}, stride sweep, covariates on/off, fixed gradient
  budget, P inference origins.
- M5 CA_1:
  - 2×2 (stride 7/5 × covariates), plus stride 8 (P+1), stride 14 (g = 7, half the
    windows) and count-matched cells;
  - four families (Mamba, S4D, LSTM, MLP);
  - development origins O1/O2 with the final O3 sealed;
  - seeds 42/1/7; fixed 10 epochs; held-out validation.
- Electricity: P = 24, strides 24/12/8/25/23, all 24 issue hours, weekly origins.
- Metrics:
  - WRMSSE with an exact-metric block bootstrap;
  - RMSSE and MAE relative to seasonal naive;
  - the phase fingerprint.

### 5. Results
- 5.1 Synthetic dose–response and rotation (Fig. 2, Table 2). ✅
- 5.2 M5: the 2×2, phase table and interaction (Table 3, Fig. 3). ✅ seed 42 · ⏳ seeds 1/7
- 5.3 M5: other families, P+1, g vs window count (Table 4). ⏳ batch B
- 5.4 Electricity: per-issue-hour rotation and dose–response (Fig. 4). ⏳
- 5.5 Final window O3 and comparison with baselines (Table 5). ✅ dev windows ·
  ⏳ O3 after the freeze

### 6. Detection in practice
- Running the audit on a forecast.
- The anchoring caveat: a library like Darts forecasts on-phase immediately and
  fails only in backtests.
- The library-defaults table.

### 7. Discussion and recommendations
1. Choose a stride coprime with every seasonal period the model must learn, or sample window starts randomly.
2. Add calendar covariates only after that.
3. Evaluate from all phases.
4. Report stride, anchoring and phase coverage.
5. Run the phase fingerprint.

Limitations:
- single store;
- multiple seasonalities not tested;
- non-integer periods (Saleem et al. show the gcd rule breaks there).

### 8. Conclusion

---

## Figures and tables (with data sources)

| # | Content | Source | Status |
|---|---|---|---|
| Fig 1 | M5 store-total forecast vs actuals: stride 7 (rotated) vs stride 5 + covariates | `artifacts/stride/O1/*/seed_42/mamba_global_forecasts.csv` | ✅ data |
| Fig 2 | Synthetic error vs g, P = 7/12/24, covariates on/off | `artifacts/synthetic/phase_lock_results.csv` | ✅ data |
| Tab 2 | Synthetic rotation-match rates by regime | `SYNTHETIC_RESULTS.md` | ✅ |
| Tab 3 | M5 2×2: WRMSSE, shift, corr; effects with CIs | `artifacts/stride_study/stride_study.md` | ✅ seed 42 / ⏳ |
| Fig 3 | Interaction plot (stride × covariates) | same | ✅ seed 42 / ⏳ |
| Tab 4 | Families, P+1, count-matched | batch B | ⏳ |
| Fig 4 | Electricity error and shift by issue hour, per stride | `artifacts/stride_study/electricity/` | ⏳ |
| Tab 5 | Mamba vs baselines on O1/O2/O3 | aggregator, section (e) | ✅ dev / ⏳ O3 |
| Tab 6 | Library defaults | `research_notes/Stride aliasing novelty check/library_defaults.md` | ✅ |

---

## Remaining experiments before the freeze

1. Batch A seeds 1/7 (M5 Mamba 2×2). ⏳ finishes about Wed 9 Dec morning.
2. Batch B on M5:
   - MLP/LSTM/S4D on the 2×2;
   - s8 and s14 cells;
   - count-matched cells. ❌ queued after A
3. Electricity:
   - MLP/LSTM/S4D on all 10 cells;
   - Mamba on s24 vs s25 only. ❌ queued after B
4. Batch C clustered-LSTM baseline (CPU). ⏳ running
5. O3 unseal for the headline cells and baselines. ❌ at the freeze

## Writing plan

- Theory (§3) and design (§4) can be written now.
- Results sections fill in as batches land.
- The thesis's Chapter 5 reuses §3–§6.
