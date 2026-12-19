# Progress, findings and to-do

Last updated: **2026-12-08 (evening, after external review)**, during the 15-day sprint (4–18 Dec 2026).

Deliverables:
- MSc thesis (due ≈ May 2027);
- a Q1 paper on stride aliasing (target: *International Journal of Forecasting*).

This file is the single place to resume from. Detailed evidence lives in:
- `SYNTHETIC_RESULTS.md`, `STAGE1_RESULTS.md`, `RECONCILIATION_RESULTS.md`, `REGENERATION_RESULTS.md`;
- `artifacts/stride_study/stride_study.md`, `artifacts/audit/BASELINE_AUDIT.md`;
- `reports/Stride aliasing novelty check.md`.

---

## 1. Current findings

M5 figures are WRMSSE on CA_1. "Pair" = one (origin, seed); development origins are O1 and O2.

### Paper findings (stride aliasing)

| # | Finding | Evidence | Novelty |
|---|---|---|---|
| F1 | **Positional shortcut.** When the stride shares the seasonal period (g = P), a direct multi-step model learns the season from output position. | Synthetic: rotation matches the prediction in 100% of g = P runs (P = 7, 12, 24). M5: every stride-7 run is locked. | New (Saleem et al. give no mechanism) |
| F2 | **Exact rotation.** Offset = (T − L) mod g for start-anchored windows; (e − (T − H)) mod g for end-anchored ones. | M5: predicted 2, measured −2 in 4/4 stride-7 no-covariate runs. Synthetic: 100%. Electricity smoke: ≈ +8 h. | New |
| F3 | **Fixing the stride is the main correction.** Stride 7 → 5, no covariates: Δ = +0.527 to +0.537 (≈ −39% WRMSSE), all phases correct. | 4/4 pairs, each significant. | New on M5 / deep models |
| F4 | **Covariate–aliasing interaction ("paradox").** | M5 seeds 42 and 1, see the table below. Synthetic: covariates make partial aliasing worse (P = 24: 0.165 → 0.284). | **New, the headline** |
| F5 | **Error rises with g** under a fixed gradient budget. | Synthetic, P = 7, 12, 24. | Partly anticipated (Saleem et al., P = 24 only, confounded with window count) |
| F6 | **Window anchoring decides where the failure shows.** End-anchored libraries (Darts) are on-phase straight after training; the failure appears only in backtests. | Derived; brute-force tested. | New |
| F7 | **Practical exposure.** 30/36 neuralforecast Auto* tuners search `step_size ∈ {1, h}`; Google Vertex AI recommends stride 7. | Library source and docs. | New observation |
| F8 | **Forecast-level detector and offset calculator.** | `m5_baselines/phase_lock.py`, `scripts/audit_phase.py`. | New tool |

F4 in numbers:

| Effect | Mean Δ WRMSSE | Range | Pairs |
|---|---|---|---|
| Covariates at stride 7 (worse) | **+0.231** (≈ +17%) | +0.199 to +0.268 | 4/4 significant |
| Covariates at stride 5 (better) | **−0.252** (≈ −30%) | −0.264 to −0.232 | 3/3 significant |
| Interaction | +0.494 | | 3/3 significant |

**Mechanism (`artifacts/mechanism/covariate_mechanism.md`).** Covariates were switched off at inference on the trained M5 models.
- **Stride 5:** WRMSSE rises by +0.35, so the covariates carry the season (correlation 0.92–0.94 with the missing pattern).
- **Stride 7 (6 runs, incl. seed 7):** zeroing moves every run toward the no-covariate model; it improves the 4 harmed runs (10–52% of the gap) and worsens seed 7's 2 helped runs. Earlier: 0.09 in 4/4 runs, ~38% of the +0.23 gap. The calendar term moves the weekday profile but is uncorrelated with the error.
- The other ~62% of the harm comes from training with unidentified covariates, which yields a worse backbone.
- The seed-42 −3 shift is caused by the calendar term (zeroed or flat covariates give −2).

**Retracted:** the "mixed phase" shift of −3 for stride 7 + covariates. It appeared for seed 42 only; seed 1 shows −2.

**Not ours:** the P/gcd(s, P) phase-support arithmetic and the coprime-stride fix (Saleem et al., *Forecasting* 8(6):124, 3 Dec 2026).

### Thesis findings

| # | Finding | Evidence |
|---|---|---|
| T1 | **Mamba ≈ LightGBM.** O3: 0.491 ± 0.004 vs 0.495 (seed 42 p = 0.88). Development origins: 0.581 vs 0.590 (mixed wins). | Ch. 4 |
| T2 | **Mamba vs other baselines.** Ties ETS+MinT (0.599); significantly better than the corrected clustered LSTM (0.808) and N-BEATS (0.816) on every pair. | Dev origins |
| T3 | **Reconciliation on CA_1.** No method beats bottom-up; 9/11 are significantly worse. The earlier "−30%" was Stage-2 compensating for the phase defect. | Ch. 6 |
| T4 | **Three broken baselines, fixed.** | Ch. 4, Ch. 7 |
| T5 | **Methodological.** A bottom-level DM test contradicts the hierarchical metric; early stopping confounds comparisons between cells; non-held-out validation. | Ch. 3, Ch. 7 |

T4 detail:

| Baseline | Problem | June | Corrected |
|---|---|---|---|
| ETS+MinT | Forecasts under the wrong item IDs | 2.589 | 0.576 |
| N-BEATS | MAE default loss, and "epochs" passed as optimiser steps | 1.602 | 0.791 |
| Clustered LSTM | Forecast the validation window, labelled as test | 0.760 | 0.75–0.83 on dev origins |

---

## 2. Checklist

Legend: `[x]` done · `[~]` in progress · `[ ]` to do

### Running now
- [x] Batch A: Mamba 2×2 on M5, O1/O2 × seeds 42/1/7. 24/24 done, 0 failed (22:58, 8 Dec). Final tables in `artifacts/stride_study/stride_study.md`.
- [~] Batch C: clustered LSTM baseline. 5/6 done.

### Q1-strengthening additions
- [x] **Mechanism, part 1:** zero the covariates at inference for trained s7_cov / s5_cov models; per-output-slot and weekday error analysis. No retraining. *(coding agent)*
- [x] (code) **Remedy comparison:**
  - training-window sampling modes: random per-series offset, uniformly random windows (GluonTS-style);
  - stride 1, coprime stride, covariates;
  - configs and tests. *(coding agent)*
- [x] (code) **Transformer family:** a PatchTST-style direct multi-step model in the shared framework, with the covariate head. *(coding agent)*
- [x] (code) **Third real dataset, NN5:** daily cash withdrawals, P = 7, 111 series, outside retail and electricity. *(coding agent)*
- [x] **Prevalence check:** `research_notes/Stride aliasing prevalence/prevalence.md`.
  - 12 verified aliased training instances (g = 7, 12 or 24); 8 of them in energy/electricity.
  - Others: DeepAR-PyTorch `stride_size=24`, which spread into AST and an M5 port; Favorita Kaggle kernels with Wednesday-only origins; Cheng et al. 2026; BuildingsBench fine-tuning; epftoolbox.
  - Tools that make it easy: neuralforecast Auto*, Vertex AI stride-7 advice, Time-MoE non-overlapping default.
  - Evaluation origins spaced by the period are common too (GIFT-Eval, Moirai).
  - Caveats: Nicola et al. is unverified (needs the PDF); Yang & Kim is zero-shot (not training); some cases align training with deployment phase on purpose (day-ahead); BuildingsBench randomises its offset and Darts warns of bias.
  - Wording: say "rarely discussed and usually undocumented", not "unrecognised".
- [x] **Formal propositions:** written in `paper/main.tex` §3.
  - Prop. 1: underspecification under full aliasing (positional vs phase-reading forecasters).
  - Prop. 2: identifiability of covariate effects. The slot × phase graph has g components; effects are identified only if g = 1.
  - Cor. 1: off-phase forecasts depend on unconstrained constants.

  NB: the theory explains why the sign of the covariate effect is not fixed by data, not why it is negative. The mechanism analysis must supply that.
- [x] **5 seeds on the headline M5 cells** (add seeds 3 and 11).

### GPU queue (sequential; reordered after the 8 Dec review, see `REVIEW_RESPONSE.md`)
1. [x] Batch A (complete, 8 Dec 22:58).
2. [x] Fast families (MLP, LSTM, S4D), M5 and NN5:
   - phase-aligned control `s7a_{cov,nocov}` (`train.grid_anchor: end`);
   - count- and step-matched `s5_cov_cm`, `s7_cov_cm`, `s5_nocov_cm`;
   - stride 1 `s1_{cov,nocov}`;
   - plus the M5 2×2 + s8 for these families.
3. [x] More seeds on the headline cells: fast families to 10 seeds; Mamba to 5 (add 3, 11).
4. [x] Electricity all-hour evaluation (the only real-data partial-aliasing test). If it slips, restrict partial-aliasing claims to synthetic data.
5. [x] Remaining remedy cells (random offset, uniform). All families done 10 Dec.
6. [—] ~~Freeze, then open the held-back window~~. **Dropped 10 Dec (user decision):** the stride study reports O1/O2 only; the limitation is stated in the paper and thesis Ch. 3/8.
7. [ ] PatchTST only if time remains.

### New code / analysis from the review
- [x] `scripts/aligned_control.py`: inference-only aligned control on the trained stride-7 Mamba models.
- [x] `scripts/covariate_dispersion.py`: seed-level dispersion, SD ratio, permutation test.
- [x] `train.grid_anchor: end` + `s7a` configs + tests; `stride_s5_nocov_cm`.
- [x] `best_shift_mod7` in the run summary (shifts wrap mod 7).
- [x] **Phase-stratified detection test** (merged 8f874a1; `artifacts/detection/`). Within-model test over-rejects (coprime models are slightly phase-dependent); control-calibrated test: size 0.03–0.07, power 1.00 for all g > 1 (P = 7, 12, 24). NN5: known-set contrast bound ≥ 0.44 aliased vs ≤ 0.01 coprime; blind coset scan finds the trained weekday in every aliased cell. Was: (`predict_at` from P consecutive issue days, permutation null over residues), calibrated for size/power on synthetic data; audit N-BEATS and the clustered LSTM with it.
- [ ] Optional ablation: zero-init the per-slot biases; does the M5 seed dependence shrink?
- [—] ~~Look for M5 d_1942–1969 labels~~ (no held-back window any more).
- [x] `refs.bib`: connectedness (Weeks & Williams 1964, DOI checked; Searle 1987; AKM 1999; Abowd et al. 2002). Cited after Prop. 2 in the paper and Ch. 5.

### Writing
- [x] Thesis Ch. 2 (background), Ch. 3 (framework), Ch. 4 (baselines and SSMs), Ch. 6 (reconciliation), Ch. 7 (reproducibility).
- [x] Thesis Ch. 4: corrected LSTM numbers and the dev-origin comparison table. Mamba and LightGBM trade places across O1/O2, so the claim is parity.
- [~] Thesis Ch. 5 (stride aliasing): all results in, including electricity, remedies, families, library table and prevalence.
- [x] Thesis Ch. 1, 8, 9: drafted 10 Dec. Only `\todo` left: publication details in Ch. 1.
- [x] Paper outline (`paper/OUTLINE.md`).
- [~] Paper LaTeX draft (`paper/main.tex`):
  - [x] abstract (provisional), §3 theory, §4 design;
  - [x] results sections (development origins);
  - [x] introduction narrative, related work (§2), library-defaults table, anchoring and prevalence (§6), mechanism paragraph updated with seed 7 (10 Dec);
  - [x] no O3 section (held-back window dropped).
- [ ] References: check the remaining entries against the published record before submission. Only those listed in the comment in `thesis/refs.bib` were looked up (10-11 Dec); an earlier note here that all were verified was wrong. Done: methods/tools cited (AdamW, cosine schedule, PyTorch, Wilcoxon, circular bootstrap, permutation test, GEFCom2012, datasets). The paper has its own `paper/refs.bib`, generated from `thesis/refs.bib` by `scripts/paper_bib.py` (test: `tests/test_paper_bib.py`).
- [ ] First Overleaf compile of the thesis and the paper (no local TeX on the Mac). The thesis now defines `\todo`.

### Housekeeping
- [ ] Re-run the aggregators after each batch, and commit the tables.
- [ ] Keep the Mac plugged in with the lid open during batches. Two pauses so far: 14 h and 4 h.
- [ ] Prune old `.worktrees/` (keep the one a running batch uses).

---

## 2a. Seed dependence of the covariate effect (M5, 8 Dec, 23/24 runs)

The covariate effect at stride 7 **flips sign with the seed**:
- seed 42: +0.268 (O1) / +0.225 (O2), significantly worse;
- seed 1: +0.233 / +0.199, significantly worse;
- seed 7: −0.064 / −0.062, significantly better.

At stride 5 it is −0.23 to −0.28 on every pair. This is exactly Prop. 2's prediction: not identified under aliasing, identified when coprime. NN5 (MLP/LSTM/S4D, all 144 runs done) agrees: aliased strides stay ≈ 1.1 with or without covariates, coprime ≈ 0.6.

**Headline claim (F4, final form):** under stride aliasing the effect of calendar covariates is not identified by the data; it varies across seeds from harmful to helpful. With a coprime stride it is consistently beneficial. Covariates never repair aliasing.

Written into paper (abstract, §3, §5 results) and thesis Ch. 5 (new).

## 2b. Early NN5 result (MLP, 48 runs, 8 Dec)

**F4 must be reframed.**
- The stride effect holds strongly: s7/s14 ≈ 1.1 mean RMSSE vs s5/s8 ≈ 0.6.
- At s7, covariates help slightly (−3% to −4%) instead of hurting. On M5 with Mamba they hurt by +17%.
- Robust across both datasets: covariates do **not** repair aliasing, and they help much more at coprime strides (−4% to −12%).

Use this claim: "calendar covariates do not repair stride aliasing; their effect under aliasing is unreliable (its sign varies by model and dataset), consistent with Prop. 2; they are reliably useful only once the stride is coprime."

To do:
- confirm with the NN5 LSTM/S4D runs and the M5 fast families;
- update the paper abstract and §3 wording.

## 2c. Phase-aligned control and dispersion (8 Dec, after external review)

- **Aligned control (M5 Mamba, same weights, first 26 test days).**
  - On-phase stride-7 WRMSSE is 0.51–0.58 (vs 1.34–1.58 off-phase).
  - Stride 7 − stride 5: −0.25 without covariates, ≈ 0 with them.
  - Across-seed SD of the stride-7 covariate effect: 0.145 off-phase → 0.008 on-phase.
  - **The stride penalty is entirely off-phase; Cor. 1's sharp prediction is confirmed.**
- **Dispersion (seed = unit).**
  - M5 Mamba: SD ratio 11.8 (perm. p = 0.05, the minimum).
  - NN5 MLP/LSTM/S4D: ratio < 1.
  - So seed dependence is permitted, not universal; the claims are reworded.
- **Fixes:**
  - O3 is the M5 *validation* window and previously seen;
  - shift +4 ≡ −3;
  - 0.357 → 0.390 is +9%;
  - the DM disagreement is reframed via the per-level breakdown (item levels 6% apart, store total 2×).

**NN5 on-phase vs off-phase (8 Dec, 23:30).**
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

## 2d. M5 fast families (9 Dec, 07:40; MLP and LSTM complete, S4D running)

| Cell (mean WRMSSE, 6 runs) | MLP | LSTM |
|---|---|---|
| s7 no-cov / cov | 1.221 / 1.381 | 1.391 / 1.510 |
| **s7 aligned (grid_anchor end)** no-cov / cov | **0.580 / 0.565** | **0.584 / 0.564** |
| s5 no-cov / cov | 0.762 / 0.576 | 0.741 / 0.571 |
| s8 no-cov / cov | 0.779 / 0.590 | 0.764 / 0.587 |
| s1 no-cov / cov | 0.734 / 0.568 | 0.707 / 0.550 |
| s5 count-matched no-cov / cov | 0.780 / 0.575 | 0.779 / 0.591 |
| s7 count-matched cov | 1.335 | 1.553 |

- **Shifts.** s7_nocov is −2 in all 12 runs.
- **Training-time aligned control.** It replicates the inference-time result. On-phase stride 7 is the best no-covariate model and ties the best covariate model.
- **Count matching** changes nothing, so the penalty is not a data-volume effect.
- **Seed dependence on M5 replicates in MLP and LSTM.**
  - Across-seed SD of the s7 covariate effect is 0.18 / 0.20 vs 0.013 / 0.012 coprime.
  - SD ratios are 13.8 / 16.4 (perm. p = 0.005); sign flips in both.
  - So the effect is **dataset-dependent (M5 yes, all 3 families; NN5 no), not family-dependent.**

## 2e. Interim cloud results (9 Dec, 11:00; pooled Mac + CUDA, devices verified identical)

- **Electricity, MLP: partial aliasing on real data, confirmed.** Mean RMSSE over all 24 issue hours:
  - g = 1 (s23, s25): 0.66
  - g = 8: 0.665 / 0.709 (no-cov / cov)
  - g = 12: 0.731 / 0.782
  - g = 24: 0.941 / 0.978
  - Trained issue hours stay at 0.61–0.66 for every g (on-phase is fine); untrained hours degrade with g.
  - Covariates make every aliased cell worse (+0.04 to +0.05) and do nothing at g = 1. **Superseded (see 2f):** the LSTM shows the opposite sign at g = 12, 24, so "covariates make partial aliasing worse" is MLP-specific.
- **NN5, 10 seeds:** covariate effect at s7 ≈ 0 with SD ≈ 0.012 in all families. No seed dependence on NN5, confirmed.
- **M5 seed dependence:** MLP (4 seeds) SD ratio 13.7, p = 0.001; LSTM 16.4, p = 0.005; Mamba 11.8.
- **New Mamba seeds 3 and 11:** s7_nocov 1.405 / 1.372 (same failure).
- **S4D on M5 without covariates** stays a day off-phase even at coprime stride 8 (shift −1, WRMSSE ≈ 1.04). Coprime is necessary but not sufficient for S4D without covariates.

## 2f. Paper and thesis updated (9 Dec, afternoon; pooled Mac + CUDA, 28 duplicate runs agree to ≤ 2e-4)

- **M5, four families** (paper `tab:m5-families`, `tab:m5-dispersion`; thesis `tab:stride-families`, `tab:stride-dispersion`).
  - The training-time aligned control (s7a) is the best no-cov cell in every family (0.58–0.62, better than stride 1) and ties coprime with covariates (0.56–0.59).
  - Across-seed SD of the s7 covariate effect is 0.16–0.28 vs 0.007–0.016 at s5 (ratios 14–27; perm. p = 0.004 for MLP/LSTM). Aligned: 0.006–0.018.
  - Covariates hurt 13/18 seeds at s7 (sign p = 0.10): no consistent direction.
  - S4D caveat: weak without covariates at every coprime stride (0.82–1.03); written up.
- **Electricity, MLP and LSTM, 3 seeds × 2 origins** (paper §5.6 `tab:elec`; thesis `tab:stride-elec`).
  - On trained hours, aliased ≤ coprime on the same hours at every g.
  - Off-phase error grows with g (LSTM 0.745 / 0.999 / 1.195 at g = 8/12/24 vs 0.72).
  - The covariate sign under aliasing is family-dependent: MLP +0.04–0.05, LSTM −0.06–0.07 at g ≥ 12. On-phase ≈ 0 (SD ≤ 0.005).
- **NN5, 10 seeds:** tables updated. The off-phase covariate SD is 0.009–0.013, the same order as coprime (ratios 0.3–2.2). "Ratio below 1" is no longer stated.
- **Still to fold in:** Mamba seeds 3/11 at s5 and aligned O2, S4D seeds 3/11, electricity S4D (1 seed so far) and Mamba, remedies.

## 2g. Final development numbers in paper + thesis (10 Dec, morning)

- **M5, all four families: 5 seeds × 2 origins** on the 2×2 + aligned cells. Mamba is complete (60 runs).
  - Dispersion: SD ratio s7 vs s5 is 6.9 / 22.6 / 17.8 / 7.4 (Mamba / MLP / LSTM / S4D), p = 0.004 each; O1–O2 r = 0.97–0.99.
  - Covariates hurt 14/20 seeds (p = 0.12).
  - Aligned effect −0.015 to −0.025, SD ≤ 0.019. Mamba aligned O1–O2 r = 0.02.
- **Remedies (new claim):** a random per-series offset at stride 7 = stride 5 (MLP 0.767 / 0.575; LSTM 0.753 / 0.569); uniform windows the same. S4D (3 seeds × 2 origins, A40, 10 Dec): random offset 1.008 / 0.595, uniform 1.011 / 0.616, vs S4D stride 5 on the same seeds 0.980 / 0.595. No run has the −2 rotation; 6/12 no-cov runs are ±1 day off (S4D's own weakness: stride 5 4/10, stride 8 5/6); all cov runs shift 0. **All planned development runs are complete.**
- **Electricity, four families:** on-phase ≤ coprime everywhere; off-phase grows with g. The covariate sign is set by family (MLP +, LSTM −) or by seed (S4D, Mamba: SD ratio 8.1).
- **Lesson:** the pod runner reuses only same-SHA summaries, so Mac uploads at a newer SHA were re-run. Device-equivalence is confirmed on 30 duplicate runs (≤ 2.2e-4).

## 3. Risks

- **Partial aliasing on real data:** now shown on electricity (MLP, LSTM). F4 ("covariates make partial aliasing worse") holds for the MLP and the synthetic MLP only. The robust claim is that the off-phase covariate effect is unidentified (sign varies by seed on M5, by family on electricity).
- **Scope.** The GPU queue above is ≈ 4–5 days of continuous compute. Item 6 (O3) was dropped on 10 Dec; item 7 (PatchTST) is not run.
- **Novelty.** Same-group follow-up work by Saleem et al. (they list LSTM/TCN/Transformer as future work) could pre-empt the deep-model angle. The SSM/M5 and covariate angles are safer.
