# Notes for the secondary paper (`paper_secondary/main.tex`)

Drafted 20 Dec 2026. No training was run. Three small scripts in
`paper_secondary/analysis/` rescore **saved** forecasts and summaries (log in §0).
Nothing outside `paper_secondary/` was written or edited.

Working title: *Parity, Not Superiority: State Space Models, LightGBM and
Hierarchical Reconciliation on One M5 Store.*

---

## 0. What I recomputed (light, from saved results only)

| Script | Reads | Writes | Runtime | Check |
|---|---|---|---|---|
| `analysis/families_vs_baselines.py` | stride-5 + covariate forecasts of Mamba, S4D, LSTM, MLP (`artifacts/stride/{,s4_global/,lstm_global/,mlp_global/}O{1,2}/s5_cov/seed_{42,1,7}`), baseline forecasts (`artifacts/baselines/*/O{1,2}/seed_*`) | `derived/families_vs_baselines.csv`, `derived/families_vs_baselines_pooled.csv` | ~100 s CPU | Reuses `scripts/aggregate_stride_study.py` scoring + `wrmsse_delta_test` (7-day circular block bootstrap, 2,000 resamples, seed 0). Recomputed WRMSSE matches every run summary to 5.0e-7. The Mamba rows reproduce `artifacts/stride_study/vs_baselines{,_pooled}.csv` exactly. |
| `analysis/level_means.py` | the same runs' `stage1_summary.json` / `summary.json` | `derived/level_means_O1_O2.csv`, `derived/level_runs_O1_O2.csv` | <1 s | Means agree with thesis Ch. 4 Table `tab:dev-origins` except the clustered-LSTM O2 value (see §e). |
| `analysis/verify_o3_parity.py` | `artifacts/G15_study/seed_{42,1,7}/forecasts/posthoc_bu_forecasts.csv`, `artifacts/lightgbm_forecasts.csv` | `derived/verify_o3_parity.csv` | ~40 s | **Verification only; no new claim on O3.** Seed 42 reproduces the thesis exactly (Δ −0.0079, CI [−0.0832, 0.0652], p 0.880). LightGBM rescored on O3 = 0.4946 (matches `artifacts/benchmark_results.md`). |

The S4D / LSTM / MLP vs. baseline comparisons are new analyses of existing runs;
they appear in neither the thesis nor the primary paper.

---

## (a) Every number in the paper and its source

Abbreviations: `SS` = `artifacts/stride_study/`, `G15` = `artifacts/G15_study/`,
`DER` = `paper_secondary/derived/`, `AUD` = `artifacts/audit/`.

### Data, hierarchy, protocol (§1–§5)

| Number(s) | Source |
|---|---|
| 42,840 series, 3,049 products, ten stores, twelve levels | thesis `ch02_background.tex` (M5 description); `makridakis2022m5` |
| 29 Jan 2011 – 22 May 2016; usable history from 30 Jul 2011 (182-day lags) | thesis `ch03_data_framework.tex` §Data |
| 9,180 series; S ∈ {0,1}^{9180×3049}; 33 aggregates, 11 distinct; 4 distinct levels, 25% each | thesis `ch06` Table `tab:recon-degeneracy`; `ch03`; `artifacts/benchmark_results.md` (identical level values) |
| Window dates O1/O2/O3, d_1858–1885, d_1886–1913, d_1914–1941, private window d_1942–1969 | thesis `ch03` Table `tab:origins`; `RESEARCH_SUMMARY.md` §2 |
| 15 covariates (7+1+1+4+2) | thesis `ch03` §Model inputs; `STAGE1_RESULTS.md` |
| 2,000 resamples, 7-day blocks, smallest p ≈ 0.001, Holm min 0.011 | `m5_baselines/evaluation/significance.py`; `G15/r2_significance.md` |
| Settings table: context 56, horizon 28, stride 5, AdamW 1e-3/1e-4, cosine, batch 256, clip 1; parameter counts 132,220 / 32,108 / 52,460 / 9,708 | primary paper appendix Table `tab:settings` (`paper/main.tex` l.1811–1840); thesis `ch03` §Harness |
| 10 epochs, held-out validation at O1/O2 | `stage1_summary.json` of every O1/O2 run (`epochs: 10`, `holdout_val: true`, `include_aggregates: false`) |
| 15 epochs, aggregates ×25 (8.3%), at O3 | `artifacts/G15_seed{42,1,7}/stage1_summary.json` (`epochs: 15`, `aggregate_oversample: 25`); `STAGE1_RESULTS.md` (8.3%); `scripts/run_full_pipeline.sh` |
| LightGBM: 48 features, Tweedie 1.1, 128 leaves, lr 0.05, ff 0.6, bf 0.8, ≤700 rounds, patience 50 | `configs/default.yaml` l.28–43; thesis `ch04` §Baselines |
| Clustered LSTM: 7 nets, width 64, 2 layers, 15 epochs, 28-day context, 1-day windows | `configs/default.yaml`; thesis `ch04` |
| N-BEATS: MSE, robust scaler, ≤3,000 steps, ES patience 5×50, 56-day input | `artifacts/baselines/nbeats/O1/seed_42/summary.json` (`overrides`); `AUD/BASELINE_AUDIT.md` §2.4, §3 |
| ETS(A,A,A, m=7) per item and per aggregate, MinT-WLS with variance diagonal | `AUD/BASELINE_AUDIT.md` §1.4 |
| Cost: Mamba 118–123 min; S4D ≈6 min; LSTM ≈3; MLP ≈1 (MPS) | `train_minutes` in the O1/O2 `stage1_summary.json` files (Mamba 117.95–122.75; S4D 5.68–6.02; LSTM 2.78–2.88; MLP 1.12–1.49); device from each `run.log` |
| Cost: LightGBM 17–34 s, ETS ≈75 s, N-BEATS 14–38 s, clustered LSTM 2.1–2.3 h (CPU) | `runtime_s` in `artifacts/baselines/*/O{1,2}/seed_*/summary.json` (LightGBM 17.0–33.9; ETS 72.9/75.8; N-BEATS 14.1–37.9; clustered LSTM 7,571–8,420 s); CPU per `scripts/run_baselines_batch.sh` header |
| "about 40× LSTM, about 100× MLP" | 118/2.8 ≈ 42; 118/1.15 ≈ 103 (same files) |
| 1/d² max 17.02; levelwise_wls ≡ wrmsse | `RECONCILIATION_RESULTS.md` §"same loss"; `G15/r2_significance.md` Notes (max diff 5.9e-5) |
| Caveat paragraph: single process, Aug 2026; 405–484 s per loss on seed 42 | `scripts/run_full_pipeline.sh` + `scripts/run_reconciliation_study.py` (loop over `TRAINABLE` in one interpreter); file mtimes of `G15/seed_*/forecasts/*.csv` (31 Aug 2026); `seconds` column of `G15/seed_42/reconciliation_study.csv` |

### Table `tab:dev` (O1/O2 WRMSSE, seeds 42/1/7)

| Row | O1 | O2 | Source |
|---|---|---|---|
| Mamba | 0.582 ± 0.011 | 0.560 ± 0.022 | `DER/level_means_O1_O2.csv` (runs in `SS/stride_study.md` §a) |
| S4D | 0.625 ± 0.021 | 0.565 ± 0.023 | `DER/level_means_O1_O2.csv` (runs `artifacts/stride/s4_global/O*/s5_cov/`) |
| LSTM (global) | 0.588 ± 0.019 | 0.553 ± 0.026 | idem, `artifacts/stride/lstm_global/...` |
| MLP | 0.598 ± 0.010 | 0.555 ± 0.004 | idem, `artifacts/stride/mlp_global/...` |
| LightGBM | 0.638 ± 0.017 | 0.485 ± 0.023 | idem; `SS/stride_study.md` §a |
| ETS+MinT | 0.620 | 0.556 | idem |
| Clustered LSTM | 0.824 ± 0.005 | 0.757 ± 0.016 | idem (**thesis says 0.764 ± 0.015 at O2; see §e**) |
| N-BEATS | 0.834 ± 0.055 | 0.796 ± 0.060 | idem |

### Table `tab:paired` and §6.1 text

| Number(s) | Source |
|---|---|
| Mean Δ / range / better / sig. vs LightGBM, ETS, clustered LSTM, N-BEATS for all four families | `DER/families_vs_baselines_pooled.csv`; per pair `DER/families_vs_baselines.csv` |
| Mamba vs LightGBM: O1 −0.049, −0.067, −0.052 (p 0.40, 0.19, 0.42); O2 +0.066, +0.083, +0.074 (p 0.001, 0.001, 0.013); pooled +0.009, sign p 1.0, Wilcoxon 0.56 | `SS/vs_baselines.csv`, `SS/vs_baselines_pooled.csv` (reproduced in `DER/`) |
| "LightGBM moves by 0.15, Mamba by 0.02" | 0.638 − 0.485; 0.582 − 0.560 (`DER/level_means_O1_O2.csv`) |
| S4D +0.033; O1 mean 0.043 above Mamba | `DER/families_vs_baselines_pooled.csv`; 0.625 − 0.582 |
| "0.15 to 0.32" vs clustered LSTM and N-BEATS | min/max deltas in `DER/families_vs_baselines_pooled.csv` (−0.151 … −0.321) |
| ETS: 5/6, 5/6, 5/6, 3/6 better; none significant | `DER/families_vs_baselines_pooled.csv` |
| sign test p = 0.031 for 6/6 | `paired_delta_summary` output in the same file |

### Table `tab:dev-levels`

All cells: `DER/level_means_O1_O2.csv` (per-run values from `per_level` in each
summary JSON; total = Level_1, category = Level_4, department = Level_5, item =
Level_10). Text "store total 0.288 vs 0.408" from the same file.

### §6.2 O3 and Table `tab:o3`

| Number(s) | Source |
|---|---|
| Mamba 0.491 ± 0.004 (0.4914 ± 0.0041); seeds 0.487, 0.494, 0.493 | `G15/multiseed_leaderboard.md` (posthoc_bu); `G15/seed_*/reconciliation_study.csv` |
| Mamba levels 0.299 / 0.406 / 0.476 / 0.784 | mean of `Level_1/4/5/10` over `G15/seed_*/reconciliation_study.csv` (0.29852, 0.40636, 0.47632, 0.78446) |
| LightGBM 0.495 (0.49457); 0.291 / 0.419 / 0.474 / 0.795 | `artifacts/benchmark_results.md` |
| ETS+MinT corrected 0.576; 0.469 / 0.506 / 0.542 / 0.787 | `AUD/BASELINE_AUDIT.md` §1.5; `AUD/summary_full.csv` |
| N-BEATS corrected 0.791 ± 0.078; seeds 0.751, 0.740, 0.881; L1 0.68–0.86; items 0.79–0.80 | `AUD/summary_full.csv` (sd recomputed by hand: 0.0784) |
| Mamba stride 7: 1.282; 1.498 / 1.433 / 1.366 / 0.831 | `artifacts/seed_42/mamba_ablation_results.md` (mamba_global row) |
| S4D stride 7: 1.367; 1.620 / 1.541 / 1.464 / 0.845 | `artifacts/ssm_benchmark_results.md` (s4_global row) |
| ETS June 2.589; 0.492 / 4.308 / 4.114 / 1.444 | `artifacts/benchmark_results.md` |
| N-BEATS June 1.602; 1.953 / 1.843 / 1.771 / 0.840 | `artifacts/benchmark_results.md` |
| Bootstrap Δ −0.008 [−0.083, 0.065] p 0.88; −0.001 [−0.060, 0.064] p 0.98; −0.001 [−0.062, 0.065] p 0.98; seed-mean −0.003 [−0.066, 0.064] p 0.96 | `DER/verify_o3_parity.csv` (seed 42 also in thesis `ch04`) |
| 62% reduction | (1.282 − 0.491)/1.282 |

### §6.3 Table `tab:recon` and text

| Number(s) | Source |
|---|---|
| All WRMSSE, Δ, CI, p_Holm | `G15/r2_significance.md` (pooled table) and `G15/multiseed_leaderboard.md` |
| wls_var per-seed signs (+0.0008, −0.0029, −0.0095) | `G15/r2_significance.md` per-seed table |
| mint_shrink sig. on 2/3 seeds | idem (`n_sig_worse` = 2) |
| rel. sd 10% (wls_struct), 15% (ols), 0.4–3.9% others | `G15/multiseed_leaderboard.md` (`rel_std_%`) |
| 8.3% aggregates | `STAGE1_RESULTS.md` |
| wrmsse +0.37 = 76% | 0.3736/0.4914 |
| DM: 3 losses "better" on 2/3 seeds, projection_ols n.s. | `G15/multiseed_dm_vs_bu.csv`; `G15/r2_significance.md` headline |
| Seed 42 item RMSSE 0.782–0.860, total 0.283–2.316 | `G15/seed_42/reconciliation_study.md` (Level_10, Level_1 columns) |

### §6.4 Table `tab:stage2`

| Row | Source |
|---|---|
| Corrected 15 ep, 3 seeds: 0.491 → 0.865 / 0.886 / 0.892 | `G15/multiseed_leaderboard.md` |
| Corrected 30 ep, seed 42: 0.490 → 0.887 / 0.874 / 0.872 | `RECONCILIATION_RESULTS.md` (backbone 0.4896; `artifacts/G_study/seed_42/`) |
| Defective 10 ep, 3 seeds: 1.321 → 0.636 / 0.676 / 0.666 | `REGENERATION_RESULTS.md` Result 2; `artifacts/regen/multi_seed_leaderboard.md` |
| Defective 30 ep, seed 42: 1.282 → wrmsse 0.909 | `RECONCILIATION_RESULTS.md` (runs A–C, 0.90945) |

### §6.5 history

| Number(s) | Source |
|---|---|
| projection_ols 1.282 → 0.901, −30%, p < 0.001 | thesis `ch06` §history; `report/supervision_report_v3.tex` (Part I) |
| fingerprints −0.13 / −2 / 0.93; 0.58 / +6 / 0.83; std 548 vs 911; phase fix 0.510 on 26 days | `PHASE0_FINDINGS.md` |
| wrmsse vs levelwise_wls 0.904 vs 1.164 (28%) | `RECONCILIATION_RESULTS.md`; `REGENERATION_RESULTS.md` |
| 1.321 ± 0.010 → 0.636 ± 0.010 | `REGENERATION_RESULTS.md` |

### §7 reproducibility

| Number(s) | Source |
|---|---|
| 0.90945 ×3; files written four days before first commit | `RECONCILIATION_RESULTS.md` provenance table |
| erm 5.4× slower, 17% (−17.2%) different; variants 6–9 NaN; 10th never finished; 1–4 bit-identical | `REGENERATION_RESULTS.md` table; thesis `ch07` |
| Seed-instability table (Part I vs regenerated) | `REGENERATION_RESULTS.md` Result 2 table; Part I values also in `artifacts/multi_seed_leaderboard.md` |
| ETS: 0 of 3,049 orders agree; L1 0.49, categories ≈4.3; 2.589 → 0.576 | `AUD/BASELINE_AUDIT.md` §1 |
| N-BEATS: −28% at every level; 15 optimiser steps; 1.602 → 0.791 | `AUD/BASELINE_AUDIT.md` §2; thesis `ch07` (0.72 volume ratio ⇒ ≈28% low) |
| Clustered LSTM 28-day offset | thesis `ch04`, `ch07` |
| Stale code: 1.303 vs 0.490 (1.3029 vs 0.4896) | `STAGE1_RESULTS.md` |

---

## (b) Honest assessment of publishability

**What is new.**
1. To the project's knowledge, the first comparison of selective/structured SSMs
   with a Kaggle-style LightGBM on M5 (the literature check is from mid-2026 and
   must be repeated). The answer is parity on one store.
2. A clean, paired, exact-metric comparison at two development windows, now
   covering four neural families against four corrected baselines (the S4D /
   LSTM / MLP rows are new analyses of existing runs).
3. The finding that the architecture is not what matters: an LSTM and an MLP in
   the same framework match Mamba at 1/40 to 1/100 of its training time. This is
   the most useful practical statement in the Q1 half, and it cuts against an
   "SSMs for retail" framing.
4. The reconciliation compensation case (trainable losses halve the error of a
   phase-defective backbone and raise the error of a corrected one by 76%), and
   the bottom-level DM test reversing four verdicts relative to the metric.
5. A concrete catalogue of silent failures with quantified consequences.

**What is already known or unsurprising.**
- LightGBM is strong on M5; deep models with calendar covariates can approach it.
- Bottom-up is hard to beat when the bottom-level model is strong and aggregate
  base forecasts are worse; MinT theory predicts little gain when aggregates add
  no information.
- Process isolation, provenance, and "test the reported metric" are known good
  practice; the contribution is the documented, quantified case, not the advice.

**Main weaknesses (a reviewer will raise all of these).**
- **Single store.** 11 distinct aggregates; one series is 25% of the metric.
  The reconciliation conclusion cannot be generalised and the paper says so.
- **Single origin for reconciliation and for the 3-seed O3 parity.** O3 is the
  window on which the defect was found; the reconciliation study exists only
  there. Development windows O1/O2 were also used to develop the companion design.
- **Parity, not a win.** Q1's answer is "no significant difference on average,
  LightGBM significantly better on one of two windows".
- **Negative reconciliation result on a degenerate hierarchy.** Hard to sell as a
  finding about reconciliation; it is better framed as a cautionary case study.
- **Provenance gap in the reconciliation study.** It ran all methods per seed in
  one process before the isolation safeguard (Aug 2026). Internal checks show no
  corruption, but the paper's own reproducibility section makes this awkward.
- **Mixed protocols.** O3 Mamba: 15 epochs, non-held-out validation, oversampled
  aggregates; O1/O2 Mamba: 10 epochs, held-out, no aggregates.
- **No tuning parity**, LightGBM single run on O3, three seeds.
- **Overlap risk with the companion paper.** The O1/O2 neural runs are the
  companion's s5_cov cells; the draft states that they are reused and that only
  the comparisons with baselines are new. Editors may still see salami slicing
  unless the two submissions are clearly separated.

**Verdict.** As it stands: a solid workshop paper or a modest journal
submission whose value is the careful negative/cautionary content, not the
headline. It is not competitive for a top forecasting journal without at least
experiments E1, E2 and E5 below (cheap) and ideally E3. With E1+E2 (four windows,
ten stores for S4D/LSTM/MLP vs LightGBM) the Q1 half becomes a credible benchmark;
the reconciliation half stays a CA_1 case study unless E3/E6 are run.

**Recommended venue:** TMLR (reviews for correctness and evidence rather than
novelty; benchmark and negative results fit) after E1, E2 and E5. If the author
prefers a forecasting venue, *Journal of Forecasting* or MDPI *Forecasting*
(where Saleem et al. 2026 appeared). Avoid submitting to IJF while the companion
is under review there.

---

## (c) Candidate venues (no impact factors stated)

| Venue | Why it fits | Caveat |
|---|---|---|
| Transactions on Machine Learning Research (TMLR) | Accepts papers judged on correctness and evidence, including benchmarks and negative results; rolling submission | ML audience; will press on single store and on SSM relevance |
| Journal of Forecasting (Wiley) | Empirical forecasting comparisons, retail applications | Will want more than one store |
| *Forecasting* (MDPI) | Topical; the closest prior work (Saleem et al. 2026) is there; open access, fast | Article processing charge [AUTHOR: check] |
| A negative-results or time-series workshop at NeurIPS/ICML (e.g. "I Can't Believe It's Not Better") | Good fit for the compensation case and the reproducibility catalogue | [AUTHOR: check that the workshop runs in 2027 and its deadline]; workshop papers may not count as journal output |
| International Journal of Forecasting | Best topical fit | The companion targets IJF; do not submit both at once |

---

## (d) Experiments that would materially strengthen the paper (not run)

Costs from saved run times: Mamba 10 epochs ≈ 2 h MPS; S4D ≈ 6 min; LSTM ≈ 3 min;
MLP ≈ 1 min; LightGBM ≈ 20–35 s CPU; ETS ≈ 75 s CPU; N-BEATS ≈ 15–40 s CPU;
clustered LSTM ≈ 2.2 h CPU; G15-style Mamba (15 epochs + aggregates) ≈ 3.6 h MPS;
one Stage-2 loss ≈ 7–8 min MPS.

| # | Experiment | Why | Rough cost |
|---|---|---|---|
| E1 | Baselines (LightGBM ×3 seeds, ETS, N-BEATS ×3) at O4 and O5 on CA_1; Mamba s5_cov at O5 (3 seeds) | S4D/LSTM/MLP already have O4/O5 (5 seeds) and Mamba has O4 (3 seeds); doubles the windows for Q1 | ≈ 5 min CPU for baselines; ≈ 6 h MPS for Mamba O5. Check that `rerun_baseline.py` accepts O4/O5 |
| E2 | LightGBM (+ETS) at O1/O2 on the nine other stores | s5_cov runs exist for S4D/LSTM/MLP/PatchTST on all ten stores (3 seeds) and Mamba on TX_1, WI_1 (O1) in `artifacts/review_runs/runs/stores/`; makes Q1 a ten-store result for S4D | ≈ 30 min CPU (LightGBM) + ≈ 25 min (ETS) |
| E3 | Reconciliation study at O1/O2 with process isolation (G15-style backbone: aggregates ×25, 10 epochs, held-out validation; 4 post-hoc + 7 trainable, one process per variant) | Removes "O3 only" and the provenance gap; gives a second and third window | ≈ 15 h MPS backbones (3 seeds × 2 windows) + ≈ 5–6 h Stage-2 |
| E4 | Reconcile LightGBM post-hoc (`scripts/run_lgbm_mint.py`, needs aggregate base forecasts) | Answers "does reconciliation help the tree model?" | Minutes CPU (+ aggregate models) |
| E5 | Isolated re-run of G15 `erm` and `sharq_inspired` from the saved G15 weights | Closes the provenance gap on the existing table (verification on O3, not a new claim) | ≈ 50 min MPS |
| E6 | Reconciliation on a richer hierarchy: all ten stores jointly (30,490 items) with an LSTM or MLP backbone (cheap families), or an external hierarchy such as Australian tourism | The only way to test the general reconciliation claim | LSTM/MLP: hours; Mamba: ≈ 10× series ⇒ ≈ 20 h per run on MPS, realistic only on a CUDA GPU. Tourism data not in repo [AUTHOR] |
| E7 | Equal-budget tuning (e.g. 20-config random search on O1 validation) for LightGBM, LSTM and MLP | Removes the "untuned" objection | LightGBM/MLP/LSTM: < 2 h; Mamba prohibitive on MPS |
| E8 | Five seeds for LightGBM at O1/O2 | Matches the five neural seeds already available | ≈ 2 min CPU |

---

## (e) Contradictions and defects found between documents

1. **Brief vs. repository: ETS+MinT and N-BEATS are no longer suspected
   defects.** They were audited and corrected (`AUD/BASELINE_AUDIT.md`, thesis
   Ch. 4 and Ch. 7): ETS 2.589 → 0.576 (identifier permutation + a no-op MinT
   step); N-BEATS 1.602 → 0.791 (MAE default loss + epochs passed as steps). The
   paper uses the corrected versions and keeps the "lightly tuned" caveat for
   N-BEATS. Note: the corrected N-BEATS configuration was selected on department
   subsets **scored on the O3 test window** (`BASELINE_AUDIT.md` §2.3), i.e.
   selection on O3.
2. **The reconciliation study (G15) predates process isolation.**
   `scripts/run_full_pipeline.sh` runs `run_reconciliation_study.py`, which loops
   over all seven trainable losses in one interpreter; the forecast files are
   dated 31 Aug 2026, before the 27 Sep discovery of shared-process corruption.
   `erm` is fifth in the loop, the same position as in the corrupted September
   sweep. Thesis `ch03` §Harness says the safeguards apply "to every experiment
   reported from Chapter 5 onward", which would include Ch. 6; Ch. 6 does not
   mention this. Internal checks (levelwise_wls after erm reproduces wrmsse to
   5.9e-5; erm runtime normal) suggest no corruption. Also, the G15 forecasts have
   no provenance manifests and the G15 Stage-1 summaries have no `git_sha`.
3. **Thesis Ch. 6 "attractor" claim is contradicted by the regenerated
   ablation.** Ch. 6 (and `RECONCILIATION_RESULTS.md`) say Stage-2 "ends at
   roughly the same WRMSSE whatever the quality of its starting point" (≈0.87–0.90).
   The regenerated, one-code-state ablation on the 10-epoch defective backbone
   ends at 0.636–0.676 (`REGENERATION_RESULTS.md`). The defective-backbone row of
   thesis Table `tab:recon-attractor` (0.901 / 0.904 / 0.904) comes from the
   June Part I table, which `RECONCILIATION_RESULTS.md` says cannot be attributed
   to committed code (only `wrmsse` was later re-run from those weights: 0.909).
   The draft reports the end points honestly and does not claim an attractor.
4. **Brief: "trainable losses collapse to about 0.87–0.89".** True only for the
   three metric-aligned losses (G15: 0.865–0.892; 30-epoch seed 42: 0.872–0.887).
   `sharq_inspired` 1.276, `diff_mint_log` 1.602, `erm` 1.804.
5. **Clustered LSTM at O2.** Thesis `ch04` Table `tab:dev-origins` and
   `RESEARCH_SUMMARY.md` give 0.764 ± 0.015; the saved runs
   (`SS/stride_study.md`: 0.7539, 0.7422, 0.7747) give 0.757 ± 0.016. The paper
   uses 0.757.
6. **Mamba item-level RMSSE on O3.** Thesis `ch04` Table `tab:parity` and
   `scripts/make_figures.py` (figure `levels.pdf`) use 0.785; the G15 per-seed
   Level_10 values average 0.78446 → 0.784. The paper uses 0.784 and flags the
   figure with an [AUTHOR] note.
7. **Significance of O3 parity.** `report/supervision_report_v4.tex` says "no seed
   achieves significance (best case p = 0.07)"; `STAGE1_RESULTS.md` gives DM
   p = 0.12 (30-epoch seed 42); thesis gives exact-metric p = 0.88 (seed 42).
   These are different tests (bottom-level DM vs exact metric). Recomputed
   exact-metric p: 0.88, 0.98, 0.98 for seeds 42, 1, 7.
8. **`PROGRESS_AND_TODO.md` T1/T2 numbers are stale.** "Development origins:
   0.581 vs 0.590", "ETS 0.599", "clustered LSTM 0.808", "N-BEATS 0.816" do not
   match `SS/vs_baselines_pooled.csv` (Mamba 0.571, LightGBM 0.562, ETS 0.588,
   clustered LSTM 0.790, N-BEATS 0.815, pooled over O1/O2).
9. **Thesis Ch. 6 "bottom-level RMSSE 0.7538 vs 0.7516 on seed 1"** comes from
   `report/supervision_report_v3.tex` (an earlier, pre-G15 run). G15 seed 1 gives
   mean bottom RMSSE 0.75443 (BU) vs 0.76821 (`wrmsse`). Not used in the paper.
10. **Several "first-trained Mamba" values exist**: 1.282 (seed 42, 30 epochs,
    `artifacts/seed_42/`), 1.295 (`artifacts/ssm_benchmark_results.md`),
    1.279 ± 0.007 (Part I three seeds, `artifacts/multi_seed_leaderboard.md`),
    1.321 ± 0.010 (regenerated, 10 epochs), 1.264 (26-day window, `PHASE0`). The
    paper uses 1.282 and 1.321, each labelled.
11. **Two different "corrected" O3 backbones** are mixed in thesis Ch. 6: the
    main table uses G15 (15 epochs, 3 seeds, 0.4914), the attractor table uses
    the 30-epoch seed-42 G run (0.4896). The paper labels both.
12. **Epoch budget.** The brief's "10-epoch budget" rests on validation curves
    (`REGENERATION_RESULTS.md`, `supervision_report_v4.tex`) that the
    validation-not-held-out defect taints; the 15-epoch choice for G15 came from
    the training-loss curve of the 30-epoch run (`STAGE1_RESULTS.md`). The paper
    cites neither validation curve as evidence, consistent with thesis Ch. 3.
13. **O4/O5.** The brief asks to use O4/O5 where results exist. Neural s5_cov runs
    exist there (S4D/LSTM/MLP/PatchTST 5 seeds O4/O5; Mamba O4 3 seeds) but no
    baseline was run at O4/O5, so no comparison is possible (see E1).
14. **Four items absent from the feature table.** Sequence-model summaries record
    `n_series: 3045`; `BASELINE_AUDIT.md` says four ids are missing from
    `features.parquet`. How those four are forecast for the 3,049-series score
    by the sequence models was not checked; the paper does not mention it.
    [AUTHOR: confirm.]
15. **README "Experiment E — LightGBM + MinT"** is listed with result "TBD"; no
    output exists, so the paper states that LightGBM was not reconciled.

---

## Open [AUTHOR] items in `main.tex`

1. Author list and affiliations.
2. Citation of the companion paper (no bib entry; every "cite companion" marker).
3. Repeat the literature check behind "no SSM evaluated on M5 or compared with LightGBM".
4. Figure `levels.pdf` plots item RMSSE 0.785; the table says 0.784.
5. DOI of the archived code version; confirm `paper_secondary/` is in the archive.
6. Acknowledgements / funding.
7. Venue choice (not in the .tex; see §c).

Bibliography: `refs.bib` holds the 33 cited entries copied verbatim from
`thesis/refs.bib`. That file notes that most entries were written from
background knowledge and still need checking against the published record.
