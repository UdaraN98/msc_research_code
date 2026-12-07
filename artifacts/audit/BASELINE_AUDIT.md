# Baseline audit: ETS+MinT and N-BEATS

**CA_1 · 3,049 bottom / 9,180 series · h = 28 · test d_1914–1941 (O3) · audited 2026-12-07**

## Headline

| model | June 2026 WRMSSE | cause | after |
|---|---:|---|---:|
| ETS+MinT | 2.589 | **Code bug.** Every bottom forecast was written under another item's id. | **0.576** (MinT-WLS), 0.589 (bottom-up); full CA_1, CPU |
| N-BEATS-I (15 steps) | 1.602 | **Modelling choice, not a code bug.** neuralforecast's default **MAE** loss gives a median forecaster, which under-forecasts every aggregate. 15 steps is also less than one pass over the series. | With MSE and early stopping, the department subsets go from MAE ≈ 1.8–1.9 to **0.78–0.84** (mean of 3 seeds). Full CA_1 rerun still to do. |
| N-BEATS-I (1000 steps) | 1.674 | Same cause: the longer the model trains, the closer it gets to the median. | see above |

Neither anomaly is a date misalignment, a phase shift, or a problem in
`compute_wrmsse`.

---

## 1. ETS+MinT

### 1.1 Symptom (June forecasts, `artifacts/ets_mint_forecasts.csv`)

`scripts/audit_baselines.py --forecasts …/ets_mint_forecasts.csv` gives:

| | Level 1 | Level 4 (cat) | Level 5 (dept) | Level 12 | WRMSSE |
|---|---:|---:|---:|---:|---:|
| June, as written | 0.492 | 4.308 | 4.114 | 1.444 | 2.589 |
| June, ids relabelled (see 1.2) | 0.492 | **0.524** | **0.555** | **0.787** | **0.589** |

* **Coherence is fine.** The evaluator aggregates the bottom rows through S, so
  the sum of the categories matches the total to 2e-11. The bad RMSSEs do not
  come from an incoherent forecast. They come from a coherent forecast whose
  bottom series carry the wrong labels.
* **Category volume ratio (forecast / actual over the test window), as written:**
  FOODS **0.40**, HOBBIES **1.35**, HOUSEHOLD **2.47**. The store total is
  0.94. Each category's correlation with its actuals is still 0.74–0.94. The
  weekly shape is right but the levels belong to other items.
* **Dates match** the test window (2016-04-25 to 2016-05-22). The store-total
  phase fingerprint has `best_shift = 0` (corr 0.947).

### 1.2 Root cause

`m5_baselines/data/hierarchy.py:57` sets the S **columns** (`order['bottom']`)
in sales-CSV order: HOBBIES, HOUSEHOLD, FOODS. The Level-12 **rows**, built at
`hierarchy.py:85` with `groupby(..., sort=True)`, are sorted by name: FOODS,
HOBBIES, HOUSEHOLD. In the real S, row `n_all − n_bottom + i` maps to column
`i` for **0** of the 3,049 items.

The June `ETSMinTModel.predict` read the rows by position
(`m5_baselines/models/ets_mint.py:156-165` at `dd11bfd`):

```python
bottom_start = len(self._all_ids) - len(self._bottom_ids)
for i, uid in enumerate(self._bottom_ids):
    row_idx = bottom_start + i            # row of the i-th SORTED item
    ... 'series_id': uid, 'point_forecast': fc_reconciled[row_idx, j]
```

So the forecast for the i-th name-sorted item was written under the i-th
CSV-order id. FOODS forecasts, the high-volume ones, landed on HOBBIES and
HOUSEHOLD ids, and the other way round. The store total is invariant to that
permutation, which is why Level 1 looked fine.

**Proof without refitting.** Undo the permutation on the June file
(`--relabel-ets`): WRMSSE drops to 0.589. Then refit with the fixed code in
bottom-up mode. Those forecasts match the relabelled June forecasts to
**1.2e-5** (85,372 values), so the current code is the code that produced the
June ETS artifacts, bug included.

### 1.3 Second defect: the "MinT" step did nothing

The June code reconciled `fc_all = S @ fc_b` (`ets_mint.py:135`). Bottom-up
forecasts are already coherent, and any MinT projection `S G` with `G S = I`
returns them unchanged. The June model was therefore **bottom-up ETS**, and
the W construction (`S² @ σ²_bottom`, `ets_mint.py:115-116`) never mattered.
I ruled out the W formula, aggregate base forecasts mis-mapped onto other
rows, and a training window that differs between levels as causes of the
June numbers: no aggregate base forecasts existed.

### 1.4 Fix (`967538b`)

* `predict()` takes reconciled bottom forecasts from the reconciled bottom
  vector, which is in S column order, so `recon[i]` belongs to
  `bottom_ids[i]`. It never indexes S rows by position.
* Every aggregate row of S (with more than one child, 33 rows for CA_1) now
  gets its own ETS(A,A,A, m=7) fit on its own history. The single-child rows
  (Levels 10–12) reuse the bottom fit. W is the diagonal of each series'
  in-sample residual variance, i.e. MinT-WLS with the variance estimator.
  `models.ets_mint.reconciliation: bottom_up` reproduces the old (fixed-id)
  behaviour.
* `mint_wls()` is a separate, tested function. It uses Cholesky `solve` and
  falls back to `lstsq`. ETS fits run in parallel through joblib
  (`models.ets_mint.n_jobs`). The forecast dates now come from the global
  last training date, not from the first series.
* Tests in `tests/test_ets_mint.py`, all on a toy hierarchy whose leaf block
  is name-sorted while its columns are not, like the real S:
  MinT is a projection on coherent input; closed-form OLS split plus
  coherence; per-id forecasts track their own series in both modes (the June
  code fails this, with HOBBIES_1_002 getting 213 against a true level of 5);
  the reconciled output is coherent and dated right after train; aggregates
  get their own base forecasts.

### 1.5 Before / after (full CA_1, CPU, 77 s each with 6 jobs)

| run | WRMSSE | mean RMSSE (bottom) | L1 | L4 | L5 | L12 |
|---|---:|---:|---:|---:|---:|---:|
| June (`artifacts/benchmark_results.csv`) | 2.5895 | 1.6375 | 0.4915 | 4.3079 | 4.1144 | 1.4441 |
| fixed, `bottom_up` | 0.5892 | 0.7546 | 0.4915 | 0.5236 | 0.5554 | 0.7865 |
| **fixed, `mint_wls` (new default)** | **0.5760** | 0.7546 | **0.4690** | **0.5061** | **0.5423** | 0.7866 |

Levels 2/3, 6/8 and 7/9 equal Levels 1, 4 and 5 for a single store. LightGBM
is 0.4946 on the same split. ETS+MinT is now a sane second-place statistical
baseline, not an outlier. MinT-WLS improves on bottom-up at every aggregate
level and is neutral at the bottom. That fits
`RECONCILIATION_RESULTS.md`, where `wls_var` was the only post-hoc method that
did not lose to bottom-up.

A department subset cannot show the bug: within one department the CSV order
is already sorted. That is why ETS was confirmed on full CA_1. FOODS_1
subset, fixed code: bottom-up 0.833, MinT-WLS 0.767.

---

## 2. N-BEATS-I

### 2.1 Symptom (June forecasts)

| June file | WRMSSE | L1 | L4 | L12 | total vol ratio | median bottom ratio | total fingerprint |
|---|---:|---:|---:|---:|---:|---:|---|
| `nbeats_forecasts.csv` (15 steps) | 1.602 | 1.953 | 1.843 | 0.840 | **0.721** | 0.51 | corr₀ −0.12, best shift 3 (corr 0.41) |
| `nbeats_full_forecasts.csv` (1000 steps) | 1.674 | 2.036 | 1.962 | 0.812 | **0.660** | 0.08 | corr₀ 0.92, **best shift 0** |

* **Every level is biased down by the same factor.** The volume ratio is 0.72
  at all 12 levels in the 15-step file and 0.66 in the 1000-step file, with
  every category between 0.49 and 0.73. This is a level bias, not a
  structural or ordering error. The forecast file is keyed by id (`FOODS_…`
  sorted), and the evaluator pivots by id, so the ordering bug in section 1
  cannot occur here.
* **Bottom RMSSE stays near 0.8 because the 0.8 is cheap.** An all-zero
  forecast already scores Level-12 RMSSE 1.29. A forecast of each series'
  28-day median scores **WRMSSE 1.590, L1 1.898, L12 0.854, volume ratio
  0.72**, almost the same as the June 15-step N-BEATS.
* **Dates and phase are fine.** The forecast dates are the test dates. The
  1000-step forecast's fingerprint has best shift 0 (corr 0.92). Shifting it
  by ±1 day worsens WRMSSE (−1 day: 1.994, +1 day: 1.895). The 15-step
  forecast has almost no weekly shape (corr₀ −0.12), so its "best shift 3"
  is noise from an untrained network, not a phase lock.
* **Oracle rescale (diagnostic only, it uses test volume).** Multiplying the
  1000-step forecasts by 1/0.66 gives **WRMSSE 0.774, L1 0.509**. The shape
  is good and only the level is wrong. The same rescale of the 15-step file
  gives only 1.115, because that network is also under-trained.

### 2.2 Root cause

`m5_baselines/models/nbeats.py:38-47` (`dd11bfd`) builds `NBEATS(...)` without
a `loss`. In neuralforecast 3.1.9 that means **`loss=MAE()`**, and the
validation loss is MAE too. Minimising MAE gives the conditional
**median**. Most M5 bottom series are intermittent, so their median is 0 or
close to it. Summed medians fall well short of summed means, and the gap
grows as the model fits the median better. That explains both "bottom fine,
aggregates bad" and "1000 steps worse than 15". On HOBBIES_1 the MAE run also
gets worse with more steps (1.51 → 1.87). Its MAE validation loss keeps
improving throughout (1.31 → 0.95), so early stopping on an MAE validation
loss would not have caught this.

Contributing factors, not the cause:

* `max_steps = self.epochs` (`nbeats.py:24,41`). `epochs: 15` in
  `configs/default.yaml:57` is **15 optimiser steps**. With batch_size 128 that
  is about 0.6 of one pass over 3,047 series. The 15-step model is
  under-trained (no weekly shape), but more MAE steps make WRMSSE worse, not
  better.
* Series dropped at `nbeats.py:111-118`: there are **6** missing ids, not 2.
  Four are not in `features.parquet` at all, and two (FOODS_2_248,
  FOODS_2_379) have fewer than 29 rows. Together they sold **31 units** of
  133,929 in the test window, so the effect is negligible. They are now
  forecast with their history mean instead of zeros.

Ruled out: date misalignment (dates equal, shift test above), a phase shift
(fingerprint), a horizon offset (shifting by −28 days gives no overlap and
WRMSSE 4.35), the train+val concat (correct: neuralforecast forecasts from
the end of val, which is the test window), `step_size` (the default 1 gives
contexts ending on all 7 weekday phases, so no stride aliasing),
`start_padding_enabled` (affects only series shorter than `input_size`), and
the RobustScaler (see the grid: with MAE, removing it does not help).

### 2.3 Subset experiments (CPU, seed 42, `scripts/audit_nbeats_grid.sh <DEPT>`)

Hierarchy rebuilt per department (S columns for that department, every row
with a child). Levels 1–9 are then the department total.

FOODS_1 (216 series):

| config | WRMSSE | L1 (dept total) | L12 | vol ratio | corr₀ | runtime s |
|---|---:|---:|---:|---:|---:|---:|
| MAE · robust · 15 steps (June config) | 1.932 | 2.281 | 0.882 | 0.54 | 0.07 | 4 |
| MAE · robust · 1000 | 1.774 | 2.077 | 0.865 | 0.58 | 0.77 | 65 |
| MAE · identity · 1000 | 1.728 | 2.015 | 0.866 | 0.59 | 0.74 | 33 |
| MSE · robust · 15 | 0.830 | 0.808 | 0.896 | 1.02 | 0.43 | 3 |
| MSE · robust · 1000 | 0.831 | 0.829 | 0.837 | 0.89 | 0.78 | 38 |
| MSE · robust · ES (patience 5 × 50 steps, ≤ 3000) | 0.813 | 0.800 | 0.850 | 0.91 | 0.70 | 16 |
| MSE · standard · 1000 | 0.796 | 0.780 | 0.843 | 0.91 | 0.82 | 35 |
| MSE · identity · 1000 | 0.972 | 1.018 | 0.833 | 0.83 | 0.77 | 33 |
| MSE · standard · ES (patience 5 × 50 steps, ≤ 3000) | 0.776 | 0.750 | 0.854 | 0.92 | 0.79 | 17 |

HOBBIES_1 (416 series):

| config | WRMSSE | L1 (dept total) | L12 | vol ratio | corr₀ | runtime s |
|---|---:|---:|---:|---:|---:|---:|
| MAE · robust · 15 steps (June config) | 1.512 | 1.734 | 0.845 | 0.66 | 0.04 | 3 |
| MAE · robust · 1000 | 1.872 | 2.219 | 0.833 | 0.53 | 0.66 | 41 |
| MAE · identity · 1000 | 1.806 | 2.132 | 0.829 | 0.55 | 0.59 | 37 |
| MSE · robust · 15 | 0.952 | 0.996 | 0.819 | 0.87 | 0.47 | 4 |
| MSE · robust · 1000 | 0.770 | 0.762 | 0.795 | 0.97 | 0.76 | 38 |
| MSE · robust · ES (patience 5 × 50 steps, ≤ 3000) | 0.801 | 0.800 | 0.803 | 0.99 | 0.64 | 19 |
| MSE · standard · 1000 | 0.781 | 0.775 | 0.798 | 0.97 | 0.72 | 37 |
| MSE · identity · 1000 | 0.790 | 0.787 | 0.799 | 0.98 | 0.65 | 37 |
| MSE · standard · ES (patience 5 × 50 steps, ≤ 3000) | 0.786 | 0.782 | 0.797 | 0.97 | 0.68 | 14 |

`vol_ratio` is the summed forecast over summed actuals for the department,
and `corr_shift0` is the department-total weekly-shape correlation. Fixed ETS
on FOODS_1 for reference: MinT-WLS 0.767, bottom-up 0.833.

Reading:

1. **Loss is the dominant factor.** Switching MAE to MSE cuts WRMSSE by more
   than half on both departments at the same budget, and the volume ratio
   rises from 0.53–0.66 to about 0.9–1.0.
2. **Budget:** with MSE, 15 steps is already close to the volume but has
   little weekly shape. Early stopping on val MSE gets the shape without
   over-fitting.
3. **Scaler:** second-order. With MSE, `identity` is much worse on FOODS_1
   (0.97, where high-volume series dominate the loss) but fine on HOBBIES_1.
   Over three seeds, `robust` and `standard` cannot be told apart (table
   below).
4. **More training with MAE makes WRMSSE worse** on HOBBIES_1 (1.51 → 1.87),
   which reproduces the June "1000 steps is worse" result in miniature.

Seed check (WRMSSE, seeds 1 / 7 / 42):

| dept | config | s1 | s7 | s42 | mean ± sd |
|---|---|---:|---:|---:|---:|
| FOODS_1 | MAE · robust · 1000 | 1.824 | 1.841 | 1.774 | 1.813 ± 0.035 |
| FOODS_1 | MSE · robust · ES | 0.793 | 0.888 | 0.813 | 0.831 ± 0.050 |
| FOODS_1 | MSE · standard · ES | 0.785 | 0.767 | 0.776 | 0.776 ± 0.009 |
| HOBBIES_1 | MAE · robust · 1000 | 1.865 | 1.918 | 1.872 | 1.885 ± 0.029 |
| HOBBIES_1 | MSE · robust · ES | 0.826 | 0.825 | 0.801 | 0.817 ± 0.015 |
| HOBBIES_1 | MSE · standard · ES | 0.839 | 0.881 | 0.786 | 0.835 ± 0.048 |

Early stopping stopped after 350–1,050 steps (logged validation
trajectories are in `artifacts/audit/nb_*.log`). On the full store that is
about 15–45 passes over the 3,047 series.

### 2.4 Changes (`834ca69`)

These are opt-in, and the defaults reproduce the historical behaviour
(`loss: mae`, `scaler_type: robust`, `epochs` read as `max_steps`):
`models.nbeats.{max_steps, loss, scaler_type, early_stop_patience_steps,
val_check_steps, input_size_mult, windows_batch_size, accelerator,
progress_bar, default_root_dir}`. Dropped short series get a mean forecast.
After fitting, the model logs the trained steps and the validation
trajectory. Tests are in `tests/test_nbeats_baseline.py`: the legacy key
mapping, the loss reaching neuralforecast, the fallback forecasts, and a
tiny CPU fit covering a short series with dates right after val.

---

## 3. Recommended full reruns (CPU batch)

`scripts/rerun_baseline.py` runs one baseline. It writes to
`artifacts/audit/<name>/` (forecasts, per-series RMSSE, `results.csv`) and
never touches `artifacts/benchmark_results.csv`. Torch is forced onto the CPU
(`accelerator='cpu'`; Lightning reports "GPU available: True (mps), used:
False"). Run from the repo root with the project venv:

```bash
PY=.venv/bin/python

# ETS+MinT (≈1.5 min each with 6 jobs; CPU only)
$PY scripts/rerun_baseline.py --model ets_mint --tag mint_wls \
    --set models.ets_mint.reconciliation=mint_wls models.ets_mint.n_jobs=6
$PY scripts/rerun_baseline.py --model ets_mint --tag bottom_up \
    --set models.ets_mint.reconciliation=bottom_up models.ets_mint.n_jobs=6

# N-BEATS-I, recommended config, three seeds (matching the repo's 42/1/7)
for s in 42 1 7; do
  $PY scripts/rerun_baseline.py --model nbeats --seed $s --tag mse_es_s$s --set \
      models.nbeats.loss=mse models.nbeats.scaler_type=robust \
      models.nbeats.max_steps=3000 models.nbeats.early_stop_patience_steps=5 \
      models.nbeats.val_check_steps=50
done

# N-BEATS-I, June config on the current code (checks the 1.602 reproduces)
$PY scripts/rerun_baseline.py --model nbeats --tag june --set models.nbeats.max_steps=15

# Tabulate
$PY scripts/audit_baselines.py --summarise artifacts/audit/ets_mint_* artifacts/audit/nbeats_* \
    --out artifacts/audit/summary_full.csv
```

The recommended N-BEATS config, and why:

| key | value | reason |
|---|---|---|
| `loss` | `mse` | Gives a conditional-mean forecast, which sums correctly up the hierarchy. MAE (the median) is the root cause. This is the one change that matters (≈ 1.85 → ≈ 0.8 on both departments, all seeds). Its validation loss (MSE on d_1886–1913) is also what early stopping watches. |
| `scaler_type` | `robust` (unchanged) | Not distinguishable from `standard` over 3 seeds. Keeping it changes one thing at a time relative to June. `standard` is an equally defensible alternative. |
| `max_steps` | 3000 (cap) | Never reached on the subsets. It only bounds runtime. |
| `early_stop_patience_steps` / `val_check_steps` | 5 / 50 | Stops 250 steps after the last improvement in val MSE. Replaces both the 15-step under-training and the 1000-step guess. |
| seeds | 42, 1, 7 | The seed sd is 0.01–0.05 on the subsets, comparable to the gaps between configs. Report the mean. |

`batch_size` 128, `input_size` 56 (2h), `windows_batch_size` 1024 and lr
1e-3 are unchanged from June. Expected CPU time on full CA_1 is a few
minutes per seed. That is an extrapolation from about 15–20 s per subset
run, because the step cost does not depend on the number of series, but
validation and prediction scale with it. It has not been measured.

To refresh the main table through `scripts/run_pipeline.py` instead, add the
same keys under `models.nbeats` in a copy of `configs/default.yaml` and pass
`--config <copy> --artifacts-dir artifacts/rerun_2026-12`. ETS needs no config
change, because `mint_wls` is now the default.

---

## 4. Open questions and caveats

* **N-BEATS has not been rerun on full CA_1.** Per the audit brief, the
  N-BEATS fix was confirmed on two department subsets only. So the current
  code has not been shown to reproduce the June 1.602. The June file's
  signature (volume ratio 0.72 at every level, matching a median-of-28-days
  forecast) and the subset behaviour (MAE gets worse with more steps on
  HOBBIES_1) point strongly to the same mechanism. The `--tag june` command
  above settles it.
* `nbeats_full` (1000 steps) came from `nbeats_full.py`, whose source is lost
  (README, "Known gaps"). Its forecasts contain only bottom ids and show the
  same MAE signature, but its exact config cannot be checked.
* neuralforecast early stopping does **not** restore the best checkpoint. The
  final weights are from up to `patience × val_check_steps` steps after the
  best validation point. That is acceptable with a flat validation curve, but
  worth knowing.
* Early stopping uses the val window d_1886–1913 for model selection. That is
  legitimate for the O3 test window. For O1/O2 the same code uses each
  origin's own val window.
* The single-store hierarchy repeats each bottom series three times (Levels
  10–12), so MinT-WLS counts every bottom fit with three times the weight of
  a unique row. A multi-store run would not have this. It does not affect
  the conclusion (bottom RMSSE is unchanged).
* Subset WRMSSEs are not comparable with full-CA_1 WRMSSEs (different level
  structure and weights). Compare them only within a department.
