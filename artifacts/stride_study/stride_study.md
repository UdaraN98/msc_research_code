# Stride study: aggregated results

Source: `artifacts/stride` (5 completed runs; code SHA(s) `434cc1bedc48`).
Regenerate: `python scripts/aggregate_stride_study.py --n-boot 2000`.

**Partial batch**: 19 of 24 default-grid Mamba runs not complete yet: O2/s7_cov/seed_42, O2/s5_nocov/seed_42, O2/s5_cov/seed_42, O1/s7_nocov/seed_1, O1/s7_cov/seed_1, O1/s5_nocov/seed_1, O1/s5_cov/seed_1, O2/s7_nocov/seed_1, O2/s7_cov/seed_1, O2/s5_nocov/seed_1, O2/s5_cov/seed_1, O1/s7_nocov/seed_7, O1/s7_cov/seed_7, O1/s5_nocov/seed_7, O1/s5_cov/seed_7, O2/s7_nocov/seed_7, O2/s7_cov/seed_7, O2/s5_nocov/seed_7, O2/s5_cov/seed_7.

All WRMSSE values are recomputed from each run's forecast CSV on the full 3,049-series bottom level (12 levels, 9,180 series) with the train/test split of its origin, and match the run summaries to max |diff| = 4.7e-07 (tolerance 1e-6).

## (a) Runs

| batch   | model        | origin   | cell     |   stride | cov   |   seed |   wrmsse |     L1 |    L10 |   best_epoch |   best_shift |   corr_shift0 |   n_epochs | git_sha      |
|:--------|:-------------|:---------|:---------|---------:|:------|-------:|---------:|-------:|-------:|-------------:|-------------:|--------------:|-----------:|:-------------|
| current | mamba_global | O1       | s5_cov   |        5 | True  |     42 |   0.5699 | 0.3758 | 0.7827 |            6 |            0 |        0.9496 |         10 | 434cc1bedc48 |
| current | mamba_global | O1       | s5_nocov |        5 | False |     42 |   0.8279 | 0.8099 | 0.7883 |           10 |            0 |        0.8547 |         10 | 434cc1bedc48 |
| current | mamba_global | O1       | s7_cov   |        7 | True  |     42 |   1.6331 | 1.9875 | 0.8505 |            6 |           -3 |       -0.2210 |         10 | 434cc1bedc48 |
| current | mamba_global | O1       | s7_nocov |        7 | False |     42 |   1.3651 | 1.5972 | 0.8351 |            9 |           -2 |       -0.2233 |         10 | 434cc1bedc48 |
| current | mamba_global | O2       | s7_nocov |        7 | False |     42 |   1.3482 | 1.5812 | 0.8372 |           10 |           -2 |       -0.2203 |         10 | 434cc1bedc48 |

## (b) Mean ± std over seeds

std is the sample std (ddof 1); nan with one seed.

| batch   | model        | origin   | cell     |   stride | cov   |   n_seeds |   seeds |   wrmsse_mean |   wrmsse_std |   L1_mean |   L10_mean |   best_shifts |
|:--------|:-------------|:---------|:---------|---------:|:------|----------:|--------:|--------------:|-------------:|----------:|-----------:|--------------:|
| current | mamba_global | O1       | s5_cov   |        5 | True  |         1 |      42 |        0.5699 |          nan |    0.3758 |     0.7827 |             0 |
| current | mamba_global | O1       | s5_nocov |        5 | False |         1 |      42 |        0.8279 |          nan |    0.8099 |     0.7883 |             0 |
| current | mamba_global | O1       | s7_cov   |        7 | True  |         1 |      42 |        1.6331 |          nan |    1.9875 |     0.8505 |            -3 |
| current | mamba_global | O1       | s7_nocov |        7 | False |         1 |      42 |        1.3651 |          nan |    1.5972 |     0.8351 |            -2 |
| current | mamba_global | O2       | s7_nocov |        7 | False |         1 |      42 |        1.3482 |          nan |    1.5812 |     0.8372 |            -2 |

## (c) Paired 2x2 effects

Within each (model, origin, seed). delta < 0: the first-named cell has the lower (better) WRMSSE. CI and p: circular 7-day block bootstrap of the exact WRMSSE contrast over test days (2000 resamples; all terms resampled on the same days). This captures test-day sampling noise for a fixed trained model; training-seed variance enters only through the pooled table below.

| batch   | model        | origin   |   seed | effect       |   delta |   ci_low |   ci_high |   p_value |
|:--------|:-------------|:---------|-------:|:-------------|--------:|---------:|----------:|----------:|
| current | mamba_global | O1       |     42 | stride_nocov |  0.5372 |   0.4732 |    0.6087 |    0.0010 |
| current | mamba_global | O1       |     42 | stride_cov   |  1.0632 |   0.9502 |    1.1429 |    0.0010 |
| current | mamba_global | O1       |     42 | cov_at_s7    |  0.2680 |   0.1945 |    0.3454 |    0.0010 |
| current | mamba_global | O1       |     42 | cov_at_s5    | -0.2580 |  -0.3311 |   -0.1698 |    0.0010 |
| current | mamba_global | O1       |     42 | interaction  |  0.5260 |   0.4498 |    0.5827 |    0.0010 |

### Pooled across (origin, seed)

paired_delta_summary: n_negative = pairs with delta < 0; exact two-sided sign test; Wilcoxon only for n >= 6. n_sig_pos / n_sig_neg = pairs whose bootstrap p < 0.05 in each direction. With n pairs the smallest attainable sign-test p is 2^(1-n).

| batch   | model        | effect       |   n_pairs | pairs   |   mean_delta |   min_delta |   max_delta |   n_negative |   n_sig_pos |   n_sig_neg |   sign_p | wilcoxon_p   |
|:--------|:-------------|:-------------|----------:|:--------|-------------:|------------:|------------:|-------------:|------------:|------------:|---------:|:-------------|
| current | mamba_global | stride_nocov |         1 | O1/42   |       0.5372 |      0.5372 |      0.5372 |            0 |           1 |           0 |   1.0000 |              |
| current | mamba_global | stride_cov   |         1 | O1/42   |       1.0632 |      1.0632 |      1.0632 |            0 |           1 |           0 |   1.0000 |              |
| current | mamba_global | cov_at_s7    |         1 | O1/42   |       0.2680 |      0.2680 |      0.2680 |            0 |           1 |           0 |   1.0000 |              |
| current | mamba_global | cov_at_s5    |         1 | O1/42   |      -0.2580 |     -0.2580 |     -0.2580 |            1 |           0 |           1 |   1.0000 |              |
| current | mamba_global | interaction  |         1 | O1/42   |       0.5260 |      0.5260 |      0.5260 |            0 |           1 |           0 |   1.0000 |              |

Contrasts: `stride_nocov` = stride effect, no cov: s7_nocov - s5_nocov; `stride_cov` = stride effect, with cov: s7_cov - s5_cov; `cov_at_s7` = covariate effect at stride 7: s7_cov - s7_nocov; `cov_at_s5` = covariate effect at stride 5: s5_cov - s5_nocov; `interaction` = interaction: (s7_cov - s5_cov) - (s7_nocov - s5_nocov).

## (d) Phase shift vs stride-aliasing prediction

expected_offset = (inference_end - 56) mod gcd(stride, 7) with start-anchored windows (m5_baselines/phase_lock.py); inference_end = train+val rows per series (shown for the longest series; offset_share = fraction of series with the modal offset). A positional model is predicted to show best_shift ≡ -offset (mod 7). best_shift is from the run summary (train_stage1.py scans -6..6); fp_best_shift is recomputed from the forecast CSV with phase_fingerprint (scans -3..3).

| batch   | model        | origin   | cell     |   seed |   stride |   inference_end |   expected_offset |   offset_share |   expected_shift |   best_shift | matches_expected   |   fp_best_shift |   corr_shift0 |   fp_corr_best |
|:--------|:-------------|:---------|:---------|-------:|---------:|----------------:|------------------:|---------------:|-----------------:|-------------:|:-------------------|----------------:|--------------:|---------------:|
| current | mamba_global | O1       | s5_cov   |     42 |        5 |            1675 |                 0 |         1.0000 |                0 |            0 | True               |               0 |        0.9496 |         0.9496 |
| current | mamba_global | O1       | s5_nocov |     42 |        5 |            1675 |                 0 |         1.0000 |                0 |            0 | True               |               0 |        0.8547 |         0.8547 |
| current | mamba_global | O1       | s7_cov   |     42 |        7 |            1675 |                 2 |         1.0000 |               -2 |           -3 | False              |              -3 |       -0.2210 |         0.6725 |
| current | mamba_global | O1       | s7_nocov |     42 |        7 |            1675 |                 2 |         1.0000 |               -2 |           -2 | True               |              -2 |       -0.2233 |         0.9167 |
| current | mamba_global | O2       | s7_nocov |     42 |        7 |            1703 |                 2 |         1.0000 |               -2 |           -2 | True               |              -2 |       -0.2203 |         0.9340 |
