# Stride study: aggregated results

Source: `artifacts/stride` (22 completed runs; code SHA(s) `434cc1bedc48`, `e8d728e732dc`).
Regenerate: `python scripts/aggregate_stride_study.py --n-boot 2000`.

**Partial batch**: 16 of 24 default-grid Mamba runs not complete yet: O1/s7_nocov/seed_1, O1/s7_cov/seed_1, O1/s5_nocov/seed_1, O1/s5_cov/seed_1, O2/s7_nocov/seed_1, O2/s7_cov/seed_1, O2/s5_nocov/seed_1, O2/s5_cov/seed_1, O1/s7_nocov/seed_7, O1/s7_cov/seed_7, O1/s5_nocov/seed_7, O1/s5_cov/seed_7, O2/s7_nocov/seed_7, O2/s7_cov/seed_7, O2/s5_nocov/seed_7, O2/s5_cov/seed_7.

All WRMSSE values are recomputed from each run's forecast CSV on the full 3,049-series bottom level (12 levels, 9,180 series) with the train/test split of its origin, and match the run summaries to max |diff| = 5.0e-07 (tolerance 1e-6).

## (a) Runs

| batch   | model        | origin   | cell     | stride   | cov   |   seed |   wrmsse |     L1 |    L10 |   best_epoch |   best_shift |   corr_shift0 |   n_epochs | git_sha      |
|:--------|:-------------|:---------|:---------|:---------|:------|-------:|---------:|-------:|-------:|-------------:|-------------:|--------------:|-----------:|:-------------|
| current | mamba_global | O1       | s5_cov   | 5        | True  |     42 |   0.5699 | 0.3758 | 0.7827 |            6 |            0 |        0.9496 |         10 | 434cc1bedc48 |
| current | mamba_global | O1       | s5_nocov | 5        | False |     42 |   0.8279 | 0.8099 | 0.7883 |           10 |            0 |        0.8547 |         10 | 434cc1bedc48 |
| current | mamba_global | O1       | s7_cov   | 7        | True  |     42 |   1.6331 | 1.9875 | 0.8505 |            6 |           -3 |       -0.2210 |         10 | 434cc1bedc48 |
| current | mamba_global | O1       | s7_nocov | 7        | False |     42 |   1.3651 | 1.5972 | 0.8351 |            9 |           -2 |       -0.2233 |         10 | 434cc1bedc48 |
| current | mamba_global | O2       | s5_cov   | 5        | True  |     42 |   0.5851 | 0.4568 | 0.7839 |           10 |            0 |        0.9593 |         10 | 434cc1bedc48 |
| current | mamba_global | O2       | s5_nocov | 5        | False |     42 |   0.8175 | 0.8029 | 0.7899 |           10 |            0 |        0.8717 |         10 | 434cc1bedc48 |
| current | mamba_global | O2       | s7_cov   | 7        | True  |     42 |   1.5737 | 1.8993 | 0.8471 |           10 |           -3 |       -0.1681 |         10 | 434cc1bedc48 |
| current | mamba_global | O2       | s7_nocov | 7        | False |     42 |   1.3482 | 1.5812 | 0.8372 |           10 |           -2 |       -0.2203 |         10 | 434cc1bedc48 |
| current | ets_mint     | O1       | baseline | <NA>     |       |     42 |   0.6198 | 0.4804 | 0.7801 |              |              |               |            | e8d728e732dc |
| current | ets_mint     | O2       | baseline | <NA>     |       |     42 |   0.5557 | 0.3645 | 0.8058 |              |              |               |            | e8d728e732dc |
| current | lightgbm     | O1       | baseline | <NA>     |       |      1 |   0.6364 | 0.4972 | 0.8014 |              |              |               |            | e8d728e732dc |
| current | lightgbm     | O1       | baseline | <NA>     |       |      7 |   0.6564 | 0.5238 | 0.7951 |              |              |               |            | e8d728e732dc |
| current | lightgbm     | O1       | baseline | <NA>     |       |     42 |   0.6218 | 0.4743 | 0.7974 |              |              |               |            | e8d728e732dc |
| current | lightgbm     | O2       | baseline | <NA>     |       |      1 |   0.4767 | 0.2785 | 0.7959 |              |              |               |            | e8d728e732dc |
| current | lightgbm     | O2       | baseline | <NA>     |       |      7 |   0.4685 | 0.2613 | 0.7884 |              |              |               |            | e8d728e732dc |
| current | lightgbm     | O2       | baseline | <NA>     |       |     42 |   0.5111 | 0.3243 | 0.7862 |              |              |               |            | e8d728e732dc |
| current | nbeats       | O1       | baseline | <NA>     |       |      1 |   0.8972 | 0.8855 | 0.8105 |              |              |               |            | e8d728e732dc |
| current | nbeats       | O1       | baseline | <NA>     |       |      7 |   0.7979 | 0.7403 | 0.7883 |              |              |               |            | e8d728e732dc |
| current | nbeats       | O1       | baseline | <NA>     |       |     42 |   0.8073 | 0.7604 | 0.7898 |              |              |               |            | e8d728e732dc |
| current | nbeats       | O2       | baseline | <NA>     |       |      1 |   0.7840 | 0.7474 | 0.7931 |              |              |               |            | e8d728e732dc |
| current | nbeats       | O2       | baseline | <NA>     |       |      7 |   0.8603 | 0.8687 | 0.8009 |              |              |               |            | e8d728e732dc |
| current | nbeats       | O2       | baseline | <NA>     |       |     42 |   0.7422 | 0.6831 | 0.7906 |              |              |               |            | e8d728e732dc |

## (b) Mean ± std over seeds

std is the sample std (ddof 1); nan with one seed.

| batch   | model        | origin   | cell     | stride   | cov   |   n_seeds | seeds   |   wrmsse_mean |   wrmsse_std |   L1_mean |   L10_mean | best_shifts    |
|:--------|:-------------|:---------|:---------|:---------|:------|----------:|:--------|--------------:|-------------:|----------:|-----------:|:---------------|
| current | ets_mint     | O1       | baseline | <NA>     |       |         1 | 42      |        0.6198 |     nan      |    0.4804 |     0.7801 | None           |
| current | ets_mint     | O2       | baseline | <NA>     |       |         1 | 42      |        0.5557 |     nan      |    0.3645 |     0.8058 | None           |
| current | lightgbm     | O1       | baseline | <NA>     |       |         3 | 1,7,42  |        0.6382 |       0.0174 |    0.4984 |     0.7980 | None,None,None |
| current | lightgbm     | O2       | baseline | <NA>     |       |         3 | 1,7,42  |        0.4854 |       0.0226 |    0.2880 |     0.7902 | None,None,None |
| current | mamba_global | O1       | s5_cov   | 5        | True  |         1 | 42      |        0.5699 |     nan      |    0.3758 |     0.7827 | 0              |
| current | mamba_global | O1       | s5_nocov | 5        | False |         1 | 42      |        0.8279 |     nan      |    0.8099 |     0.7883 | 0              |
| current | mamba_global | O1       | s7_cov   | 7        | True  |         1 | 42      |        1.6331 |     nan      |    1.9875 |     0.8505 | -3             |
| current | mamba_global | O1       | s7_nocov | 7        | False |         1 | 42      |        1.3651 |     nan      |    1.5972 |     0.8351 | -2             |
| current | mamba_global | O2       | s5_cov   | 5        | True  |         1 | 42      |        0.5851 |     nan      |    0.4568 |     0.7839 | 0              |
| current | mamba_global | O2       | s5_nocov | 5        | False |         1 | 42      |        0.8175 |     nan      |    0.8029 |     0.7899 | 0              |
| current | mamba_global | O2       | s7_cov   | 7        | True  |         1 | 42      |        1.5737 |     nan      |    1.8993 |     0.8471 | -3             |
| current | mamba_global | O2       | s7_nocov | 7        | False |         1 | 42      |        1.3482 |     nan      |    1.5812 |     0.8372 | -2             |
| current | nbeats       | O1       | baseline | <NA>     |       |         3 | 1,7,42  |        0.8341 |       0.0548 |    0.7954 |     0.7962 | None,None,None |
| current | nbeats       | O2       | baseline | <NA>     |       |         3 | 1,7,42  |        0.7955 |       0.0599 |    0.7664 |     0.7948 | None,None,None |

## (c) Paired 2x2 effects

Within each (model, origin, seed). delta < 0: the first-named cell has the lower (better) WRMSSE. CI and p: circular 7-day block bootstrap of the exact WRMSSE contrast over test days (2000 resamples; all terms resampled on the same days). This captures test-day sampling noise for a fixed trained model; training-seed variance enters only through the pooled table below.

| batch   | model        | origin   |   seed | effect       |   delta |   ci_low |   ci_high |   p_value |
|:--------|:-------------|:---------|-------:|:-------------|--------:|---------:|----------:|----------:|
| current | mamba_global | O1       |     42 | stride_nocov |  0.5372 |   0.4732 |    0.6087 |    0.0010 |
| current | mamba_global | O1       |     42 | stride_cov   |  1.0632 |   0.9502 |    1.1429 |    0.0010 |
| current | mamba_global | O1       |     42 | cov_at_s7    |  0.2680 |   0.1945 |    0.3454 |    0.0010 |
| current | mamba_global | O1       |     42 | cov_at_s5    | -0.2580 |  -0.3311 |   -0.1698 |    0.0010 |
| current | mamba_global | O1       |     42 | interaction  |  0.5260 |   0.4498 |    0.5827 |    0.0010 |
| current | mamba_global | O2       |     42 | stride_nocov |  0.5308 |   0.4756 |    0.5937 |    0.0010 |
| current | mamba_global | O2       |     42 | stride_cov   |  0.9886 |   0.9347 |    1.0401 |    0.0010 |
| current | mamba_global | O2       |     42 | cov_at_s7    |  0.2254 |   0.1771 |    0.2668 |    0.0010 |
| current | mamba_global | O2       |     42 | cov_at_s5    | -0.2324 |  -0.2762 |   -0.1880 |    0.0010 |
| current | mamba_global | O2       |     42 | interaction  |  0.4578 |   0.4160 |    0.5065 |    0.0010 |

### Pooled across (origin, seed)

paired_delta_summary: n_negative = pairs with delta < 0; exact two-sided sign test; Wilcoxon only for n >= 6. n_sig_pos / n_sig_neg = pairs whose bootstrap p < 0.05 in each direction. With n pairs the smallest attainable sign-test p is 2^(1-n).

| batch   | model        | effect       |   n_pairs | pairs       |   mean_delta |   min_delta |   max_delta |   n_negative |   n_sig_pos |   n_sig_neg |   sign_p | wilcoxon_p   |
|:--------|:-------------|:-------------|----------:|:------------|-------------:|------------:|------------:|-------------:|------------:|------------:|---------:|:-------------|
| current | mamba_global | stride_nocov |         2 | O1/42 O2/42 |       0.5340 |      0.5308 |      0.5372 |            0 |           2 |           0 |   0.5000 |              |
| current | mamba_global | stride_cov   |         2 | O1/42 O2/42 |       1.0259 |      0.9886 |      1.0632 |            0 |           2 |           0 |   0.5000 |              |
| current | mamba_global | cov_at_s7    |         2 | O1/42 O2/42 |       0.2467 |      0.2254 |      0.2680 |            0 |           2 |           0 |   0.5000 |              |
| current | mamba_global | cov_at_s5    |         2 | O1/42 O2/42 |      -0.2452 |     -0.2580 |     -0.2324 |            2 |           0 |           2 |   0.5000 |              |
| current | mamba_global | interaction  |         2 | O1/42 O2/42 |       0.4919 |      0.4578 |      0.5260 |            0 |           2 |           0 |   0.5000 |              |

Contrasts: `stride_nocov` = stride effect, no cov: s7_nocov - s5_nocov; `stride_cov` = stride effect, with cov: s7_cov - s5_cov; `cov_at_s7` = covariate effect at stride 7: s7_cov - s7_nocov; `cov_at_s5` = covariate effect at stride 5: s5_cov - s5_nocov; `interaction` = interaction: (s7_cov - s5_cov) - (s7_nocov - s5_nocov).

## (d) Phase shift vs stride-aliasing prediction

expected_offset = (inference_end - 56) mod gcd(stride, 7) with start-anchored windows (m5_baselines/phase_lock.py); inference_end = train+val rows per series (shown for the longest series; offset_share = fraction of series with the modal offset). A positional model is predicted to show best_shift ≡ -offset (mod 7). best_shift is from the run summary (train_stage1.py scans -6..6); fp_best_shift is recomputed from the forecast CSV with phase_fingerprint (scans -3..3).

| batch   | model        | origin   | cell     |   seed |   stride |   inference_end |   expected_offset |   offset_share |   expected_shift |   best_shift | matches_expected   |   fp_best_shift |   corr_shift0 |   fp_corr_best |
|:--------|:-------------|:---------|:---------|-------:|---------:|----------------:|------------------:|---------------:|-----------------:|-------------:|:-------------------|----------------:|--------------:|---------------:|
| current | mamba_global | O1       | s5_cov   |     42 |        5 |            1675 |                 0 |         1.0000 |                0 |            0 | True               |               0 |        0.9496 |         0.9496 |
| current | mamba_global | O1       | s5_nocov |     42 |        5 |            1675 |                 0 |         1.0000 |                0 |            0 | True               |               0 |        0.8547 |         0.8547 |
| current | mamba_global | O1       | s7_cov   |     42 |        7 |            1675 |                 2 |         1.0000 |               -2 |           -3 | False              |              -3 |       -0.2210 |         0.6725 |
| current | mamba_global | O1       | s7_nocov |     42 |        7 |            1675 |                 2 |         1.0000 |               -2 |           -2 | True               |              -2 |       -0.2233 |         0.9167 |
| current | mamba_global | O2       | s5_cov   |     42 |        5 |            1703 |                 0 |         1.0000 |                0 |            0 | True               |               0 |        0.9593 |         0.9593 |
| current | mamba_global | O2       | s5_nocov |     42 |        5 |            1703 |                 0 |         1.0000 |                0 |            0 | True               |               0 |        0.8717 |         0.8717 |
| current | mamba_global | O2       | s7_cov   |     42 |        7 |            1703 |                 2 |         1.0000 |               -2 |           -3 | False              |              -3 |       -0.1681 |         0.6941 |
| current | mamba_global | O2       | s7_nocov |     42 |        7 |            1703 |                 2 |         1.0000 |               -2 |           -2 | True               |              -2 |       -0.2203 |         0.9340 |

## (e) Mamba (s5_cov) vs each baseline

Baselines: batch C (`artifacts/baselines`, scripts/run_baselines_batch.sh), cell `baseline` in (a)/(b). delta = WRMSSE(Mamba s5_cov) - WRMSSE(baseline), paired within (origin, seed): negative = Mamba better. CI and p: wrmsse_delta_test, the same circular 7-day block bootstrap over test days (2000 resamples). ETS+MinT is deterministic (one run per origin), so it pairs with every Mamba seed at its origin; seeded baselines pair seed by seed.

| origin   |   seed | baseline   |   baseline_seed |   mamba_wrmsse |   baseline_wrmsse |   delta |   ci_low |   ci_high |   p_value |
|:---------|-------:|:-----------|----------------:|---------------:|------------------:|--------:|---------:|----------:|----------:|
| O1       |     42 | ets_mint   |              42 |         0.5699 |            0.6198 | -0.0499 |  -0.1263 |    0.0218 |    0.2969 |
| O2       |     42 | ets_mint   |              42 |         0.5851 |            0.5557 |  0.0294 |  -0.0509 |    0.1046 |    0.4758 |
| O1       |     42 | lightgbm   |              42 |         0.5699 |            0.6218 | -0.0519 |  -0.1408 |    0.0511 |    0.4228 |
| O2       |     42 | lightgbm   |              42 |         0.5851 |            0.5111 |  0.0740 |   0.0151 |    0.1342 |    0.0130 |
| O1       |     42 | nbeats     |              42 |         0.5699 |            0.8073 | -0.2374 |  -0.2852 |   -0.1860 |    0.0010 |
| O2       |     42 | nbeats     |              42 |         0.5851 |            0.7422 | -0.1571 |  -0.2408 |   -0.0787 |    0.0010 |

### Pooled across (origin, seed)

paired_delta_summary over the pairs above (n_mamba_better = pairs with delta < 0). For a deterministic baseline the pairs share one baseline run, so their spread is Mamba seed variance only.

| baseline   | mamba_cell   |   n_pairs | pairs       |   mean_mamba |   mean_baseline |   mean_delta |   min_delta |   max_delta |   n_mamba_better |   n_sig_mamba_better |   n_sig_baseline_better |   sign_p | wilcoxon_p   |
|:-----------|:-------------|----------:|:------------|-------------:|----------------:|-------------:|------------:|------------:|-----------------:|---------------------:|------------------------:|---------:|:-------------|
| ets_mint   | s5_cov       |         2 | O1/42 O2/42 |       0.5775 |          0.5878 |      -0.0103 |     -0.0499 |      0.0294 |                1 |                    0 |                       0 |   1.0000 |              |
| lightgbm   | s5_cov       |         2 | O1/42 O2/42 |       0.5775 |          0.5665 |       0.0111 |     -0.0519 |      0.0740 |                1 |                    0 |                       1 |   1.0000 |              |
| nbeats     | s5_cov       |         2 | O1/42 O2/42 |       0.5775 |          0.7748 |      -0.1972 |     -0.2374 |     -0.1571 |                2 |                    2 |                       0 |   0.5000 |              |
