# Stride study: aggregated results

Source: `artifacts/stride` (44 completed runs; code SHA(s) `434cc1bedc48`, `479a2e68023b`, `e8d728e732dc`).
Regenerate: `python scripts/aggregate_stride_study.py --n-boot 2000`.

All WRMSSE values are recomputed from each run's forecast CSV on the full 3,049-series bottom level (12 levels, 9,180 series) with the train/test split of its origin, and match the run summaries to max |diff| = 5.0e-07 (tolerance 1e-6).

## (a) Runs

| batch   | model          | origin   | cell     | stride   | cov   |   seed |   wrmsse |     L1 |    L10 |   best_epoch |   best_shift |   corr_shift0 |   n_epochs | git_sha      |
|:--------|:---------------|:---------|:---------|:---------|:------|-------:|---------:|-------:|-------:|-------------:|-------------:|--------------:|-----------:|:-------------|
| current | mamba_global   | O1       | s5_cov   | 5        | True  |      1 |   0.5877 | 0.4104 | 0.7803 |            8 |            0 |        0.9452 |         10 | 434cc1bedc48 |
| current | mamba_global   | O1       | s5_cov   | 5        | True  |      7 |   0.5892 | 0.4150 | 0.7841 |           10 |            0 |        0.9383 |         10 | 434cc1bedc48 |
| current | mamba_global   | O1       | s5_cov   | 5        | True  |     42 |   0.5699 | 0.3758 | 0.7827 |            6 |            0 |        0.9496 |         10 | 434cc1bedc48 |
| current | mamba_global   | O1       | s5_nocov | 5        | False |      1 |   0.8521 | 0.8449 | 0.7915 |            8 |            0 |        0.8380 |         10 | 434cc1bedc48 |
| current | mamba_global   | O1       | s5_nocov | 5        | False |      7 |   0.8435 | 0.8363 | 0.7882 |           10 |            0 |        0.8399 |         10 | 434cc1bedc48 |
| current | mamba_global   | O1       | s5_nocov | 5        | False |     42 |   0.8279 | 0.8099 | 0.7883 |           10 |            0 |        0.8547 |         10 | 434cc1bedc48 |
| current | mamba_global   | O1       | s7_cov   | 7        | True  |      1 |   1.6144 | 1.9592 | 0.8511 |            7 |           -2 |       -0.3778 |         10 | 434cc1bedc48 |
| current | mamba_global   | O1       | s7_cov   | 7        | True  |      7 |   1.2909 | 1.4946 | 0.8300 |           10 |            4 |        0.1638 |         10 | 434cc1bedc48 |
| current | mamba_global   | O1       | s7_cov   | 7        | True  |     42 |   1.6331 | 1.9875 | 0.8505 |            6 |           -3 |       -0.2210 |         10 | 434cc1bedc48 |
| current | mamba_global   | O1       | s7_nocov | 7        | False |      1 |   1.3810 | 1.6202 | 0.8377 |            7 |           -2 |       -0.2052 |         10 | 434cc1bedc48 |
| current | mamba_global   | O1       | s7_nocov | 7        | False |      7 |   1.3546 | 1.5801 | 0.8354 |            7 |           -2 |       -0.2467 |         10 | 434cc1bedc48 |
| current | mamba_global   | O1       | s7_nocov | 7        | False |     42 |   1.3651 | 1.5972 | 0.8351 |            9 |           -2 |       -0.2233 |         10 | 434cc1bedc48 |
| current | mamba_global   | O2       | s5_cov   | 5        | True  |      1 |   0.5430 | 0.3768 | 0.7849 |           10 |            0 |        0.9716 |         10 | 434cc1bedc48 |
| current | mamba_global   | O2       | s5_cov   | 5        | True  |      7 |   0.5510 | 0.3915 | 0.7861 |           10 |            0 |        0.9671 |         10 | 434cc1bedc48 |
| current | mamba_global   | O2       | s5_cov   | 5        | True  |     42 |   0.5851 | 0.4568 | 0.7839 |           10 |            0 |        0.9593 |         10 | 434cc1bedc48 |
| current | mamba_global   | O2       | s5_nocov | 5        | False |      1 |   0.8263 | 0.8121 | 0.7905 |           10 |            0 |        0.8772 |         10 | 434cc1bedc48 |
| current | mamba_global   | O2       | s5_nocov | 5        | False |      7 |   0.8102 | 0.7864 | 0.7917 |            8 |            0 |        0.8551 |         10 | 434cc1bedc48 |
| current | mamba_global   | O2       | s5_nocov | 5        | False |     42 |   0.8175 | 0.8029 | 0.7899 |           10 |            0 |        0.8717 |         10 | 434cc1bedc48 |
| current | mamba_global   | O2       | s7_cov   | 7        | True  |      1 |   1.5521 | 1.8745 | 0.8495 |           10 |           -2 |       -0.3356 |         10 | 434cc1bedc48 |
| current | mamba_global   | O2       | s7_cov   | 7        | True  |      7 |   1.2891 | 1.4869 | 0.8312 |            5 |           -2 |        0.2013 |         10 | 434cc1bedc48 |
| current | mamba_global   | O2       | s7_cov   | 7        | True  |     42 |   1.5737 | 1.8993 | 0.8471 |           10 |           -3 |       -0.1681 |         10 | 434cc1bedc48 |
| current | mamba_global   | O2       | s7_nocov | 7        | False |      1 |   1.3533 | 1.5876 | 0.8381 |           10 |           -2 |       -0.1821 |         10 | 434cc1bedc48 |
| current | mamba_global   | O2       | s7_nocov | 7        | False |      7 |   1.3514 | 1.5843 | 0.8388 |            8 |           -2 |       -0.1564 |         10 | 434cc1bedc48 |
| current | mamba_global   | O2       | s7_nocov | 7        | False |     42 |   1.3482 | 1.5812 | 0.8372 |           10 |           -2 |       -0.2203 |         10 | 434cc1bedc48 |
| current | clustered_lstm | O1       | baseline | <NA>     |       |      1 |   0.8193 | 0.8048 | 0.7791 |              |              |               |            | 479a2e68023b |
| current | clustered_lstm | O1       | baseline | <NA>     |       |      7 |   0.8237 | 0.8109 | 0.7767 |              |              |               |            | 479a2e68023b |
| current | clustered_lstm | O1       | baseline | <NA>     |       |     42 |   0.8285 | 0.8085 | 0.7841 |              |              |               |            | 479a2e68023b |
| current | clustered_lstm | O2       | baseline | <NA>     |       |      1 |   0.7539 | 0.6943 | 0.7846 |              |              |               |            | 479a2e68023b |
| current | clustered_lstm | O2       | baseline | <NA>     |       |      7 |   0.7422 | 0.6903 | 0.7848 |              |              |               |            | 479a2e68023b |
| current | clustered_lstm | O2       | baseline | <NA>     |       |     42 |   0.7747 | 0.7292 | 0.7845 |              |              |               |            | 479a2e68023b |
| current | ets_mint       | O1       | baseline | <NA>     |       |     42 |   0.6198 | 0.4804 | 0.7801 |              |              |               |            | e8d728e732dc |
| current | ets_mint       | O2       | baseline | <NA>     |       |     42 |   0.5557 | 0.3645 | 0.8058 |              |              |               |            | e8d728e732dc |
| current | lightgbm       | O1       | baseline | <NA>     |       |      1 |   0.6364 | 0.4972 | 0.8014 |              |              |               |            | e8d728e732dc |
| current | lightgbm       | O1       | baseline | <NA>     |       |      7 |   0.6564 | 0.5238 | 0.7951 |              |              |               |            | e8d728e732dc |
| current | lightgbm       | O1       | baseline | <NA>     |       |     42 |   0.6218 | 0.4743 | 0.7974 |              |              |               |            | e8d728e732dc |
| current | lightgbm       | O2       | baseline | <NA>     |       |      1 |   0.4767 | 0.2785 | 0.7959 |              |              |               |            | e8d728e732dc |
| current | lightgbm       | O2       | baseline | <NA>     |       |      7 |   0.4685 | 0.2613 | 0.7884 |              |              |               |            | e8d728e732dc |
| current | lightgbm       | O2       | baseline | <NA>     |       |     42 |   0.5111 | 0.3243 | 0.7862 |              |              |               |            | e8d728e732dc |
| current | nbeats         | O1       | baseline | <NA>     |       |      1 |   0.8972 | 0.8855 | 0.8105 |              |              |               |            | e8d728e732dc |
| current | nbeats         | O1       | baseline | <NA>     |       |      7 |   0.7979 | 0.7403 | 0.7883 |              |              |               |            | e8d728e732dc |
| current | nbeats         | O1       | baseline | <NA>     |       |     42 |   0.8073 | 0.7604 | 0.7898 |              |              |               |            | e8d728e732dc |
| current | nbeats         | O2       | baseline | <NA>     |       |      1 |   0.7840 | 0.7474 | 0.7931 |              |              |               |            | e8d728e732dc |
| current | nbeats         | O2       | baseline | <NA>     |       |      7 |   0.8603 | 0.8687 | 0.8009 |              |              |               |            | e8d728e732dc |
| current | nbeats         | O2       | baseline | <NA>     |       |     42 |   0.7422 | 0.6831 | 0.7906 |              |              |               |            | e8d728e732dc |

## (b) Mean ± std over seeds

std is the sample std (ddof 1); nan with one seed.

| batch   | model          | origin   | cell     | stride   | cov   |   n_seeds | seeds   |   wrmsse_mean |   wrmsse_std |   L1_mean |   L10_mean | best_shifts    |
|:--------|:---------------|:---------|:---------|:---------|:------|----------:|:--------|--------------:|-------------:|----------:|-----------:|:---------------|
| current | clustered_lstm | O1       | baseline | <NA>     |       |         3 | 1,7,42  |        0.8238 |       0.0046 |    0.8081 |     0.7800 | None,None,None |
| current | clustered_lstm | O2       | baseline | <NA>     |       |         3 | 1,7,42  |        0.7570 |       0.0165 |    0.7046 |     0.7846 | None,None,None |
| current | ets_mint       | O1       | baseline | <NA>     |       |         1 | 42      |        0.6198 |     nan      |    0.4804 |     0.7801 | None           |
| current | ets_mint       | O2       | baseline | <NA>     |       |         1 | 42      |        0.5557 |     nan      |    0.3645 |     0.8058 | None           |
| current | lightgbm       | O1       | baseline | <NA>     |       |         3 | 1,7,42  |        0.6382 |       0.0174 |    0.4984 |     0.7980 | None,None,None |
| current | lightgbm       | O2       | baseline | <NA>     |       |         3 | 1,7,42  |        0.4854 |       0.0226 |    0.2880 |     0.7902 | None,None,None |
| current | mamba_global   | O1       | s5_cov   | 5        | True  |         3 | 1,7,42  |        0.5823 |       0.0107 |    0.4004 |     0.7824 | 0,0,0          |
| current | mamba_global   | O1       | s5_nocov | 5        | False |         3 | 1,7,42  |        0.8412 |       0.0123 |    0.8303 |     0.7893 | 0,0,0          |
| current | mamba_global   | O1       | s7_cov   | 7        | True  |         3 | 1,7,42  |        1.5128 |       0.1924 |    1.8137 |     0.8438 | -2,4,-3        |
| current | mamba_global   | O1       | s7_nocov | 7        | False |         3 | 1,7,42  |        1.3669 |       0.0133 |    1.5992 |     0.8361 | -2,-2,-2       |
| current | mamba_global   | O2       | s5_cov   | 5        | True  |         3 | 1,7,42  |        0.5597 |       0.0224 |    0.4084 |     0.7849 | 0,0,0          |
| current | mamba_global   | O2       | s5_nocov | 5        | False |         3 | 1,7,42  |        0.8180 |       0.0081 |    0.8005 |     0.7907 | 0,0,0          |
| current | mamba_global   | O2       | s7_cov   | 7        | True  |         3 | 1,7,42  |        1.4716 |       0.1584 |    1.7536 |     0.8426 | -2,-2,-3       |
| current | mamba_global   | O2       | s7_nocov | 7        | False |         3 | 1,7,42  |        1.3510 |       0.0026 |    1.5844 |     0.8380 | -2,-2,-2       |
| current | nbeats         | O1       | baseline | <NA>     |       |         3 | 1,7,42  |        0.8341 |       0.0548 |    0.7954 |     0.7962 | None,None,None |
| current | nbeats         | O2       | baseline | <NA>     |       |         3 | 1,7,42  |        0.7955 |       0.0599 |    0.7664 |     0.7948 | None,None,None |

## (c) Paired 2x2 effects

Within each (model, origin, seed). delta < 0: the first-named cell has the lower (better) WRMSSE. CI and p: circular 7-day block bootstrap of the exact WRMSSE contrast over test days (2000 resamples; all terms resampled on the same days). This captures test-day sampling noise for a fixed trained model; training-seed variance enters only through the pooled table below.

| batch   | model        | origin   |   seed | effect       |   delta |   ci_low |   ci_high |   p_value |
|:--------|:-------------|:---------|-------:|:-------------|--------:|---------:|----------:|----------:|
| current | mamba_global | O1       |      1 | stride_nocov |  0.5289 |   0.4677 |    0.5873 |    0.0010 |
| current | mamba_global | O1       |      1 | stride_cov   |  1.0268 |   0.9216 |    1.1104 |    0.0010 |
| current | mamba_global | O1       |      1 | cov_at_s7    |  0.2334 |   0.1928 |    0.2892 |    0.0010 |
| current | mamba_global | O1       |      1 | cov_at_s5    | -0.2644 |  -0.3349 |   -0.1844 |    0.0010 |
| current | mamba_global | O1       |      1 | interaction  |  0.4978 |   0.4138 |    0.5679 |    0.0010 |
| current | mamba_global | O1       |      7 | stride_nocov |  0.5111 |   0.4723 |    0.5606 |    0.0010 |
| current | mamba_global | O1       |      7 | stride_cov   |  0.7018 |   0.6274 |    0.7565 |    0.0010 |
| current | mamba_global | O1       |      7 | cov_at_s7    | -0.0637 |  -0.1165 |   -0.0118 |    0.0210 |
| current | mamba_global | O1       |      7 | cov_at_s5    | -0.2543 |  -0.3158 |   -0.1747 |    0.0010 |
| current | mamba_global | O1       |      7 | interaction  |  0.1907 |   0.1262 |    0.2518 |    0.0010 |
| current | mamba_global | O1       |     42 | stride_nocov |  0.5372 |   0.4732 |    0.6087 |    0.0010 |
| current | mamba_global | O1       |     42 | stride_cov   |  1.0632 |   0.9502 |    1.1429 |    0.0010 |
| current | mamba_global | O1       |     42 | cov_at_s7    |  0.2680 |   0.1945 |    0.3454 |    0.0010 |
| current | mamba_global | O1       |     42 | cov_at_s5    | -0.2580 |  -0.3311 |   -0.1698 |    0.0010 |
| current | mamba_global | O1       |     42 | interaction  |  0.5260 |   0.4498 |    0.5827 |    0.0010 |
| current | mamba_global | O2       |      1 | stride_nocov |  0.5271 |   0.4892 |    0.5733 |    0.0010 |
| current | mamba_global | O2       |      1 | stride_cov   |  1.0091 |   0.9741 |    1.0470 |    0.0010 |
| current | mamba_global | O2       |      1 | cov_at_s7    |  0.1987 |   0.1405 |    0.2401 |    0.0010 |
| current | mamba_global | O2       |      1 | cov_at_s5    | -0.2833 |  -0.3460 |   -0.2283 |    0.0010 |
| current | mamba_global | O2       |      1 | interaction  |  0.4820 |   0.4379 |    0.5316 |    0.0010 |
| current | mamba_global | O2       |      7 | stride_nocov |  0.5413 |   0.4842 |    0.6031 |    0.0010 |
| current | mamba_global | O2       |      7 | stride_cov   |  0.7381 |   0.6490 |    0.8067 |    0.0010 |
| current | mamba_global | O2       |      7 | cov_at_s7    | -0.0623 |  -0.1081 |   -0.0087 |    0.0250 |
| current | mamba_global | O2       |      7 | cov_at_s5    | -0.2591 |  -0.3113 |   -0.2122 |    0.0010 |
| current | mamba_global | O2       |      7 | interaction  |  0.1968 |   0.1361 |    0.2726 |    0.0010 |
| current | mamba_global | O2       |     42 | stride_nocov |  0.5308 |   0.4756 |    0.5937 |    0.0010 |
| current | mamba_global | O2       |     42 | stride_cov   |  0.9886 |   0.9347 |    1.0401 |    0.0010 |
| current | mamba_global | O2       |     42 | cov_at_s7    |  0.2254 |   0.1771 |    0.2668 |    0.0010 |
| current | mamba_global | O2       |     42 | cov_at_s5    | -0.2324 |  -0.2762 |   -0.1880 |    0.0010 |
| current | mamba_global | O2       |     42 | interaction  |  0.4578 |   0.4160 |    0.5065 |    0.0010 |

### Pooled across (origin, seed)

paired_delta_summary: n_negative = pairs with delta < 0; exact two-sided sign test; Wilcoxon only for n >= 6. n_sig_pos / n_sig_neg = pairs whose bootstrap p < 0.05 in each direction. With n pairs the smallest attainable sign-test p is 2^(1-n).

| batch   | model        | effect       |   n_pairs | pairs                           |   mean_delta |   min_delta |   max_delta |   n_negative |   n_sig_pos |   n_sig_neg |   sign_p |   wilcoxon_p |
|:--------|:-------------|:-------------|----------:|:--------------------------------|-------------:|------------:|------------:|-------------:|------------:|------------:|---------:|-------------:|
| current | mamba_global | stride_nocov |         6 | O1/1 O1/7 O1/42 O2/1 O2/7 O2/42 |       0.5294 |      0.5111 |      0.5413 |            0 |           6 |           0 |   0.0312 |       0.0312 |
| current | mamba_global | stride_cov   |         6 | O1/1 O1/7 O1/42 O2/1 O2/7 O2/42 |       0.9212 |      0.7018 |      1.0632 |            0 |           6 |           0 |   0.0312 |       0.0312 |
| current | mamba_global | cov_at_s7    |         6 | O1/1 O1/7 O1/42 O2/1 O2/7 O2/42 |       0.1333 |     -0.0637 |      0.2680 |            2 |           4 |           2 |   0.6875 |       0.1562 |
| current | mamba_global | cov_at_s5    |         6 | O1/1 O1/7 O1/42 O2/1 O2/7 O2/42 |      -0.2586 |     -0.2833 |     -0.2324 |            6 |           0 |           6 |   0.0312 |       0.0312 |
| current | mamba_global | interaction  |         6 | O1/1 O1/7 O1/42 O2/1 O2/7 O2/42 |       0.3918 |      0.1907 |      0.5260 |            0 |           6 |           0 |   0.0312 |       0.0312 |

Contrasts: `stride_nocov` = stride effect, no cov: s7_nocov - s5_nocov; `stride_cov` = stride effect, with cov: s7_cov - s5_cov; `cov_at_s7` = covariate effect at stride 7: s7_cov - s7_nocov; `cov_at_s5` = covariate effect at stride 5: s5_cov - s5_nocov; `interaction` = interaction: (s7_cov - s5_cov) - (s7_nocov - s5_nocov).

## (d) Phase shift vs stride-aliasing prediction

expected_offset = (inference_end - 56) mod gcd(stride, 7) with start-anchored windows (m5_baselines/phase_lock.py); inference_end = train+val rows per series (shown for the longest series; offset_share = fraction of series with the modal offset). A positional model is predicted to show best_shift ≡ -offset (mod 7). best_shift is from the run summary (train_stage1.py scans -6..6); fp_best_shift is recomputed from the forecast CSV with phase_fingerprint (scans -3..3).

| batch   | model        | origin   | cell     |   seed |   stride |   inference_end |   expected_offset |   offset_share |   expected_shift |   best_shift | matches_expected   |   fp_best_shift |   corr_shift0 |   fp_corr_best |
|:--------|:-------------|:---------|:---------|-------:|---------:|----------------:|------------------:|---------------:|-----------------:|-------------:|:-------------------|----------------:|--------------:|---------------:|
| current | mamba_global | O1       | s5_cov   |      1 |        5 |            1675 |                 0 |         1.0000 |                0 |            0 | True               |               0 |        0.9452 |         0.9452 |
| current | mamba_global | O1       | s5_cov   |      7 |        5 |            1675 |                 0 |         1.0000 |                0 |            0 | True               |               0 |        0.9383 |         0.9383 |
| current | mamba_global | O1       | s5_cov   |     42 |        5 |            1675 |                 0 |         1.0000 |                0 |            0 | True               |               0 |        0.9496 |         0.9496 |
| current | mamba_global | O1       | s5_nocov |      1 |        5 |            1675 |                 0 |         1.0000 |                0 |            0 | True               |               0 |        0.8380 |         0.8380 |
| current | mamba_global | O1       | s5_nocov |      7 |        5 |            1675 |                 0 |         1.0000 |                0 |            0 | True               |               0 |        0.8399 |         0.8399 |
| current | mamba_global | O1       | s5_nocov |     42 |        5 |            1675 |                 0 |         1.0000 |                0 |            0 | True               |               0 |        0.8547 |         0.8547 |
| current | mamba_global | O1       | s7_cov   |      1 |        7 |            1675 |                 2 |         1.0000 |               -2 |           -2 | True               |              -2 |       -0.3778 |         0.7857 |
| current | mamba_global | O1       | s7_cov   |      7 |        7 |            1675 |                 2 |         1.0000 |               -2 |            4 | False              |              -3 |        0.1638 |         0.4419 |
| current | mamba_global | O1       | s7_cov   |     42 |        7 |            1675 |                 2 |         1.0000 |               -2 |           -3 | False              |              -3 |       -0.2210 |         0.6725 |
| current | mamba_global | O1       | s7_nocov |      1 |        7 |            1675 |                 2 |         1.0000 |               -2 |           -2 | True               |              -2 |       -0.2052 |         0.9158 |
| current | mamba_global | O1       | s7_nocov |      7 |        7 |            1675 |                 2 |         1.0000 |               -2 |           -2 | True               |              -2 |       -0.2467 |         0.9092 |
| current | mamba_global | O1       | s7_nocov |     42 |        7 |            1675 |                 2 |         1.0000 |               -2 |           -2 | True               |              -2 |       -0.2233 |         0.9167 |
| current | mamba_global | O2       | s5_cov   |      1 |        5 |            1703 |                 0 |         1.0000 |                0 |            0 | True               |               0 |        0.9716 |         0.9716 |
| current | mamba_global | O2       | s5_cov   |      7 |        5 |            1703 |                 0 |         1.0000 |                0 |            0 | True               |               0 |        0.9671 |         0.9671 |
| current | mamba_global | O2       | s5_cov   |     42 |        5 |            1703 |                 0 |         1.0000 |                0 |            0 | True               |               0 |        0.9593 |         0.9593 |
| current | mamba_global | O2       | s5_nocov |      1 |        5 |            1703 |                 0 |         1.0000 |                0 |            0 | True               |               0 |        0.8772 |         0.8772 |
| current | mamba_global | O2       | s5_nocov |      7 |        5 |            1703 |                 0 |         1.0000 |                0 |            0 | True               |               0 |        0.8551 |         0.8551 |
| current | mamba_global | O2       | s5_nocov |     42 |        5 |            1703 |                 0 |         1.0000 |                0 |            0 | True               |               0 |        0.8717 |         0.8717 |
| current | mamba_global | O2       | s7_cov   |      1 |        7 |            1703 |                 2 |         1.0000 |               -2 |           -2 | True               |              -2 |       -0.3356 |         0.8680 |
| current | mamba_global | O2       | s7_cov   |      7 |        7 |            1703 |                 2 |         1.0000 |               -2 |           -2 | True               |              -2 |        0.2013 |         0.4345 |
| current | mamba_global | O2       | s7_cov   |     42 |        7 |            1703 |                 2 |         1.0000 |               -2 |           -3 | False              |              -3 |       -0.1681 |         0.6941 |
| current | mamba_global | O2       | s7_nocov |      1 |        7 |            1703 |                 2 |         1.0000 |               -2 |           -2 | True               |              -2 |       -0.1821 |         0.9436 |
| current | mamba_global | O2       | s7_nocov |      7 |        7 |            1703 |                 2 |         1.0000 |               -2 |           -2 | True               |              -2 |       -0.1564 |         0.9383 |
| current | mamba_global | O2       | s7_nocov |     42 |        7 |            1703 |                 2 |         1.0000 |               -2 |           -2 | True               |              -2 |       -0.2203 |         0.9340 |

## (e) Mamba (s5_cov) vs each baseline

Baselines: batch C (`artifacts/baselines`, scripts/run_baselines_batch.sh), cell `baseline` in (a)/(b). delta = WRMSSE(Mamba s5_cov) - WRMSSE(baseline), paired within (origin, seed): negative = Mamba better. CI and p: wrmsse_delta_test, the same circular 7-day block bootstrap over test days (2000 resamples). ETS+MinT is deterministic (one run per origin), so it pairs with every Mamba seed at its origin; seeded baselines pair seed by seed.

| origin   |   seed | baseline       |   baseline_seed |   mamba_wrmsse |   baseline_wrmsse |   delta |   ci_low |   ci_high |   p_value |
|:---------|-------:|:---------------|----------------:|---------------:|------------------:|--------:|---------:|----------:|----------:|
| O1       |      1 | clustered_lstm |               1 |         0.5877 |            0.8193 | -0.2317 |  -0.3106 |   -0.1234 |    0.0010 |
| O1       |      7 | clustered_lstm |               7 |         0.5892 |            0.8237 | -0.2345 |  -0.2960 |   -0.1590 |    0.0010 |
| O1       |     42 | clustered_lstm |              42 |         0.5699 |            0.8285 | -0.2585 |  -0.3184 |   -0.1797 |    0.0010 |
| O2       |      1 | clustered_lstm |               1 |         0.5430 |            0.7539 | -0.2109 |  -0.2750 |   -0.1404 |    0.0010 |
| O2       |      7 | clustered_lstm |               7 |         0.5510 |            0.7422 | -0.1912 |  -0.2620 |   -0.1081 |    0.0010 |
| O2       |     42 | clustered_lstm |              42 |         0.5851 |            0.7747 | -0.1896 |  -0.2637 |   -0.1146 |    0.0010 |
| O1       |      1 | ets_mint       |              42 |         0.5877 |            0.6198 | -0.0321 |  -0.1070 |    0.0432 |    0.5297 |
| O1       |      7 | ets_mint       |              42 |         0.5892 |            0.6198 | -0.0307 |  -0.1064 |    0.0526 |    0.5607 |
| O1       |     42 | ets_mint       |              42 |         0.5699 |            0.6198 | -0.0499 |  -0.1263 |    0.0218 |    0.2969 |
| O2       |      1 | ets_mint       |              42 |         0.5430 |            0.5557 | -0.0127 |  -0.0790 |    0.0541 |    0.7386 |
| O2       |      7 | ets_mint       |              42 |         0.5510 |            0.5557 | -0.0047 |  -0.0859 |    0.0872 |    0.9035 |
| O2       |     42 | ets_mint       |              42 |         0.5851 |            0.5557 |  0.0294 |  -0.0509 |    0.1046 |    0.4758 |
| O1       |      1 | lightgbm       |               1 |         0.5877 |            0.6364 | -0.0487 |  -0.1349 |    0.0600 |    0.3988 |
| O1       |      7 | lightgbm       |               7 |         0.5892 |            0.6564 | -0.0672 |  -0.1422 |    0.0357 |    0.1889 |
| O1       |     42 | lightgbm       |              42 |         0.5699 |            0.6218 | -0.0519 |  -0.1408 |    0.0511 |    0.4228 |
| O2       |      1 | lightgbm       |               1 |         0.5430 |            0.4767 |  0.0663 |   0.0443 |    0.0901 |    0.0010 |
| O2       |      7 | lightgbm       |               7 |         0.5510 |            0.4685 |  0.0825 |   0.0425 |    0.1229 |    0.0010 |
| O2       |     42 | lightgbm       |              42 |         0.5851 |            0.5111 |  0.0740 |   0.0151 |    0.1342 |    0.0130 |
| O1       |      1 | nbeats         |               1 |         0.5877 |            0.8972 | -0.3095 |  -0.3996 |   -0.2106 |    0.0010 |
| O1       |      7 | nbeats         |               7 |         0.5892 |            0.7979 | -0.2087 |  -0.2518 |   -0.1612 |    0.0010 |
| O1       |     42 | nbeats         |              42 |         0.5699 |            0.8073 | -0.2374 |  -0.2852 |   -0.1860 |    0.0010 |
| O2       |      1 | nbeats         |               1 |         0.5430 |            0.7840 | -0.2410 |  -0.2833 |   -0.1939 |    0.0010 |
| O2       |      7 | nbeats         |               7 |         0.5510 |            0.8603 | -0.3093 |  -0.3703 |   -0.2480 |    0.0010 |
| O2       |     42 | nbeats         |              42 |         0.5851 |            0.7422 | -0.1571 |  -0.2408 |   -0.0787 |    0.0010 |

### Pooled across (origin, seed)

paired_delta_summary over the pairs above (n_mamba_better = pairs with delta < 0). For a deterministic baseline the pairs share one baseline run, so their spread is Mamba seed variance only.

| baseline       | mamba_cell   |   n_pairs | pairs                           |   mean_mamba |   mean_baseline |   mean_delta |   min_delta |   max_delta |   n_mamba_better |   n_sig_mamba_better |   n_sig_baseline_better |   sign_p |   wilcoxon_p |
|:---------------|:-------------|----------:|:--------------------------------|-------------:|----------------:|-------------:|------------:|------------:|-----------------:|---------------------:|------------------------:|---------:|-------------:|
| clustered_lstm | s5_cov       |         6 | O1/1 O1/7 O1/42 O2/1 O2/7 O2/42 |       0.5710 |          0.7904 |      -0.2194 |     -0.2585 |     -0.1896 |                6 |                    6 |                       0 |   0.0312 |       0.0312 |
| ets_mint       | s5_cov       |         6 | O1/1 O1/7 O1/42 O2/1 O2/7 O2/42 |       0.5710 |          0.5878 |      -0.0168 |     -0.0499 |      0.0294 |                5 |                    0 |                       0 |   0.2188 |       0.1562 |
| lightgbm       | s5_cov       |         6 | O1/1 O1/7 O1/42 O2/1 O2/7 O2/42 |       0.5710 |          0.5618 |       0.0092 |     -0.0672 |      0.0825 |                3 |                    0 |                       3 |   1.0000 |       0.5625 |
| nbeats         | s5_cov       |         6 | O1/1 O1/7 O1/42 O2/1 O2/7 O2/42 |       0.5710 |          0.8148 |      -0.2438 |     -0.3095 |     -0.1571 |                6 |                    6 |                       0 |   0.0312 |       0.0312 |
