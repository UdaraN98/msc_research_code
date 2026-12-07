# R2: reconciliation study rescored with the exact-metric WRMSSE test

Source forecasts: `artifacts/G15_study/seed_{42,1,7}/forecasts/` (read-only). Regenerate: `python scripts/rescore_reconciliation_r2.py --n-boot 2000`.

Scoring matches `scripts/run_reconciliation_study.py`: origin O3 (test 2016-04-25..2016-05-22, 28 scored days), WRMSSE scales and dollar weights from the bottom-level training history before the validation window (`trb`), all 12 levels over the full 3,049-series bottom level. delta = WRMSSE(method) - WRMSSE(posthoc_bu); negative = better than bottom-up (no reconciliation).

## Headline

Verdicts that change under the exact-metric test (old bottom-level DM -> exact WRMSSE):

- `trainable_levelwise_wls`: mixed (2 better, 0 worse, 1 n.s.) -> **worse (3/3 seeds p<0.05)**
- `trainable_wrmsse`: mixed (2 better, 0 worse, 1 n.s.) -> **worse (3/3 seeds p<0.05)**
- `trainable_levelwise`: mixed (2 better, 0 worse, 1 n.s.) -> **worse (3/3 seeds p<0.05)**
- `trainable_projection_ols`: n.s. -> **worse (3/3 seeds p<0.05)**
- `trainable_sharq_inspired`: mixed (0 better, 1 worse, 2 n.s.) -> **worse (3/3 seeds p<0.05)**

## Recomputation check

Recomputed seed-mean WRMSSE vs `multiseed_leaderboard.csv` (means of 5-dp-rounded per-seed values). Max |diff| = 2.3e-06 (tolerance 1e-4): **PASS**.

| model                    |   leaderboard_mean |   recomputed_mean |   abs_diff |
|:-------------------------|-------------------:|------------------:|-----------:|
| posthoc_wls_var          |           0.487563 |          0.487562 |   0.000002 |
| posthoc_bu               |           0.491417 |          0.491416 |   0.000001 |
| posthoc_mint_shrink      |           0.539803 |          0.539805 |   0.000001 |
| posthoc_wls_struct       |           0.631760 |          0.631760 |   0.000000 |
| posthoc_ols              |           0.741217 |          0.741215 |   0.000001 |
| trainable_levelwise_wls  |           0.865040 |          0.865038 |   0.000002 |
| trainable_wrmsse         |           0.865040 |          0.865038 |   0.000002 |
| trainable_levelwise      |           0.885920 |          0.885919 |   0.000001 |
| trainable_projection_ols |           0.892027 |          0.892028 |   0.000001 |
| trainable_sharq_inspired |           1.275940 |          1.275939 |   0.000001 |
| trainable_diff_mint_log  |           1.602290 |          1.602292 |   0.000002 |
| trainable_erm            |           1.804003 |          1.804002 |   0.000002 |

## Verdicts: exact-metric test vs the old bottom-level DM test

Exact-metric verdict: seed-mean bootstrap (the seed-averaged delta, all seeds resampled on the same 7-day blocks of the shared test window), Holm-adjusted over the methods; the count is how many seeds are individually significant in that direction. Old DM: `multiseed_dm_vs_bu.csv` (bottom-level squared errors only, flattened over series). With 3 seeds the across-seed sign test cannot go below p = 0.25 and Wilcoxon needs n >= 6, so the seed-pooled columns are descriptive.

| model                    |   n_seeds |   mean_delta |   n_better |   n_sig_worse |   n_sig_better |   sign_p | wilcoxon_p   |   seedmean_ci_low |   seedmean_ci_high |   seedmean_p |   seedmean_p_holm | verdict                  |   dm_sig_better |   dm_sig_worse | dm_verdict                        |
|:-------------------------|----------:|-------------:|-----------:|--------------:|---------------:|---------:|:-------------|------------------:|-------------------:|-------------:|------------------:|:-------------------------|----------------:|---------------:|:----------------------------------|
| posthoc_wls_var          |         3 |      -0.0039 |          2 |             0 |              0 |   1.0000 |              |           -0.0178 |             0.0107 |       0.5727 |            0.5727 | n.s.                     |               0 |              0 | n.s.                              |
| posthoc_mint_shrink      |         3 |       0.0484 |          0 |             2 |              0 |   0.2500 |              |            0.0069 |             0.0811 |       0.0270 |            0.0540 | n.s.                     |               0 |              0 | n.s.                              |
| posthoc_wls_struct       |         3 |       0.1403 |          0 |             3 |              0 |   0.2500 |              |            0.0772 |             0.1901 |       0.0010 |            0.0110 | worse (3/3 seeds p<0.05) |               0 |              3 | worse (every seed)                |
| posthoc_ols              |         3 |       0.2498 |          0 |             3 |              0 |   0.2500 |              |            0.1843 |             0.3047 |       0.0010 |            0.0110 | worse (3/3 seeds p<0.05) |               0 |              3 | worse (every seed)                |
| trainable_levelwise_wls  |         3 |       0.3736 |          0 |             3 |              0 |   0.2500 |              |            0.0626 |             0.6816 |       0.0010 |            0.0110 | worse (3/3 seeds p<0.05) |               2 |              0 | mixed (2 better, 0 worse, 1 n.s.) |
| trainable_wrmsse         |         3 |       0.3736 |          0 |             3 |              0 |   0.2500 |              |            0.0626 |             0.6816 |       0.0010 |            0.0110 | worse (3/3 seeds p<0.05) |               2 |              0 | mixed (2 better, 0 worse, 1 n.s.) |
| trainable_levelwise      |         3 |       0.3945 |          0 |             3 |              0 |   0.2500 |              |            0.0872 |             0.7025 |       0.0010 |            0.0110 | worse (3/3 seeds p<0.05) |               2 |              0 | mixed (2 better, 0 worse, 1 n.s.) |
| trainable_projection_ols |         3 |       0.4006 |          0 |             3 |              0 |   0.2500 |              |            0.0943 |             0.7053 |       0.0010 |            0.0110 | worse (3/3 seeds p<0.05) |               0 |              0 | n.s.                              |
| trainable_sharq_inspired |         3 |       0.7845 |          0 |             3 |              0 |   0.2500 |              |            0.5137 |             1.0626 |       0.0010 |            0.0110 | worse (3/3 seeds p<0.05) |               0 |              1 | mixed (0 better, 1 worse, 2 n.s.) |
| trainable_diff_mint_log  |         3 |       1.1109 |          0 |             3 |              0 |   0.2500 |              |            0.8696 |             1.3608 |       0.0010 |            0.0110 | worse (3/3 seeds p<0.05) |               0 |              3 | worse (every seed)                |
| trainable_erm            |         3 |       1.3126 |          0 |             3 |              0 |   0.2500 |              |            1.0890 |             1.5479 |       0.0010 |            0.0110 | worse (3/3 seeds p<0.05) |               0 |              3 | worse (every seed)                |

## Per-seed exact-metric tests

wrmsse_delta_test: circular 7-day block bootstrap, 2000 resamples; 95% percentile CI; two-sided p (floor 2/(n_boot+1)).

|   seed | model                    |   delta |   ci_low |   ci_high |   p_value |
|-------:|:-------------------------|--------:|---------:|----------:|----------:|
|      1 | posthoc_mint_shrink      |  0.0476 |   0.0064 |    0.0838 |    0.0250 |
|      7 | posthoc_mint_shrink      |  0.0495 |  -0.0010 |    0.0962 |    0.0550 |
|     42 | posthoc_mint_shrink      |  0.0480 |   0.0118 |    0.0756 |    0.0070 |
|      1 | posthoc_ols              |  0.2343 |   0.1787 |    0.2962 |    0.0010 |
|      7 | posthoc_ols              |  0.3614 |   0.2587 |    0.4507 |    0.0010 |
|     42 | posthoc_ols              |  0.1537 |   0.0876 |    0.2133 |    0.0010 |
|      1 | posthoc_wls_struct       |  0.1408 |   0.0917 |    0.1878 |    0.0010 |
|      7 | posthoc_wls_struct       |  0.2018 |   0.1193 |    0.2698 |    0.0010 |
|     42 | posthoc_wls_struct       |  0.0784 |   0.0126 |    0.1395 |    0.0200 |
|      1 | posthoc_wls_var          |  0.0008 |  -0.0160 |    0.0177 |    0.9865 |
|      7 | posthoc_wls_var          | -0.0029 |  -0.0179 |    0.0123 |    0.6907 |
|     42 | posthoc_wls_var          | -0.0095 |  -0.0200 |    0.0029 |    0.1089 |
|      1 | trainable_diff_mint_log  |  1.0762 |   0.8411 |    1.3294 |    0.0010 |
|      7 | trainable_diff_mint_log  |  1.1512 |   0.8985 |    1.4087 |    0.0010 |
|     42 | trainable_diff_mint_log  |  1.1053 |   0.8703 |    1.3409 |    0.0010 |
|      1 | trainable_erm            |  1.2290 |   1.0107 |    1.4690 |    0.0010 |
|      7 | trainable_erm            |  1.3460 |   1.0999 |    1.6025 |    0.0010 |
|     42 | trainable_erm            |  1.3628 |   1.1514 |    1.5785 |    0.0010 |
|      1 | trainable_levelwise      |  0.4065 |   0.0975 |    0.7209 |    0.0010 |
|      7 | trainable_levelwise      |  0.4052 |   0.0966 |    0.7183 |    0.0010 |
|     42 | trainable_levelwise      |  0.3718 |   0.0638 |    0.6695 |    0.0010 |
|      1 | trainable_levelwise_wls  |  0.3694 |   0.0561 |    0.6878 |    0.0010 |
|      7 | trainable_levelwise_wls  |  0.3864 |   0.0779 |    0.6971 |    0.0010 |
|     42 | trainable_levelwise_wls  |  0.3651 |   0.0533 |    0.6636 |    0.0010 |
|      1 | trainable_projection_ols |  0.3941 |   0.0884 |    0.7059 |    0.0010 |
|      7 | trainable_projection_ols |  0.4006 |   0.0922 |    0.7124 |    0.0010 |
|     42 | trainable_projection_ols |  0.4072 |   0.0993 |    0.7019 |    0.0010 |
|      1 | trainable_sharq_inspired |  0.7623 |   0.4927 |    1.0454 |    0.0010 |
|      7 | trainable_sharq_inspired |  0.7965 |   0.5176 |    1.0831 |    0.0010 |
|     42 | trainable_sharq_inspired |  0.7948 |   0.5302 |    1.0591 |    0.0010 |
|      1 | trainable_wrmsse         |  0.3694 |   0.0561 |    0.6878 |    0.0010 |
|      7 | trainable_wrmsse         |  0.3864 |   0.0779 |    0.6971 |    0.0010 |
|     42 | trainable_wrmsse         |  0.3651 |   0.0533 |    0.6636 |    0.0010 |

## Notes

- `trainable_wrmsse` and `trainable_levelwise_wls` produced numerically near-identical forecasts for every seed (max |diff| 5.9e-05 per series-day), so their rows agree to 4 dp: count them as one method when correcting for multiplicity.
