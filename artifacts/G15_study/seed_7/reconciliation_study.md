# Post-hoc vs trainable reconciliation (seed 7, 28-day window)

Base-forecast incoherence: 1660.6

| model                    | arm       |   wrmsse |   mean_rmsse |   Level_1 |   Level_4 |   Level_5 |   Level_10 |
|:-------------------------|:----------|---------:|-------------:|----------:|----------:|----------:|-----------:|
| posthoc_wls_var          | post-hoc  |  0.49056 |      0.7541  |   0.29453 |   0.40522 |   0.47477 |    0.78773 |
| posthoc_bu               | post-hoc  |  0.49343 |      0.75452 |   0.29799 |   0.40917 |   0.47867 |    0.78788 |
| posthoc_mint_shrink      | post-hoc  |  0.54295 |      0.7597  |   0.35716 |   0.47895 |   0.53715 |    0.79854 |
| posthoc_wls_struct       | post-hoc  |  0.69526 |      0.75881 |   0.61982 |   0.66124 |   0.70813 |    0.79183 |
| posthoc_ols              | post-hoc  |  0.85484 |      0.76898 |   0.8377  |   0.85916 |   0.92382 |    0.79867 |
| trainable_wrmsse         | trainable |  0.87979 |      0.76808 |   0.88865 |   0.9038  |   0.89497 |    0.83172 |
| trainable_levelwise_wls  | trainable |  0.87979 |      0.76808 |   0.88865 |   0.9038  |   0.89497 |    0.83172 |
| trainable_projection_ols | trainable |  0.89404 |      0.76894 |   0.91065 |   0.92444 |   0.91089 |    0.83019 |
| trainable_levelwise      | trainable |  0.89859 |      0.76719 |   0.91974 |   0.93064 |   0.91529 |    0.82871 |
| trainable_sharq_inspired | trainable |  1.28996 |      0.77435 |   1.50082 |   1.44131 |   1.38429 |    0.83342 |
| trainable_diff_mint_log  | trainable |  1.64459 |      0.7833  |   2.01744 |   1.90432 |   1.80871 |    0.8479  |
| trainable_erm            | trainable |  1.83942 |      0.79053 |   2.29276 |   2.15493 |   2.04286 |    0.86713 |
