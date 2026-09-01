# Post-hoc vs trainable reconciliation (seed 42, 28-day window)

Base-forecast incoherence: 1117.3

| model                    | arm       |   wrmsse |   mean_rmsse |   Level_1 |   Level_4 |   Level_5 |   Level_10 |
|:-------------------------|:----------|---------:|-------------:|----------:|----------:|----------:|-----------:|
| posthoc_wls_var          | post-hoc  |  0.47723 |      0.75418 |   0.28283 |   0.3878  |   0.45658 |    0.78168 |
| posthoc_bu               | post-hoc  |  0.48671 |      0.75467 |   0.29671 |   0.39859 |   0.4696  |    0.78194 |
| posthoc_mint_shrink      | post-hoc  |  0.53475 |      0.75895 |   0.35939 |   0.46353 |   0.52506 |    0.79103 |
| posthoc_wls_struct       | post-hoc  |  0.56515 |      0.75484 |   0.44025 |   0.50096 |   0.5371  |    0.78229 |
| posthoc_ols              | post-hoc  |  0.64038 |      0.75988 |   0.5456  |   0.59313 |   0.63771 |    0.78508 |
| trainable_wrmsse         | trainable |  0.85178 |      0.76664 |   0.85135 |   0.86934 |   0.86148 |    0.82494 |
| trainable_levelwise_wls  | trainable |  0.85178 |      0.76664 |   0.85135 |   0.86934 |   0.86148 |    0.82494 |
| trainable_levelwise      | trainable |  0.85854 |      0.76683 |   0.86035 |   0.88066 |   0.86923 |    0.8239  |
| trainable_projection_ols | trainable |  0.89387 |      0.76815 |   0.91354 |   0.92572 |   0.91133 |    0.8249  |
| trainable_sharq_inspired | trainable |  1.28147 |      0.77215 |   1.49605 |   1.43166 |   1.37018 |    0.82798 |
| trainable_diff_mint_log  | trainable |  1.59197 |      0.78019 |   1.94979 |   1.83664 |   1.74124 |    0.84021 |
| trainable_erm            | trainable |  1.84951 |      0.79    |   2.316   |   2.16909 |   2.05247 |    0.86048 |
