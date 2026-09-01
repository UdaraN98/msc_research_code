# Post-hoc vs trainable reconciliation (seed 1, 28-day window)

Base-forecast incoherence: 1185.6

| model                    | arm       |   wrmsse |   mean_rmsse |   Level_1 |   Level_4 |   Level_5 |   Level_10 |
|:-------------------------|:----------|---------:|-------------:|----------:|----------:|----------:|-----------:|
| posthoc_bu               | post-hoc  |  0.49411 |      0.75443 |   0.30086 |   0.41133 |   0.48068 |    0.78356 |
| posthoc_wls_var          | post-hoc  |  0.4949  |      0.75407 |   0.29754 |   0.41561 |   0.48305 |    0.78339 |
| posthoc_mint_shrink      | post-hoc  |  0.54171 |      0.76009 |   0.35082 |   0.48433 |   0.54024 |    0.79147 |
| posthoc_wls_struct       | post-hoc  |  0.63487 |      0.75757 |   0.51971 |   0.59038 |   0.6427  |    0.78671 |
| posthoc_ols              | post-hoc  |  0.72843 |      0.76481 |   0.63122 |   0.6977  |   0.79301 |    0.79178 |
| trainable_wrmsse         | trainable |  0.86355 |      0.76821 |   0.86611 |   0.88461 |   0.87564 |    0.82783 |
| trainable_levelwise_wls  | trainable |  0.86355 |      0.76821 |   0.86611 |   0.88461 |   0.87564 |    0.82783 |
| trainable_projection_ols | trainable |  0.88817 |      0.7687  |   0.90293 |   0.91744 |   0.90382 |    0.82849 |
| trainable_levelwise      | trainable |  0.90063 |      0.767   |   0.92435 |   0.93423 |   0.9174  |    0.82653 |
| trainable_sharq_inspired | trainable |  1.25639 |      0.7722  |   1.45478 |   1.39777 |   1.34254 |    0.83048 |
| trainable_diff_mint_log  | trainable |  1.57031 |      0.78003 |   1.91394 |   1.80645 |   1.71662 |    0.84425 |
| trainable_erm            | trainable |  1.72308 |      0.78695 |   2.13102 |   2.0001  |   1.89827 |    0.8629  |
