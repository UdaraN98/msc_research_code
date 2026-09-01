# Post-hoc vs trainable reconciliation (seed 42, 28-day window)

Base-forecast incoherence: 988.1

| model                    | arm       |   wrmsse |   mean_rmsse |   Level_1 |   Level_4 |   Level_5 |   Level_10 |
|:-------------------------|:----------|---------:|-------------:|----------:|----------:|----------:|-----------:|
| posthoc_wls_var          | post-hoc  |  0.48562 |      0.75505 |   0.2881  |   0.39624 |   0.47124 |    0.78688 |
| posthoc_bu               | post-hoc  |  0.48964 |      0.75532 |   0.29411 |   0.40304 |   0.47464 |    0.78678 |
| posthoc_mint_shrink      | post-hoc  |  0.52752 |      0.75872 |   0.34561 |   0.45618 |   0.51615 |    0.79213 |
| posthoc_wls_struct       | post-hoc  |  0.60971 |      0.75737 |   0.47829 |   0.54659 |   0.62513 |    0.78885 |
| posthoc_ols              | post-hoc  |  0.72896 |      0.76454 |   0.63411 |   0.69069 |   0.79758 |    0.79346 |
| trainable_projection_ols | trainable |  0.87176 |      0.76805 |   0.87685 |   0.89447 |   0.88695 |    0.82878 |
| trainable_levelwise      | trainable |  0.87449 |      0.76655 |   0.88335 |   0.89897 |   0.88911 |    0.82653 |
| trainable_wrmsse         | trainable |  0.88663 |      0.76622 |   0.9024  |   0.91332 |   0.90411 |    0.82669 |
| trainable_levelwise_wls  | trainable |  0.88663 |      0.76622 |   0.9024  |   0.91332 |   0.90411 |    0.82669 |
| trainable_sharq_inspired | trainable |  1.07532 |      0.76745 |   1.18792 |   1.15979 |   1.12745 |    0.82611 |
| trainable_diff_mint_log  | trainable |  1.20042 |      0.76922 |   1.37364 |   1.32219 |   1.27445 |    0.83138 |
| trainable_erm            | trainable |  1.26131 |      0.77096 |   1.46228 |   1.39698 |   1.34263 |    0.84333 |
