# Multi-seed reconciliation leaderboard (3 seed(s))

| model                    | arm       |   count |     mean |        std |   rel_std_% | unstable   |
|:-------------------------|:----------|--------:|---------:|-----------:|------------:|:-----------|
| posthoc_wls_var          | post-hoc  |       3 | 0.487563 | 0.00920827 |    1.88863  |            |
| posthoc_bu               | post-hoc  |       3 | 0.491417 | 0.00409025 |    0.832338 |            |
| posthoc_mint_shrink      | post-hoc  |       3 | 0.539803 | 0.00442002 |    0.81882  |            |
| posthoc_wls_struct       | post-hoc  |       3 | 0.63176  | 0.0651107  |   10.3062   | yes        |
| posthoc_ols              | post-hoc  |       3 | 0.741217 | 0.1078     |   14.5437   | yes        |
| trainable_levelwise_wls  | trainable |       3 | 0.86504  | 0.0140643  |    1.62586  |            |
| trainable_wrmsse         | trainable |       3 | 0.86504  | 0.0140643  |    1.62586  |            |
| trainable_levelwise      | trainable |       3 | 0.88592  | 0.0237337  |    2.67899  |            |
| trainable_projection_ols | trainable |       3 | 0.892027 | 0.00334105 |    0.374546 |            |
| trainable_sharq_inspired | trainable |       3 | 1.27594  | 0.0174549  |    1.368    |            |
| trainable_diff_mint_log  | trainable |       3 | 1.60229  | 0.0382002  |    2.3841   |            |
| trainable_erm            | trainable |       3 | 1.804    | 0.070263   |    3.89484  |            |
