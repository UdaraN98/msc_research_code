# Series-embedding ablation (CA_1, O1+O2, seeds 1, 7, 42)

WRMSSE, mean over seeds x windows. `emb=yes` runs: artifacts/embedding_ablation (code SHA in each manifest).

| model       | emb   | cell      |   mean |   std |   count |
|:------------|:------|:----------|-------:|------:|--------:|
| lstm_global | no    | s5_cov    |  0.571 | 0.028 |       6 |
| lstm_global | no    | s5_nocov  |  0.741 | 0.008 |       6 |
| lstm_global | no    | s7_cov    |  1.51  | 0.205 |       6 |
| lstm_global | no    | s7_nocov  |  1.391 | 0.03  |       6 |
| lstm_global | no    | s7r_cov   |  0.569 | 0.032 |       6 |
| lstm_global | no    | s7r_nocov |  0.753 | 0.011 |       6 |
| lstm_global | yes   | s5_cov    |  0.592 | 0.022 |       6 |
| lstm_global | yes   | s5_nocov  |  0.753 | 0.018 |       6 |
| lstm_global | yes   | s7_cov    |  1.524 | 0.171 |       6 |
| lstm_global | yes   | s7_nocov  |  1.484 | 0.018 |       6 |
| lstm_global | yes   | s7r_cov   |  0.692 | 0.046 |       6 |
| lstm_global | yes   | s7r_nocov |  1.092 | 0.025 |       6 |
| mlp_global  | no    | s5_cov    |  0.576 | 0.025 |       6 |
| mlp_global  | no    | s5_nocov  |  0.762 | 0.007 |       6 |
| mlp_global  | no    | s7_cov    |  1.381 | 0.162 |       6 |
| mlp_global  | no    | s7_nocov  |  1.221 | 0.011 |       6 |
| mlp_global  | no    | s7r_cov   |  0.575 | 0.028 |       6 |
| mlp_global  | no    | s7r_nocov |  0.767 | 0.011 |       6 |
| mlp_global  | yes   | s5_cov    |  0.608 | 0.01  |       6 |
| mlp_global  | yes   | s5_nocov  |  0.765 | 0.009 |       6 |
| mlp_global  | yes   | s7_cov    |  1.353 | 0.211 |       6 |
| mlp_global  | yes   | s7_nocov  |  1.349 | 0.011 |       6 |
| mlp_global  | yes   | s7r_cov   |  0.621 | 0.015 |       6 |
| mlp_global  | yes   | s7r_nocov |  0.977 | 0.019 |       6 |

## Gap between random-offset stride 7 and coprime stride 5

P7 predicts a positive gap without covariates once the embedding is on.

| model       | covariates   | embedding   |   n |   gap s7r - s5 (mean) |    min |   max |
|:------------|:-------------|:------------|----:|----------------------:|-------:|------:|
| lstm_global | cov          | no          |   6 |                -0.002 | -0.058 | 0.021 |
| lstm_global | nocov        | no          |   6 |                 0.012 | -0.006 | 0.027 |
| lstm_global | cov          | yes         |   6 |                 0.1   |  0.034 | 0.137 |
| lstm_global | nocov        | yes         |   6 |                 0.339 |  0.305 | 0.363 |
| mlp_global  | cov          | no          |   6 |                -0.001 | -0.012 | 0.012 |
| mlp_global  | nocov        | no          |   6 |                 0.005 | -0.005 | 0.013 |
| mlp_global  | cov          | yes         |   6 |                 0.013 |  0.002 | 0.032 |
| mlp_global  | nocov        | yes         |   6 |                 0.212 |  0.183 | 0.233 |

## Share of embedding runs with the predicted 2-day shift (no covariates)

| model       | cell      |   shift_ok |
|:------------|:----------|-----------:|
| lstm_global | s5_nocov  |          0 |
| lstm_global | s7_nocov  |          1 |
| lstm_global | s7r_nocov |          0 |
| mlp_global  | s5_nocov  |          0 |
| mlp_global  | s7_nocov  |          1 |
| mlp_global  | s7r_nocov |          0 |
