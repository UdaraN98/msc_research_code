# M5 Baselines Benchmark

Stores: `['CA_1']`  |  Horizon: 28d  |  3,049 bottom-level series

## Per-Level WRMSSE (official M5 formula, dollar-weighted)

| model          |   wrmsse |   mean_rmsse |   Level_1 |   Level_2 |   Level_3 |   Level_4 |   Level_5 |   Level_6 |   Level_7 |   Level_8 |   Level_9 |   Level_10 |   Level_11 |   Level_12 |
|:---------------|---------:|-------------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|-----------:|-----------:|-----------:|
| lightgbm       |  0.49457 |      0.76032 |   0.29069 |   0.29069 |   0.29069 |   0.41881 |   0.47408 |   0.41881 |   0.47408 |   0.41881 |   0.47408 |    0.79469 |    0.79469 |    0.79469 |
| clustered_lstm |  0.76011 |      0.7714  |   0.72982 |   0.72982 |   0.72982 |   0.73941 |   0.76691 |   0.73941 |   0.76691 |   0.73941 |   0.76691 |    0.8043  |    0.8043  |    0.8043  |
| ets_mint       |  2.58948 |      1.6375  |   0.4915  |   0.4915  |   0.4915  |   4.30793 |   4.11439 |   4.30793 |   4.11439 |   4.30793 |   4.11439 |    1.44411 |    1.44411 |    1.44411 |
| nbeats         |  1.60156 |      0.79567 |   1.95282 |   1.95282 |   1.95282 |   1.84325 |   1.77054 |   1.84325 |   1.77054 |   1.84325 |   1.77054 |    0.83962 |    0.83962 |    0.83962 |

## Diebold-Mariano Pairwise Tests

| model_1        | model_2        |   DM_stat |   p_value | better           |
|:---------------|:---------------|----------:|----------:|:-----------------|
| lightgbm       | clustered_lstm |   -1.4218 |    0.1551 | neither (p≥0.05) |
| lightgbm       | ets_mint       |   -7.7449 |    0      | lightgbm         |
| lightgbm       | nbeats         |   -5.573  |    0      | lightgbm         |
| clustered_lstm | ets_mint       |   -7.5581 |    0      | clustered_lstm   |
| clustered_lstm | nbeats         |   -2.9531 |    0.0031 | clustered_lstm   |
| ets_mint       | nbeats         |    7.6762 |    0      | nbeats           |

## M5 Hierarchy Level Definitions

| Level | Description | Series count |
|---|---|---|
| Level_1 | Total | 1 |
| Level_2 | State (CA) | 1 |
| Level_3 | Store (CA_1) | 1 |
| Level_4 | Category × Store | 3 |
| Level_5 | Dept × Store | 7 |
| Level_6 | Category × State | 3 |
| Level_7 | Dept × State | 7 |
| Level_8 | Category | 3 |
| Level_9 | Dept | 7 |
| Level_10 | Item × State | 3049 |
| Level_11 | Item × Store (CA_1) | 3049 |
| Level_12 | Item × State (CA) | 3049 |

## Notes

- WRMSSE = mean of 12 per-level weighted RMSSEs (official M5 formula).
- Dollar-sales weights recomputed within the CA_1 subset (not comparable to full M5 leaderboard).
- ETS+MinT high category/dept WRMSSE (Level_4–9 ≈ 4.1–4.3) is a known limitation: MinTrace-WLS
  optimises the full-hierarchy WLS objective, not per-category errors; category-level biases remain.
- N-BEATS trained for 15 max_steps (1 epoch); increase configs/default.yaml nbeats.epochs for more training.
- See series_ordering.json for the canonical series order reused by SSM/Mamba models.
