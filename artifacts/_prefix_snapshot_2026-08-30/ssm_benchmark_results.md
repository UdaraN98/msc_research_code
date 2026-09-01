# M5 SSM Benchmark — 7 Models

Stores: `['CA_1']`  |  Horizon: 28d  |  3,049 bottom-level series

## Models

| Tag | Description |
|---|---|
| lightgbm       | LightGBM global (Tweedie, Kaggle 1st-place params) |
| clustered_lstm | LSTM per dept_id cluster (7 models) |
| ets_mint       | ETS per-series + MinTrace-WLS reconciliation |
| nbeats         | N-BEATS Interpretable (neuralforecast) |
| s4_global      | S4D-Real global (FFT conv kernel) |
| mamba_global   | Mamba global (selective scan) |
| mamba_recon    | Mamba + differentiable hierarchical reconciliation |

## Per-Level WRMSSE (official M5 formula, dollar-weighted)

| model          |   wrmsse |   mean_rmsse |   Level_1 |   Level_2 |   Level_3 |   Level_4 |   Level_5 |   Level_6 |   Level_7 |   Level_8 |   Level_9 |   Level_10 |   Level_11 |   Level_12 |   runtime_s |
|:---------------|---------:|-------------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|-----------:|-----------:|-----------:|------------:|
| lightgbm       |  0.49457 |      0.76032 |   0.29069 |   0.29069 |   0.29069 |   0.41881 |   0.47408 |   0.41881 |   0.47408 |   0.41881 |   0.47408 |    0.79469 |    0.79469 |    0.79469 |       nan   |
| clustered_lstm |  0.76011 |      0.7714  |   0.72982 |   0.72982 |   0.72982 |   0.73941 |   0.76691 |   0.73941 |   0.76691 |   0.73941 |   0.76691 |    0.8043  |    0.8043  |    0.8043  |       nan   |
| ets_mint       |  2.58948 |      1.6375  |   0.4915  |   0.4915  |   0.4915  |   4.30793 |   4.11439 |   4.30793 |   4.11439 |   4.30793 |   4.11439 |    1.44411 |    1.44411 |    1.44411 |       nan   |
| nbeats         |  1.60156 |      0.79567 |   1.95282 |   1.95282 |   1.95282 |   1.84325 |   1.77054 |   1.84325 |   1.77054 |   1.84325 |   1.77054 |    0.83962 |    0.83962 |    0.83962 |       nan   |
| s4_global      |  1.36745 |      0.77528 |   1.61953 |   1.61953 |   1.61953 |   1.54128 |   1.46418 |   1.54128 |   1.46418 |   1.54128 |   1.46418 |    0.8448  |    0.8448  |    0.8448  |       792.3 |
| mamba_global   |  1.29525 |      0.77161 |   1.51841 |   1.51841 |   1.51841 |   1.44922 |   1.3803  |   1.44922 |   1.3803  |   1.44922 |   1.3803  |    0.83305 |    0.83305 |    0.83305 |     18287.4 |
| mamba_recon    |  1.32607 |      0.76491 |   1.56799 |   1.56799 |   1.56799 |   1.49066 |   1.42626 |   1.49066 |   1.42626 |   1.49066 |   1.42626 |    0.81936 |    0.81936 |    0.81936 |     20507.1 |

## Diebold-Mariano Pairwise Tests (all 21 pairs)

| model_1        | model_2        |   DM_stat |   p_value | better           |
|:---------------|:---------------|----------:|----------:|:-----------------|
| lightgbm       | clustered_lstm |   -1.4218 |    0.1551 | neither (p≥0.05) |
| lightgbm       | ets_mint       |   -7.7449 |    0      | lightgbm         |
| lightgbm       | nbeats         |   -5.573  |    0      | lightgbm         |
| lightgbm       | s4_global      |   -4.1896 |    0      | lightgbm         |
| lightgbm       | mamba_global   |   -3.5504 |    0.0004 | lightgbm         |
| lightgbm       | mamba_recon    |   -2.0299 |    0.0424 | lightgbm         |
| clustered_lstm | ets_mint       |   -7.5581 |    0      | clustered_lstm   |
| clustered_lstm | nbeats         |   -2.9531 |    0.0031 | clustered_lstm   |
| clustered_lstm | s4_global      |   -2.4216 |    0.0155 | clustered_lstm   |
| clustered_lstm | mamba_global   |   -1.8575 |    0.0632 | neither (p≥0.05) |
| clustered_lstm | mamba_recon    |   -1.0443 |    0.2963 | neither (p≥0.05) |
| ets_mint       | nbeats         |    7.6762 |    0      | nbeats           |
| ets_mint       | s4_global      |    7.79   |    0      | s4_global        |
| ets_mint       | mamba_global   |    7.8219 |    0      | mamba_global     |
| ets_mint       | mamba_recon    |    7.8893 |    0      | mamba_recon      |
| nbeats         | s4_global      |    0.2432 |    0.8079 | neither (p≥0.05) |
| nbeats         | mamba_global   |    2.1059 |    0.0352 | mamba_global     |
| nbeats         | mamba_recon    |    3.0703 |    0.0021 | mamba_recon      |
| s4_global      | mamba_global   |    5.062  |    0      | mamba_global     |
| s4_global      | mamba_recon    |    2.5313 |    0.0114 | mamba_recon      |
| mamba_global   | mamba_recon    |    1.6197 |    0.1053 | neither (p≥0.05) |

## Notes

- WRMSSE = mean of 12 per-level weighted RMSSEs (official M5 formula).
- Dollar-sales weights recomputed within the CA_1 subset.
- S4D and Mamba: global models trained on all 3,049 series; sliding windows stride=7, SEQ_LEN=56.
- mamba_recon: pre-trained with MSE, then fine-tuned with ∂(S @ ŷ_bottom) reconciliation loss.
- SSM inference: standard base forecasts; no post-hoc reconciliation applied.
- DM test: d = e1² - e2²; positive stat → model_1 has higher loss → model_2 better.
