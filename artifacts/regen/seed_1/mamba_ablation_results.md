# Mamba Ablation Benchmark

Stores: `['CA_1']`  |  Horizon: 28d  |  3,049 bottom-level series

## Models

| Variant | Description |
|---|---|
| mamba_global | Raw Mamba — no reconciliation |
| mamba_feat | Mamba + 22 safe features — no reconciliation |
| mamba_recon_diff_mint_log | Stage 2 log1p-MSE (original method) |
| mamba_recon_wrmsse | Stage 2 WRMSSE surrogate |
| mamba_recon_levelwise | Stage 2 equal-weight per-level MSE |
| mamba_recon_projection_ols | Stage 2 MinTrace-OLS projection |
| mamba_recon_erm | Stage 2 ERM learned matrix G |
| mamba_recon_levelwise_wls | Stage 2 WLS by inverse naïve variance |
| mamba_recon_sharq_inspired | Stage 2 per-level MAE (outlier-robust) |
| mamba_recon_feat_wrmsse | Features + Stage 2 WRMSSE surrogate |
| mamba_recon_feat_levelwise | Features + Stage 2 per-level MSE |
| mamba_recon_feat_sharq_inspired | Features + Stage 2 per-level MAE |

**Stage-1 base** for `mamba_recon_*` = `mamba_global` pretrained weights.  
**Stage-1 base** for `mamba_recon_feat_*` = `mamba_feat` pretrained weights.  
**Safe features** = SSM_SAFE_FEATURE_COLS (22: lags, rolling, price, release).  
No post-hoc reconciliation applied at inference for any variant.

## Per-Level WRMSSE (official M5 formula)

| model                           |   wrmsse |   mean_rmsse |   Level_1 |   Level_2 |   Level_3 |   Level_4 |   Level_5 |   Level_6 |   Level_7 |   Level_8 |   Level_9 |   Level_10 |   Level_11 |   Level_12 | runtime_s   |
|:--------------------------------|---------:|-------------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|-----------:|-----------:|-----------:|:------------|
| mamba_global                    |  1.3215  |      0.77221 |   1.55909 |   1.55909 |   1.55909 |   1.48189 |   1.40961 |   1.48189 |   1.40961 |   1.48189 |   1.40961 |    0.8354  |    0.8354  |    0.8354  |             |
| mamba_feat                      |  1.18001 |      0.76428 |   1.3541  |   1.3541  |   1.3541  |   1.30155 |   1.24719 |   1.30155 |   1.24719 |   1.30155 |   1.24719 |    0.8172  |    0.8172  |    0.8172  |             |
| mamba_recon_diff_mint_log       |  1.47194 |      0.76993 |   1.78624 |   1.78624 |   1.78624 |   1.68162 |   1.60214 |   1.68162 |   1.60214 |   1.68162 |   1.60214 |    0.81777 |    0.81777 |    0.81777 |             |
| mamba_recon_wrmsse              |  0.62482 |      0.75854 |   0.50283 |   0.50283 |   0.50283 |   0.57322 |   0.62902 |   0.57322 |   0.62902 |   0.57322 |   0.62902 |    0.79421 |    0.79421 |    0.79421 |             |
| mamba_recon_levelwise           |  0.67215 |      0.75962 |   0.5806  |   0.5806  |   0.5806  |   0.63533 |   0.67956 |   0.63533 |   0.67956 |   0.63533 |   0.67956 |    0.79313 |    0.79313 |    0.79313 |             |
| mamba_recon_projection_ols      |  0.66204 |      0.76299 |   0.56454 |   0.56454 |   0.56454 |   0.61952 |   0.66968 |   0.61952 |   0.66968 |   0.61952 |   0.66968 |    0.79441 |    0.79441 |    0.79441 |             |
| mamba_recon_erm                 |  1.77562 |      0.78334 |   2.21181 |   2.21181 |   2.21181 |   2.07402 |   1.97152 |   2.07402 |   1.97152 |   2.07402 |   1.97152 |    0.84511 |    0.84511 |    0.84511 |             |
| mamba_recon_levelwise_wls       |  0.62482 |      0.75854 |   0.50283 |   0.50283 |   0.50283 |   0.57322 |   0.62902 |   0.57322 |   0.62902 |   0.57322 |   0.62902 |    0.79421 |    0.79421 |    0.79421 |             |
| mamba_recon_sharq_inspired      |  1.01501 |      0.75927 |   1.12054 |   1.12054 |   1.12054 |   1.08204 |   1.06172 |   1.08204 |   1.06172 |   1.08204 |   1.06172 |    0.79573 |    0.79573 |    0.79573 |             |
| mamba_recon_feat_wrmsse         |  0.64916 |      0.75485 |   0.55005 |   0.55005 |   0.55005 |   0.61379 |   0.64495 |   0.61379 |   0.64495 |   0.61379 |   0.64495 |    0.78786 |    0.78786 |    0.78786 |             |
| mamba_recon_feat_levelwise      |  0.65401 |      0.75471 |   0.55987 |   0.55987 |   0.55987 |   0.62023 |   0.64937 |   0.62023 |   0.64937 |   0.62023 |   0.64937 |    0.78657 |    0.78657 |    0.78657 |             |
| mamba_recon_feat_sharq_inspired |  1.03917 |      0.75903 |   1.16261 |   1.16261 |   1.16261 |   1.1186  |   1.08496 |   1.1186  |   1.08496 |   1.1186  |   1.08496 |    0.79051 |    0.79051 |    0.79051 |             |

## Diebold-Mariano Pairwise Tests

| model_1                    | model_2                         |   DM_stat |   p_value | better                          |
|:---------------------------|:--------------------------------|----------:|----------:|:--------------------------------|
| mamba_global               | mamba_feat                      |    2.5762 |    0.01   | mamba_feat                      |
| mamba_global               | mamba_recon_diff_mint_log       |    0.7878 |    0.4308 | neither (p≥0.05)                |
| mamba_global               | mamba_recon_wrmsse              |    3.9925 |    0.0001 | mamba_recon_wrmsse              |
| mamba_global               | mamba_recon_levelwise           |    3.8353 |    0.0001 | mamba_recon_levelwise           |
| mamba_global               | mamba_recon_projection_ols      |    2.2242 |    0.0261 | mamba_recon_projection_ols      |
| mamba_global               | mamba_recon_erm                 |   -1.2243 |    0.2209 | neither (p≥0.05)                |
| mamba_global               | mamba_recon_levelwise_wls       |    3.9925 |    0.0001 | mamba_recon_levelwise_wls       |
| mamba_global               | mamba_recon_sharq_inspired      |    3.2908 |    0.001  | mamba_recon_sharq_inspired      |
| mamba_global               | mamba_recon_feat_wrmsse         |    3.7154 |    0.0002 | mamba_recon_feat_wrmsse         |
| mamba_global               | mamba_recon_feat_levelwise      |    3.778  |    0.0002 | mamba_recon_feat_levelwise      |
| mamba_global               | mamba_recon_feat_sharq_inspired |    3.3853 |    0.0007 | mamba_recon_feat_sharq_inspired |
| mamba_feat                 | mamba_recon_diff_mint_log       |   -3.2878 |    0.001  | mamba_feat                      |
| mamba_feat                 | mamba_recon_wrmsse              |    0.9391 |    0.3477 | neither (p≥0.05)                |
| mamba_feat                 | mamba_recon_levelwise           |    1.177  |    0.2392 | neither (p≥0.05)                |
| mamba_feat                 | mamba_recon_projection_ols      |   -0.4687 |    0.6393 | neither (p≥0.05)                |
| mamba_feat                 | mamba_recon_erm                 |   -3.3943 |    0.0007 | mamba_feat                      |
| mamba_feat                 | mamba_recon_levelwise_wls       |    0.9391 |    0.3477 | neither (p≥0.05)                |
| mamba_feat                 | mamba_recon_sharq_inspired      |    0.5732 |    0.5665 | neither (p≥0.05)                |
| mamba_feat                 | mamba_recon_feat_wrmsse         |    3.3806 |    0.0007 | mamba_recon_feat_wrmsse         |
| mamba_feat                 | mamba_recon_feat_levelwise      |    3.3573 |    0.0008 | mamba_recon_feat_levelwise      |
| mamba_feat                 | mamba_recon_feat_sharq_inspired |    0.8791 |    0.3794 | neither (p≥0.05)                |
| mamba_recon_diff_mint_log  | mamba_recon_wrmsse              |    3.2161 |    0.0013 | mamba_recon_wrmsse              |
| mamba_recon_diff_mint_log  | mamba_recon_levelwise           |    3.4182 |    0.0006 | mamba_recon_levelwise           |
| mamba_recon_diff_mint_log  | mamba_recon_projection_ols      |    1.0391 |    0.2987 | neither (p≥0.05)                |
| mamba_recon_diff_mint_log  | mamba_recon_erm                 |   -2.4295 |    0.0151 | mamba_recon_diff_mint_log       |
| mamba_recon_diff_mint_log  | mamba_recon_levelwise_wls       |    3.2161 |    0.0013 | mamba_recon_levelwise_wls       |
| mamba_recon_diff_mint_log  | mamba_recon_sharq_inspired      |    4.3475 |    0      | mamba_recon_sharq_inspired      |
| mamba_recon_diff_mint_log  | mamba_recon_feat_wrmsse         |    4.0101 |    0.0001 | mamba_recon_feat_wrmsse         |
| mamba_recon_diff_mint_log  | mamba_recon_feat_levelwise      |    4.0555 |    0.0001 | mamba_recon_feat_levelwise      |
| mamba_recon_diff_mint_log  | mamba_recon_feat_sharq_inspired |    4.0757 |    0      | mamba_recon_feat_sharq_inspired |
| mamba_recon_wrmsse         | mamba_recon_levelwise           |    0.6227 |    0.5335 | neither (p≥0.05)                |
| mamba_recon_wrmsse         | mamba_recon_projection_ols      |   -1.4981 |    0.1341 | neither (p≥0.05)                |
| mamba_recon_wrmsse         | mamba_recon_erm                 |   -2.923  |    0.0035 | mamba_recon_wrmsse              |
| mamba_recon_wrmsse         | mamba_recon_levelwise_wls       |    0.262  |    0.7934 | neither (p≥0.05)                |
| mamba_recon_wrmsse         | mamba_recon_sharq_inspired      |   -0.9536 |    0.3403 | neither (p≥0.05)                |
| mamba_recon_wrmsse         | mamba_recon_feat_wrmsse         |    2.3179 |    0.0205 | mamba_recon_feat_wrmsse         |
| mamba_recon_wrmsse         | mamba_recon_feat_levelwise      |    2.425  |    0.0153 | mamba_recon_feat_levelwise      |
| mamba_recon_wrmsse         | mamba_recon_feat_sharq_inspired |   -0.6067 |    0.5441 | neither (p≥0.05)                |
| mamba_recon_levelwise      | mamba_recon_projection_ols      |   -1.4173 |    0.1564 | neither (p≥0.05)                |
| mamba_recon_levelwise      | mamba_recon_erm                 |   -3.0491 |    0.0023 | mamba_recon_levelwise           |
| mamba_recon_levelwise      | mamba_recon_levelwise_wls       |   -0.6227 |    0.5335 | neither (p≥0.05)                |
| mamba_recon_levelwise      | mamba_recon_sharq_inspired      |   -1.322  |    0.1862 | neither (p≥0.05)                |
| mamba_recon_levelwise      | mamba_recon_feat_wrmsse         |    2.7143 |    0.0066 | mamba_recon_feat_wrmsse         |
| mamba_recon_levelwise      | mamba_recon_feat_levelwise      |    2.8692 |    0.0041 | mamba_recon_feat_levelwise      |
| mamba_recon_levelwise      | mamba_recon_feat_sharq_inspired |   -0.9272 |    0.3538 | neither (p≥0.05)                |
| mamba_recon_projection_ols | mamba_recon_erm                 |   -1.6801 |    0.0929 | neither (p≥0.05)                |
| mamba_recon_projection_ols | mamba_recon_levelwise_wls       |    1.4981 |    0.1341 | neither (p≥0.05)                |
| mamba_recon_projection_ols | mamba_recon_sharq_inspired      |    0.7303 |    0.4652 | neither (p≥0.05)                |
| mamba_recon_projection_ols | mamba_recon_feat_wrmsse         |    1.8025 |    0.0715 | neither (p≥0.05)                |
| mamba_recon_projection_ols | mamba_recon_feat_levelwise      |    1.8337 |    0.0667 | neither (p≥0.05)                |
| mamba_recon_projection_ols | mamba_recon_feat_sharq_inspired |    0.9151 |    0.3602 | neither (p≥0.05)                |
| mamba_recon_erm            | mamba_recon_levelwise_wls       |    2.923  |    0.0035 | mamba_recon_levelwise_wls       |
| mamba_recon_erm            | mamba_recon_sharq_inspired      |    3.3937 |    0.0007 | mamba_recon_sharq_inspired      |
| mamba_recon_erm            | mamba_recon_feat_wrmsse         |    3.5487 |    0.0004 | mamba_recon_feat_wrmsse         |
| mamba_recon_erm            | mamba_recon_feat_levelwise      |    3.5592 |    0.0004 | mamba_recon_feat_levelwise      |
| mamba_recon_erm            | mamba_recon_feat_sharq_inspired |    3.3021 |    0.001  | mamba_recon_feat_sharq_inspired |
| mamba_recon_levelwise_wls  | mamba_recon_sharq_inspired      |   -0.9536 |    0.3403 | neither (p≥0.05)                |
| mamba_recon_levelwise_wls  | mamba_recon_feat_wrmsse         |    2.3179 |    0.0205 | mamba_recon_feat_wrmsse         |
| mamba_recon_levelwise_wls  | mamba_recon_feat_levelwise      |    2.425  |    0.0153 | mamba_recon_feat_levelwise      |
| mamba_recon_levelwise_wls  | mamba_recon_feat_sharq_inspired |   -0.6067 |    0.5441 | neither (p≥0.05)                |
| mamba_recon_sharq_inspired | mamba_recon_feat_wrmsse         |    3.4868 |    0.0005 | mamba_recon_feat_wrmsse         |
| mamba_recon_sharq_inspired | mamba_recon_feat_levelwise      |    3.5661 |    0.0004 | mamba_recon_feat_levelwise      |
| mamba_recon_sharq_inspired | mamba_recon_feat_sharq_inspired |    1.1528 |    0.249  | neither (p≥0.05)                |
| mamba_recon_feat_wrmsse    | mamba_recon_feat_levelwise      |   -0.0072 |    0.9943 | neither (p≥0.05)                |
| mamba_recon_feat_wrmsse    | mamba_recon_feat_sharq_inspired |   -3.4139 |    0.0006 | mamba_recon_feat_wrmsse         |
| mamba_recon_feat_levelwise | mamba_recon_feat_sharq_inspired |   -3.5457 |    0.0004 | mamba_recon_feat_levelwise      |

## Notes

- WRMSSE = (1/12) Σ_l level-WRMSSE (official M5 formula).
- Stage-2 fine-tuning: 10 epochs, lr×0.1, AdamW.
- ERM: reconciliation matrix G (n_bottom×n_all) trained jointly; OLS-initialised.
- DM test: d = e₁²−e₂²; positive stat → model_1 higher loss → model_2 better.
