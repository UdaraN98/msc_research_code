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
| mamba_global                    |  1.33119 |      0.77392 |   1.56837 |   1.56837 |   1.56837 |   1.49576 |   1.42275 |   1.49576 |   1.42275 |   1.49576 |   1.42275 |    0.83787 |    0.83787 |    0.83787 |             |
| mamba_feat                      |  1.11931 |      0.76504 |   1.26025 |   1.26025 |   1.26025 |   1.22249 |   1.18014 |   1.22249 |   1.18014 |   1.22249 |   1.18014 |    0.81433 |    0.81433 |    0.81433 |             |
| mamba_recon_diff_mint_log       |  1.48395 |      0.77141 |   1.80157 |   1.80157 |   1.80157 |   1.6969  |   1.6165  |   1.6969  |   1.6165  |   1.6969  |   1.6165  |    0.82084 |    0.82084 |    0.82084 |             |
| mamba_recon_wrmsse              |  0.63931 |      0.76012 |   0.52346 |   0.52346 |   0.52346 |   0.59133 |   0.64528 |   0.59133 |   0.64528 |   0.59133 |   0.64528 |    0.79717 |    0.79717 |    0.79717 |             |
| mamba_recon_levelwise           |  0.67516 |      0.76191 |   0.58541 |   0.58541 |   0.58541 |   0.6374  |   0.6819  |   0.6374  |   0.6819  |   0.6374  |   0.6819  |    0.79592 |    0.79592 |    0.79592 |             |
| mamba_recon_projection_ols      |  0.66654 |      0.76298 |   0.5703  |   0.5703  |   0.5703  |   0.62602 |   0.67336 |   0.62602 |   0.67336 |   0.62602 |   0.67336 |    0.79648 |    0.79648 |    0.79648 |             |
| mamba_recon_erm                 |  1.76958 |      0.78417 |   2.20361 |   2.20361 |   2.20361 |   2.06818 |   1.96256 |   2.06818 |   1.96256 |   2.06818 |   1.96256 |    0.84395 |    0.84395 |    0.84395 |             |
| mamba_recon_levelwise_wls       |  0.63931 |      0.76012 |   0.52346 |   0.52346 |   0.52346 |   0.59133 |   0.64528 |   0.59133 |   0.64528 |   0.59133 |   0.64528 |    0.79717 |    0.79717 |    0.79717 |             |
| mamba_recon_sharq_inspired      |  1.05417 |      0.7612  |   1.17629 |   1.17629 |   1.17629 |   1.1328  |   1.10819 |   1.1328  |   1.10819 |   1.1328  |   1.10819 |    0.79939 |    0.79939 |    0.79939 |             |
| mamba_recon_feat_wrmsse         |  0.62353 |      0.75505 |   0.52027 |   0.52027 |   0.52027 |   0.57937 |   0.60748 |   0.57937 |   0.60748 |   0.57937 |   0.60748 |    0.78701 |    0.78701 |    0.78701 |             |
| mamba_recon_feat_levelwise      |  0.63337 |      0.75528 |   0.53711 |   0.53711 |   0.53711 |   0.59232 |   0.61757 |   0.59232 |   0.61757 |   0.59232 |   0.61757 |    0.78648 |    0.78648 |    0.78648 |             |
| mamba_recon_feat_sharq_inspired |  0.98615 |      0.7587  |   1.08933 |   1.08933 |   1.08933 |   1.04989 |   1.01727 |   1.04989 |   1.01727 |   1.04989 |   1.01727 |    0.78811 |    0.78811 |    0.78811 |             |

## Diebold-Mariano Pairwise Tests

| model_1                    | model_2                         |   DM_stat |   p_value | better                          |
|:---------------------------|:--------------------------------|----------:|----------:|:--------------------------------|
| mamba_global               | mamba_feat                      |    3.8452 |    0.0001 | mamba_feat                      |
| mamba_global               | mamba_recon_diff_mint_log       |   -0.0838 |    0.9333 | neither (p≥0.05)                |
| mamba_global               | mamba_recon_wrmsse              |    4.1973 |    0      | mamba_recon_wrmsse              |
| mamba_global               | mamba_recon_levelwise           |    4.0067 |    0.0001 | mamba_recon_levelwise           |
| mamba_global               | mamba_recon_projection_ols      |    3.5983 |    0.0003 | mamba_recon_projection_ols      |
| mamba_global               | mamba_recon_erm                 |   -2.0593 |    0.0395 | mamba_global                    |
| mamba_global               | mamba_recon_levelwise_wls       |    4.1973 |    0      | mamba_recon_levelwise_wls       |
| mamba_global               | mamba_recon_sharq_inspired      |    3.7869 |    0.0002 | mamba_recon_sharq_inspired      |
| mamba_global               | mamba_recon_feat_wrmsse         |    4.5229 |    0      | mamba_recon_feat_wrmsse         |
| mamba_global               | mamba_recon_feat_levelwise      |    4.5213 |    0      | mamba_recon_feat_levelwise      |
| mamba_global               | mamba_recon_feat_sharq_inspired |    3.9407 |    0.0001 | mamba_recon_feat_sharq_inspired |
| mamba_feat                 | mamba_recon_diff_mint_log       |   -3.5802 |    0.0003 | mamba_feat                      |
| mamba_feat                 | mamba_recon_wrmsse              |    0.4199 |    0.6745 | neither (p≥0.05)                |
| mamba_feat                 | mamba_recon_levelwise           |    0.0744 |    0.9407 | neither (p≥0.05)                |
| mamba_feat                 | mamba_recon_projection_ols      |   -0.362  |    0.7173 | neither (p≥0.05)                |
| mamba_feat                 | mamba_recon_erm                 |   -3.6409 |    0.0003 | mamba_feat                      |
| mamba_feat                 | mamba_recon_levelwise_wls       |    0.4199 |    0.6745 | neither (p≥0.05)                |
| mamba_feat                 | mamba_recon_sharq_inspired      |   -1.4781 |    0.1394 | neither (p≥0.05)                |
| mamba_feat                 | mamba_recon_feat_wrmsse         |    3.4724 |    0.0005 | mamba_recon_feat_wrmsse         |
| mamba_feat                 | mamba_recon_feat_levelwise      |    3.2845 |    0.001  | mamba_recon_feat_levelwise      |
| mamba_feat                 | mamba_recon_feat_sharq_inspired |    0.2846 |    0.7759 | neither (p≥0.05)                |
| mamba_recon_diff_mint_log  | mamba_recon_wrmsse              |    3.2076 |    0.0013 | mamba_recon_wrmsse              |
| mamba_recon_diff_mint_log  | mamba_recon_levelwise           |    2.9964 |    0.0027 | mamba_recon_levelwise           |
| mamba_recon_diff_mint_log  | mamba_recon_projection_ols      |    2.5464 |    0.0109 | mamba_recon_projection_ols      |
| mamba_recon_diff_mint_log  | mamba_recon_erm                 |   -3.197  |    0.0014 | mamba_recon_diff_mint_log       |
| mamba_recon_diff_mint_log  | mamba_recon_levelwise_wls       |    3.2076 |    0.0013 | mamba_recon_levelwise_wls       |
| mamba_recon_diff_mint_log  | mamba_recon_sharq_inspired      |    4.2113 |    0      | mamba_recon_sharq_inspired      |
| mamba_recon_diff_mint_log  | mamba_recon_feat_wrmsse         |    4.1316 |    0      | mamba_recon_feat_wrmsse         |
| mamba_recon_diff_mint_log  | mamba_recon_feat_levelwise      |    4.1281 |    0      | mamba_recon_feat_levelwise      |
| mamba_recon_diff_mint_log  | mamba_recon_feat_sharq_inspired |    4.0129 |    0.0001 | mamba_recon_feat_sharq_inspired |
| mamba_recon_wrmsse         | mamba_recon_levelwise           |   -1.2254 |    0.2204 | neither (p≥0.05)                |
| mamba_recon_wrmsse         | mamba_recon_projection_ols      |   -1.589  |    0.1121 | neither (p≥0.05)                |
| mamba_recon_wrmsse         | mamba_recon_erm                 |   -3.2905 |    0.001  | mamba_recon_wrmsse              |
| mamba_recon_wrmsse         | mamba_recon_levelwise_wls       |    0.1016 |    0.9191 | neither (p≥0.05)                |
| mamba_recon_wrmsse         | mamba_recon_sharq_inspired      |   -1.6312 |    0.1029 | neither (p≥0.05)                |
| mamba_recon_wrmsse         | mamba_recon_feat_wrmsse         |    3.592  |    0.0003 | mamba_recon_feat_wrmsse         |
| mamba_recon_wrmsse         | mamba_recon_feat_levelwise      |    3.4819 |    0.0005 | mamba_recon_feat_levelwise      |
| mamba_recon_wrmsse         | mamba_recon_feat_sharq_inspired |   -0.1756 |    0.8606 | neither (p≥0.05)                |
| mamba_recon_levelwise      | mamba_recon_projection_ols      |   -1.7566 |    0.079  | neither (p≥0.05)                |
| mamba_recon_levelwise      | mamba_recon_erm                 |   -3.1512 |    0.0016 | mamba_recon_levelwise           |
| mamba_recon_levelwise      | mamba_recon_levelwise_wls       |    1.2254 |    0.2204 | neither (p≥0.05)                |
| mamba_recon_levelwise      | mamba_recon_sharq_inspired      |   -1.1768 |    0.2393 | neither (p≥0.05)                |
| mamba_recon_levelwise      | mamba_recon_feat_wrmsse         |    3.2609 |    0.0011 | mamba_recon_feat_wrmsse         |
| mamba_recon_levelwise      | mamba_recon_feat_levelwise      |    3.2074 |    0.0013 | mamba_recon_feat_levelwise      |
| mamba_recon_levelwise      | mamba_recon_feat_sharq_inspired |    0.1912 |    0.8483 | neither (p≥0.05)                |
| mamba_recon_projection_ols | mamba_recon_erm                 |   -2.8901 |    0.0039 | mamba_recon_projection_ols      |
| mamba_recon_projection_ols | mamba_recon_levelwise_wls       |    1.589  |    0.1121 | neither (p≥0.05)                |
| mamba_recon_projection_ols | mamba_recon_sharq_inspired      |   -0.4712 |    0.6375 | neither (p≥0.05)                |
| mamba_recon_projection_ols | mamba_recon_feat_wrmsse         |    2.8904 |    0.0038 | mamba_recon_feat_wrmsse         |
| mamba_recon_projection_ols | mamba_recon_feat_levelwise      |    2.8531 |    0.0043 | mamba_recon_feat_levelwise      |
| mamba_recon_projection_ols | mamba_recon_feat_sharq_inspired |    0.7037 |    0.4816 | neither (p≥0.05)                |
| mamba_recon_erm            | mamba_recon_levelwise_wls       |    3.2905 |    0.001  | mamba_recon_levelwise_wls       |
| mamba_recon_erm            | mamba_recon_sharq_inspired      |    3.7752 |    0.0002 | mamba_recon_sharq_inspired      |
| mamba_recon_erm            | mamba_recon_feat_wrmsse         |    3.891  |    0.0001 | mamba_recon_feat_wrmsse         |
| mamba_recon_erm            | mamba_recon_feat_levelwise      |    3.8852 |    0.0001 | mamba_recon_feat_levelwise      |
| mamba_recon_erm            | mamba_recon_feat_sharq_inspired |    3.712  |    0.0002 | mamba_recon_feat_sharq_inspired |
| mamba_recon_levelwise_wls  | mamba_recon_sharq_inspired      |   -1.6312 |    0.1029 | neither (p≥0.05)                |
| mamba_recon_levelwise_wls  | mamba_recon_feat_wrmsse         |    3.592  |    0.0003 | mamba_recon_feat_wrmsse         |
| mamba_recon_levelwise_wls  | mamba_recon_feat_levelwise      |    3.4819 |    0.0005 | mamba_recon_feat_levelwise      |
| mamba_recon_levelwise_wls  | mamba_recon_feat_sharq_inspired |   -0.1756 |    0.8606 | neither (p≥0.05)                |
| mamba_recon_sharq_inspired | mamba_recon_feat_wrmsse         |    3.9429 |    0.0001 | mamba_recon_feat_wrmsse         |
| mamba_recon_sharq_inspired | mamba_recon_feat_levelwise      |    3.9184 |    0.0001 | mamba_recon_feat_levelwise      |
| mamba_recon_sharq_inspired | mamba_recon_feat_sharq_inspired |    2.4518 |    0.0142 | mamba_recon_feat_sharq_inspired |
| mamba_recon_feat_wrmsse    | mamba_recon_feat_levelwise      |   -1.7388 |    0.0821 | neither (p≥0.05)                |
| mamba_recon_feat_wrmsse    | mamba_recon_feat_sharq_inspired |   -3.4377 |    0.0006 | mamba_recon_feat_wrmsse         |
| mamba_recon_feat_levelwise | mamba_recon_feat_sharq_inspired |   -3.4458 |    0.0006 | mamba_recon_feat_levelwise      |

## Notes

- WRMSSE = (1/12) Σ_l level-WRMSSE (official M5 formula).
- Stage-2 fine-tuning: 10 epochs, lr×0.1, AdamW.
- ERM: reconciliation matrix G (n_bottom×n_all) trained jointly; OLS-initialised.
- DM test: d = e₁²−e₂²; positive stat → model_1 higher loss → model_2 better.
