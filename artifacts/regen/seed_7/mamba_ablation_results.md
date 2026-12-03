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
| mamba_global                    |  1.31144 |      0.77362 |   1.54188 |   1.54188 |   1.54188 |   1.46939 |   1.39895 |   1.46939 |   1.39895 |   1.46939 |   1.39895 |    0.83554 |    0.83554 |    0.83554 |             |
| mamba_feat                      |  1.13291 |      0.76391 |   1.28374 |   1.28374 |   1.28374 |   1.23968 |   1.19303 |   1.23968 |   1.19303 |   1.23968 |   1.19303 |    0.81521 |    0.81521 |    0.81521 |             |
| mamba_recon_diff_mint_log       |  1.4866  |      0.77053 |   1.80796 |   1.80796 |   1.80796 |   1.70036 |   1.61893 |   1.70036 |   1.61893 |   1.70036 |   1.61893 |    0.81916 |    0.81916 |    0.81916 |             |
| mamba_recon_wrmsse              |  0.64454 |      0.75835 |   0.53838 |   0.53838 |   0.53838 |   0.59937 |   0.64636 |   0.59937 |   0.64636 |   0.59937 |   0.64636 |    0.79405 |    0.79405 |    0.79405 |             |
| mamba_recon_levelwise           |  0.68069 |      0.7593  |   0.59759 |   0.59759 |   0.59759 |   0.64708 |   0.68514 |   0.64708 |   0.68514 |   0.64708 |   0.68514 |    0.79293 |    0.79293 |    0.79293 |             |
| mamba_recon_projection_ols      |  0.66981 |      0.76176 |   0.57975 |   0.57975 |   0.57975 |   0.63159 |   0.67378 |   0.63159 |   0.67378 |   0.63159 |   0.67378 |    0.79412 |    0.79412 |    0.79412 |             |
| mamba_recon_erm                 |  1.72914 |      0.78089 |   2.14784 |   2.14784 |   2.14784 |   2.01498 |   1.9128  |   2.01498 |   1.9128  |   2.01498 |   1.9128  |    0.84094 |    0.84094 |    0.84094 |             |
| mamba_recon_levelwise_wls       |  0.64454 |      0.75835 |   0.53838 |   0.53838 |   0.53838 |   0.59937 |   0.64636 |   0.59937 |   0.64636 |   0.59937 |   0.64636 |    0.79405 |    0.79405 |    0.79405 |             |
| mamba_recon_sharq_inspired      |  1.0492  |      0.76024 |   1.17199 |   1.17199 |   1.17199 |   1.12656 |   1.10078 |   1.12656 |   1.10078 |   1.12656 |   1.10078 |    0.79746 |    0.79746 |    0.79746 |             |
| mamba_recon_feat_wrmsse         |  0.61233 |      0.75474 |   0.49311 |   0.49311 |   0.49311 |   0.56612 |   0.60213 |   0.56612 |   0.60213 |   0.56612 |   0.60213 |    0.78796 |    0.78796 |    0.78796 |             |
| mamba_recon_feat_levelwise      |  0.62037 |      0.75457 |   0.50994 |   0.50994 |   0.50994 |   0.57648 |   0.60882 |   0.57648 |   0.60882 |   0.57648 |   0.60882 |    0.78625 |    0.78625 |    0.78625 |             |
| mamba_recon_feat_sharq_inspired |  0.95268 |      0.75775 |   1.0364  |   1.0364  |   1.0364  |   1.00414 |   0.98209 |   1.00414 |   0.98209 |   1.00414 |   0.98209 |    0.78809 |    0.78809 |    0.78809 |             |

## Diebold-Mariano Pairwise Tests

| model_1                    | model_2                         |   DM_stat |   p_value | better                          |
|:---------------------------|:--------------------------------|----------:|----------:|:--------------------------------|
| mamba_global               | mamba_feat                      |    2.4863 |    0.0129 | mamba_feat                      |
| mamba_global               | mamba_recon_diff_mint_log       |    0.732  |    0.4642 | neither (p≥0.05)                |
| mamba_global               | mamba_recon_wrmsse              |    3.413  |    0.0006 | mamba_recon_wrmsse              |
| mamba_global               | mamba_recon_levelwise           |    3.3324 |    0.0009 | mamba_recon_levelwise           |
| mamba_global               | mamba_recon_projection_ols      |    3.9129 |    0.0001 | mamba_recon_projection_ols      |
| mamba_global               | mamba_recon_erm                 |   -0.5345 |    0.593  | neither (p≥0.05)                |
| mamba_global               | mamba_recon_levelwise_wls       |    3.413  |    0.0006 | mamba_recon_levelwise_wls       |
| mamba_global               | mamba_recon_sharq_inspired      |    2.5733 |    0.0101 | mamba_recon_sharq_inspired      |
| mamba_global               | mamba_recon_feat_wrmsse         |    3.2883 |    0.001  | mamba_recon_feat_wrmsse         |
| mamba_global               | mamba_recon_feat_levelwise      |    3.3712 |    0.0007 | mamba_recon_feat_levelwise      |
| mamba_global               | mamba_recon_feat_sharq_inspired |    3.1542 |    0.0016 | mamba_recon_feat_sharq_inspired |
| mamba_feat                 | mamba_recon_diff_mint_log       |   -3.6258 |    0.0003 | mamba_feat                      |
| mamba_feat                 | mamba_recon_wrmsse              |    0.6397 |    0.5224 | neither (p≥0.05)                |
| mamba_feat                 | mamba_recon_levelwise           |    0.8634 |    0.3879 | neither (p≥0.05)                |
| mamba_feat                 | mamba_recon_projection_ols      |   -0.5396 |    0.5895 | neither (p≥0.05)                |
| mamba_feat                 | mamba_recon_erm                 |   -3.6402 |    0.0003 | mamba_feat                      |
| mamba_feat                 | mamba_recon_levelwise_wls       |    0.6397 |    0.5224 | neither (p≥0.05)                |
| mamba_feat                 | mamba_recon_sharq_inspired      |   -1.17   |    0.242  | neither (p≥0.05)                |
| mamba_feat                 | mamba_recon_feat_wrmsse         |    3.8015 |    0.0001 | mamba_recon_feat_wrmsse         |
| mamba_feat                 | mamba_recon_feat_levelwise      |    3.4739 |    0.0005 | mamba_recon_feat_levelwise      |
| mamba_feat                 | mamba_recon_feat_sharq_inspired |    1.0278 |    0.304  | neither (p≥0.05)                |
| mamba_recon_diff_mint_log  | mamba_recon_wrmsse              |    3.0848 |    0.002  | mamba_recon_wrmsse              |
| mamba_recon_diff_mint_log  | mamba_recon_levelwise           |    3.161  |    0.0016 | mamba_recon_levelwise           |
| mamba_recon_diff_mint_log  | mamba_recon_projection_ols      |    1.5525 |    0.1205 | neither (p≥0.05)                |
| mamba_recon_diff_mint_log  | mamba_recon_erm                 |   -2.8162 |    0.0049 | mamba_recon_diff_mint_log       |
| mamba_recon_diff_mint_log  | mamba_recon_levelwise_wls       |    3.0848 |    0.002  | mamba_recon_levelwise_wls       |
| mamba_recon_diff_mint_log  | mamba_recon_sharq_inspired      |    4.1019 |    0      | mamba_recon_sharq_inspired      |
| mamba_recon_diff_mint_log  | mamba_recon_feat_wrmsse         |    4.1255 |    0      | mamba_recon_feat_wrmsse         |
| mamba_recon_diff_mint_log  | mamba_recon_feat_levelwise      |    4.1688 |    0      | mamba_recon_feat_levelwise      |
| mamba_recon_diff_mint_log  | mamba_recon_feat_sharq_inspired |    4.0442 |    0.0001 | mamba_recon_feat_sharq_inspired |
| mamba_recon_wrmsse         | mamba_recon_levelwise           |    1.5009 |    0.1334 | neither (p≥0.05)                |
| mamba_recon_wrmsse         | mamba_recon_projection_ols      |   -1.4683 |    0.142  | neither (p≥0.05)                |
| mamba_recon_wrmsse         | mamba_recon_erm                 |   -3.0675 |    0.0022 | mamba_recon_wrmsse              |
| mamba_recon_wrmsse         | mamba_recon_levelwise_wls       |   -0.98   |    0.3271 | neither (p≥0.05)                |
| mamba_recon_wrmsse         | mamba_recon_sharq_inspired      |   -1.532  |    0.1255 | neither (p≥0.05)                |
| mamba_recon_wrmsse         | mamba_recon_feat_wrmsse         |    2.3807 |    0.0173 | mamba_recon_feat_wrmsse         |
| mamba_recon_wrmsse         | mamba_recon_feat_levelwise      |    2.3948 |    0.0166 | mamba_recon_feat_levelwise      |
| mamba_recon_wrmsse         | mamba_recon_feat_sharq_inspired |    0.171  |    0.8642 | neither (p≥0.05)                |
| mamba_recon_levelwise      | mamba_recon_projection_ols      |   -1.502  |    0.1331 | neither (p≥0.05)                |
| mamba_recon_levelwise      | mamba_recon_erm                 |   -3.122  |    0.0018 | mamba_recon_levelwise           |
| mamba_recon_levelwise      | mamba_recon_levelwise_wls       |   -1.5009 |    0.1334 | neither (p≥0.05)                |
| mamba_recon_levelwise      | mamba_recon_sharq_inspired      |   -1.7838 |    0.0745 | neither (p≥0.05)                |
| mamba_recon_levelwise      | mamba_recon_feat_wrmsse         |    2.4326 |    0.015  | mamba_recon_feat_wrmsse         |
| mamba_recon_levelwise      | mamba_recon_feat_levelwise      |    2.4281 |    0.0152 | mamba_recon_feat_levelwise      |
| mamba_recon_levelwise      | mamba_recon_feat_sharq_inspired |   -0.0797 |    0.9364 | neither (p≥0.05)                |
| mamba_recon_projection_ols | mamba_recon_erm                 |   -2.0124 |    0.0442 | mamba_recon_projection_ols      |
| mamba_recon_projection_ols | mamba_recon_levelwise_wls       |    1.4683 |    0.142  | neither (p≥0.05)                |
| mamba_recon_projection_ols | mamba_recon_sharq_inspired      |    0.2466 |    0.8052 | neither (p≥0.05)                |
| mamba_recon_projection_ols | mamba_recon_feat_wrmsse         |    1.8994 |    0.0575 | neither (p≥0.05)                |
| mamba_recon_projection_ols | mamba_recon_feat_levelwise      |    1.9152 |    0.0555 | neither (p≥0.05)                |
| mamba_recon_projection_ols | mamba_recon_feat_sharq_inspired |    1.1461 |    0.2518 | neither (p≥0.05)                |
| mamba_recon_erm            | mamba_recon_levelwise_wls       |    3.0675 |    0.0022 | mamba_recon_levelwise_wls       |
| mamba_recon_erm            | mamba_recon_sharq_inspired      |    3.5896 |    0.0003 | mamba_recon_sharq_inspired      |
| mamba_recon_erm            | mamba_recon_feat_wrmsse         |    3.9009 |    0.0001 | mamba_recon_feat_wrmsse         |
| mamba_recon_erm            | mamba_recon_feat_levelwise      |    3.8849 |    0.0001 | mamba_recon_feat_levelwise      |
| mamba_recon_erm            | mamba_recon_feat_sharq_inspired |    3.6286 |    0.0003 | mamba_recon_feat_sharq_inspired |
| mamba_recon_levelwise_wls  | mamba_recon_sharq_inspired      |   -1.532  |    0.1255 | neither (p≥0.05)                |
| mamba_recon_levelwise_wls  | mamba_recon_feat_wrmsse         |    2.3807 |    0.0173 | mamba_recon_feat_wrmsse         |
| mamba_recon_levelwise_wls  | mamba_recon_feat_levelwise      |    2.3948 |    0.0166 | mamba_recon_feat_levelwise      |
| mamba_recon_levelwise_wls  | mamba_recon_feat_sharq_inspired |    0.171  |    0.8642 | neither (p≥0.05)                |
| mamba_recon_sharq_inspired | mamba_recon_feat_wrmsse         |    3.9042 |    0.0001 | mamba_recon_feat_wrmsse         |
| mamba_recon_sharq_inspired | mamba_recon_feat_levelwise      |    4.0022 |    0.0001 | mamba_recon_feat_levelwise      |
| mamba_recon_sharq_inspired | mamba_recon_feat_sharq_inspired |    3.0117 |    0.0026 | mamba_recon_feat_sharq_inspired |
| mamba_recon_feat_wrmsse    | mamba_recon_feat_levelwise      |   -1.2421 |    0.2142 | neither (p≥0.05)                |
| mamba_recon_feat_wrmsse    | mamba_recon_feat_sharq_inspired |   -2.8573 |    0.0043 | mamba_recon_feat_wrmsse         |
| mamba_recon_feat_levelwise | mamba_recon_feat_sharq_inspired |   -3.0992 |    0.0019 | mamba_recon_feat_levelwise      |

## Notes

- WRMSSE = (1/12) Σ_l level-WRMSSE (official M5 formula).
- Stage-2 fine-tuning: 10 epochs, lr×0.1, AdamW.
- ERM: reconciliation matrix G (n_bottom×n_all) trained jointly; OLS-initialised.
- DM test: d = e₁²−e₂²; positive stat → model_1 higher loss → model_2 better.
