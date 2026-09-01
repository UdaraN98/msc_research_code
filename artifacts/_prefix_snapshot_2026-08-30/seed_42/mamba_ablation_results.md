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
| mamba_recon_learned_mint | Stage 2 learned-weight MinTrace projection (Exp F1, level-tied W) |
| mamba_recon_learned_mint_hier_film | mamba_recon_learned_mint_hier_film |
| mamba_recon_learned_mint_node | Stage 2 learned-weight MinTrace projection (Exp F1b, per-node W) |
| mamba_recon_learned_mint_treescan | mamba_recon_learned_mint_treescan |

**Stage-1 base** for `mamba_recon_*` = `mamba_global` pretrained weights.  
**Stage-1 base** for `mamba_recon_feat_*` = `mamba_feat` pretrained weights.  
**Safe features** = SSM_SAFE_FEATURE_COLS (22: lags, rolling, price, release).  
No post-hoc reconciliation applied at inference for any variant.

## Per-Level WRMSSE (official M5 formula)

| model                              |   wrmsse |   mean_rmsse |   Level_1 |   Level_2 |   Level_3 |   Level_4 |   Level_5 |   Level_6 |   Level_7 |   Level_8 |   Level_9 |   Level_10 |   Level_11 |   Level_12 | runtime_s   |
|:-----------------------------------|---------:|-------------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|-----------:|-----------:|-----------:|:------------|
| mamba_global                       |  1.28212 |      0.77179 |   1.49817 |   1.49817 |   1.49817 |   1.43328 |   1.36645 |   1.43328 |   1.36645 |   1.43328 |   1.36645 |    0.83058 |    0.83058 |    0.83058 |             |
| mamba_feat                         |  1.19036 |      0.76733 |   1.36175 |   1.36175 |   1.36175 |   1.31526 |   1.26071 |   1.31526 |   1.26071 |   1.31526 |   1.26071 |    0.8237  |    0.8237  |    0.8237  |             |
| mamba_recon_diff_mint_log          |  1.33549 |      0.7656  |   1.58075 |   1.58075 |   1.58075 |   1.50256 |   1.43655 |   1.50256 |   1.43655 |   1.50256 |   1.43655 |    0.82209 |    0.82209 |    0.82209 |             |
| mamba_recon_wrmsse                 |  0.9038  |      0.75842 |   0.94246 |   0.94246 |   0.94246 |   0.93872 |   0.92651 |   0.93872 |   0.92651 |   0.93872 |   0.92651 |    0.80749 |    0.80749 |    0.80749 |             |
| mamba_recon_levelwise              |  0.90385 |      0.75766 |   0.94397 |   0.94397 |   0.94397 |   0.93948 |   0.92571 |   0.93948 |   0.92571 |   0.93948 |   0.92571 |    0.80624 |    0.80624 |    0.80624 |             |
| mamba_recon_projection_ols         |  0.90099 |      0.75834 |   0.93881 |   0.93881 |   0.93881 |   0.93561 |   0.92297 |   0.93561 |   0.92297 |   0.93561 |   0.92297 |    0.80658 |    0.80658 |    0.80658 |             |
| mamba_recon_erm                    |  1.11873 |      0.76369 |   1.2622  |   1.2622  |   1.2622  |   1.21867 |   1.17494 |   1.21867 |   1.17494 |   1.21867 |   1.17494 |    0.81912 |    0.81912 |    0.81912 |             |
| mamba_recon_levelwise_wls          |  1.16415 |      0.76849 |   1.32597 |   1.32597 |   1.32597 |   1.27932 |   1.22686 |   1.27932 |   1.22686 |   1.27932 |   1.22686 |    0.82443 |    0.82443 |    0.82443 |             |
| mamba_recon_sharq_inspired         |  0.97203 |      0.75811 |   1.046   |   1.046   |   1.046   |   1.0277  |   1.00481 |   1.0277  |   1.00481 |   1.0277  |   1.00481 |    0.8096  |    0.8096  |    0.8096  |             |
| mamba_recon_feat_wrmsse            |  1.11262 |      0.75891 |   1.26672 |   1.26672 |   1.26672 |   1.2126  |   1.16276 |   1.2126  |   1.16276 |   1.2126  |   1.16276 |    0.8084  |    0.8084  |    0.8084  |             |
| mamba_recon_feat_levelwise         |  1.08664 |      0.75853 |   1.22783 |   1.22783 |   1.22783 |   1.17896 |   1.13212 |   1.17896 |   1.13212 |   1.17896 |   1.13212 |    0.80763 |    0.80763 |    0.80763 |             |
| mamba_recon_feat_sharq_inspired    |  1.19812 |      0.76062 |   1.39345 |   1.39345 |   1.39345 |   1.32438 |   1.2635  |   1.32438 |   1.2635  |   1.32438 |   1.2635  |    0.81116 |    0.81116 |    0.81116 |             |
| mamba_recon_learned_mint           |  0.90945 |      0.75758 |   0.95185 |   0.95185 |   0.95185 |   0.94571 |   0.93303 |   0.94571 |   0.93303 |   0.94571 |   0.93303 |    0.80722 |    0.80722 |    0.80722 |             |
| mamba_recon_learned_mint_hier_film |  0.85105 |      0.7555  |   0.86587 |   0.86587 |   0.86587 |   0.87045 |   0.86536 |   0.87045 |   0.86536 |   0.87045 |   0.86536 |    0.8025  |    0.8025  |    0.8025  |             |
| mamba_recon_learned_mint_node      |  0.90945 |      0.75758 |   0.95185 |   0.95185 |   0.95185 |   0.94571 |   0.93303 |   0.94571 |   0.93303 |   0.94571 |   0.93303 |    0.80722 |    0.80722 |    0.80722 |             |
| mamba_recon_learned_mint_treescan  |  0.85104 |      0.7555  |   0.86587 |   0.86587 |   0.86587 |   0.87044 |   0.86536 |   0.87044 |   0.86536 |   0.87044 |   0.86536 |    0.8025  |    0.8025  |    0.8025  |             |

## Diebold-Mariano Pairwise Tests

| model_1                            | model_2                            |   DM_stat |   p_value | better                             |
|:-----------------------------------|:-----------------------------------|----------:|----------:|:-----------------------------------|
| mamba_global                       | mamba_feat                         |    1.7352 |    0.0827 | neither (p≥0.05)                   |
| mamba_global                       | mamba_recon_diff_mint_log          |    1.0571 |    0.2905 | neither (p≥0.05)                   |
| mamba_global                       | mamba_recon_wrmsse                 |    3.6331 |    0.0003 | mamba_recon_wrmsse                 |
| mamba_global                       | mamba_recon_levelwise              |    3.7953 |    0.0001 | mamba_recon_levelwise              |
| mamba_global                       | mamba_recon_projection_ols         |    3.9145 |    0.0001 | mamba_recon_projection_ols         |
| mamba_global                       | mamba_recon_erm                    |    3.2705 |    0.0011 | mamba_recon_erm                    |
| mamba_global                       | mamba_recon_levelwise_wls          |    2.8101 |    0.005  | mamba_recon_levelwise_wls          |
| mamba_global                       | mamba_recon_sharq_inspired         |    3.1538 |    0.0016 | mamba_recon_sharq_inspired         |
| mamba_global                       | mamba_recon_feat_wrmsse            |    1.9036 |    0.057  | neither (p≥0.05)                   |
| mamba_global                       | mamba_recon_feat_levelwise         |    2.0667 |    0.0388 | mamba_recon_feat_levelwise         |
| mamba_global                       | mamba_recon_feat_sharq_inspired    |    1.1844 |    0.2363 | neither (p≥0.05)                   |
| mamba_global                       | mamba_recon_learned_mint           |    3.3869 |    0.0007 | mamba_recon_learned_mint           |
| mamba_global                       | mamba_recon_learned_mint_hier_film |    3.5285 |    0.0004 | mamba_recon_learned_mint_hier_film |
| mamba_global                       | mamba_recon_learned_mint_node      |    3.3869 |    0.0007 | mamba_recon_learned_mint_node      |
| mamba_global                       | mamba_recon_learned_mint_treescan  |    3.5286 |    0.0004 | mamba_recon_learned_mint_treescan  |
| mamba_feat                         | mamba_recon_diff_mint_log          |   -2.0523 |    0.0401 | mamba_feat                         |
| mamba_feat                         | mamba_recon_wrmsse                 |    1.848  |    0.0646 | neither (p≥0.05)                   |
| mamba_feat                         | mamba_recon_levelwise              |    2.0312 |    0.0422 | mamba_recon_levelwise              |
| mamba_feat                         | mamba_recon_projection_ols         |    1.5954 |    0.1106 | neither (p≥0.05)                   |
| mamba_feat                         | mamba_recon_erm                    |   -0.0435 |    0.9653 | neither (p≥0.05)                   |
| mamba_feat                         | mamba_recon_levelwise_wls          |   -0.8674 |    0.3857 | neither (p≥0.05)                   |
| mamba_feat                         | mamba_recon_sharq_inspired         |    2.6556 |    0.0079 | mamba_recon_sharq_inspired         |
| mamba_feat                         | mamba_recon_feat_wrmsse            |    1.292  |    0.1964 | neither (p≥0.05)                   |
| mamba_feat                         | mamba_recon_feat_levelwise         |    1.8034 |    0.0713 | neither (p≥0.05)                   |
| mamba_feat                         | mamba_recon_feat_sharq_inspired    |   -0.4815 |    0.6302 | neither (p≥0.05)                   |
| mamba_feat                         | mamba_recon_learned_mint           |    2.3536 |    0.0186 | mamba_recon_learned_mint           |
| mamba_feat                         | mamba_recon_learned_mint_hier_film |    2.914  |    0.0036 | mamba_recon_learned_mint_hier_film |
| mamba_feat                         | mamba_recon_learned_mint_node      |    2.3536 |    0.0186 | mamba_recon_learned_mint_node      |
| mamba_feat                         | mamba_recon_learned_mint_treescan  |    2.914  |    0.0036 | mamba_recon_learned_mint_treescan  |
| mamba_recon_diff_mint_log          | mamba_recon_wrmsse                 |    2.492  |    0.0127 | mamba_recon_wrmsse                 |
| mamba_recon_diff_mint_log          | mamba_recon_levelwise              |    2.6812 |    0.0073 | mamba_recon_levelwise              |
| mamba_recon_diff_mint_log          | mamba_recon_projection_ols         |    2.2039 |    0.0275 | mamba_recon_projection_ols         |
| mamba_recon_diff_mint_log          | mamba_recon_erm                    |    0.8447 |    0.3983 | neither (p≥0.05)                   |
| mamba_recon_diff_mint_log          | mamba_recon_levelwise_wls          |   -0.2896 |    0.7721 | neither (p≥0.05)                   |
| mamba_recon_diff_mint_log          | mamba_recon_sharq_inspired         |    3.5412 |    0.0004 | mamba_recon_sharq_inspired         |
| mamba_recon_diff_mint_log          | mamba_recon_feat_wrmsse            |    2.6459 |    0.0081 | mamba_recon_feat_wrmsse            |
| mamba_recon_diff_mint_log          | mamba_recon_feat_levelwise         |    3.0426 |    0.0023 | mamba_recon_feat_levelwise         |
| mamba_recon_diff_mint_log          | mamba_recon_feat_sharq_inspired    |    0.6626 |    0.5076 | neither (p≥0.05)                   |
| mamba_recon_diff_mint_log          | mamba_recon_learned_mint           |    3.0602 |    0.0022 | mamba_recon_learned_mint           |
| mamba_recon_diff_mint_log          | mamba_recon_learned_mint_hier_film |    3.5578 |    0.0004 | mamba_recon_learned_mint_hier_film |
| mamba_recon_diff_mint_log          | mamba_recon_learned_mint_node      |    3.0602 |    0.0022 | mamba_recon_learned_mint_node      |
| mamba_recon_diff_mint_log          | mamba_recon_learned_mint_treescan  |    3.5579 |    0.0004 | mamba_recon_learned_mint_treescan  |
| mamba_recon_wrmsse                 | mamba_recon_levelwise              |    2.3121 |    0.0208 | mamba_recon_levelwise              |
| mamba_recon_wrmsse                 | mamba_recon_projection_ols         |   -0.9575 |    0.3383 | neither (p≥0.05)                   |
| mamba_recon_wrmsse                 | mamba_recon_erm                    |   -3.717  |    0.0002 | mamba_recon_wrmsse                 |
| mamba_recon_wrmsse                 | mamba_recon_levelwise_wls          |   -3.1003 |    0.0019 | mamba_recon_wrmsse                 |
| mamba_recon_wrmsse                 | mamba_recon_sharq_inspired         |    0.3279 |    0.743  | neither (p≥0.05)                   |
| mamba_recon_wrmsse                 | mamba_recon_feat_wrmsse            |   -1.0066 |    0.3141 | neither (p≥0.05)                   |
| mamba_recon_wrmsse                 | mamba_recon_feat_levelwise         |   -0.8812 |    0.3782 | neither (p≥0.05)                   |
| mamba_recon_wrmsse                 | mamba_recon_feat_sharq_inspired    |   -1.3978 |    0.1622 | neither (p≥0.05)                   |
| mamba_recon_wrmsse                 | mamba_recon_learned_mint           |    1.3379 |    0.1809 | neither (p≥0.05)                   |
| mamba_recon_wrmsse                 | mamba_recon_learned_mint_hier_film |    2.5691 |    0.0102 | mamba_recon_learned_mint_hier_film |
| mamba_recon_wrmsse                 | mamba_recon_learned_mint_node      |    1.3379 |    0.1809 | neither (p≥0.05)                   |
| mamba_recon_wrmsse                 | mamba_recon_learned_mint_treescan  |    2.5691 |    0.0102 | mamba_recon_learned_mint_treescan  |
| mamba_recon_levelwise              | mamba_recon_projection_ols         |   -1.6349 |    0.1021 | neither (p≥0.05)                   |
| mamba_recon_levelwise              | mamba_recon_erm                    |   -4.0694 |    0      | mamba_recon_levelwise              |
| mamba_recon_levelwise              | mamba_recon_levelwise_wls          |   -3.2501 |    0.0012 | mamba_recon_levelwise              |
| mamba_recon_levelwise              | mamba_recon_sharq_inspired         |    0.0497 |    0.9604 | neither (p≥0.05)                   |
| mamba_recon_levelwise              | mamba_recon_feat_wrmsse            |   -1.129  |    0.2589 | neither (p≥0.05)                   |
| mamba_recon_levelwise              | mamba_recon_feat_levelwise         |   -1.0036 |    0.3156 | neither (p≥0.05)                   |
| mamba_recon_levelwise              | mamba_recon_feat_sharq_inspired    |   -1.507  |    0.1318 | neither (p≥0.05)                   |
| mamba_recon_levelwise              | mamba_recon_learned_mint           |    0.8588 |    0.3904 | neither (p≥0.05)                   |
| mamba_recon_levelwise              | mamba_recon_learned_mint_hier_film |    2.3323 |    0.0197 | mamba_recon_learned_mint_hier_film |
| mamba_recon_levelwise              | mamba_recon_learned_mint_node      |    0.8588 |    0.3904 | neither (p≥0.05)                   |
| mamba_recon_levelwise              | mamba_recon_learned_mint_treescan  |    2.3323 |    0.0197 | mamba_recon_learned_mint_treescan  |
| mamba_recon_projection_ols         | mamba_recon_erm                    |   -3.8922 |    0.0001 | mamba_recon_projection_ols         |
| mamba_recon_projection_ols         | mamba_recon_levelwise_wls          |   -3.4533 |    0.0006 | mamba_recon_projection_ols         |
| mamba_recon_projection_ols         | mamba_recon_sharq_inspired         |    0.5177 |    0.6047 | neither (p≥0.05)                   |
| mamba_recon_projection_ols         | mamba_recon_feat_wrmsse            |   -0.8514 |    0.3946 | neither (p≥0.05)                   |
| mamba_recon_projection_ols         | mamba_recon_feat_levelwise         |   -0.727  |    0.4672 | neither (p≥0.05)                   |
| mamba_recon_projection_ols         | mamba_recon_feat_sharq_inspired    |   -1.2651 |    0.2058 | neither (p≥0.05)                   |
| mamba_recon_projection_ols         | mamba_recon_learned_mint           |    1.1964 |    0.2315 | neither (p≥0.05)                   |
| mamba_recon_projection_ols         | mamba_recon_learned_mint_hier_film |    2.1493 |    0.0316 | mamba_recon_learned_mint_hier_film |
| mamba_recon_projection_ols         | mamba_recon_learned_mint_node      |    1.1964 |    0.2315 | neither (p≥0.05)                   |
| mamba_recon_projection_ols         | mamba_recon_learned_mint_treescan  |    2.1494 |    0.0316 | mamba_recon_learned_mint_treescan  |
| mamba_recon_erm                    | mamba_recon_levelwise_wls          |   -1.7857 |    0.0741 | neither (p≥0.05)                   |
| mamba_recon_erm                    | mamba_recon_sharq_inspired         |    2.9564 |    0.0031 | mamba_recon_sharq_inspired         |
| mamba_recon_erm                    | mamba_recon_feat_wrmsse            |    0.5389 |    0.59   | neither (p≥0.05)                   |
| mamba_recon_erm                    | mamba_recon_feat_levelwise         |    0.7295 |    0.4657 | neither (p≥0.05)                   |
| mamba_recon_erm                    | mamba_recon_feat_sharq_inspired    |   -0.2175 |    0.8278 | neither (p≥0.05)                   |
| mamba_recon_erm                    | mamba_recon_learned_mint           |    3.3958 |    0.0007 | mamba_recon_learned_mint           |
| mamba_recon_erm                    | mamba_recon_learned_mint_hier_film |    3.5854 |    0.0003 | mamba_recon_learned_mint_hier_film |
| mamba_recon_erm                    | mamba_recon_learned_mint_node      |    3.3958 |    0.0007 | mamba_recon_learned_mint_node      |
| mamba_recon_erm                    | mamba_recon_learned_mint_treescan  |    3.5854 |    0.0003 | mamba_recon_learned_mint_treescan  |
| mamba_recon_levelwise_wls          | mamba_recon_sharq_inspired         |    2.4787 |    0.0132 | mamba_recon_sharq_inspired         |
| mamba_recon_levelwise_wls          | mamba_recon_feat_wrmsse            |    1.0979 |    0.2722 | neither (p≥0.05)                   |
| mamba_recon_levelwise_wls          | mamba_recon_feat_levelwise         |    1.2363 |    0.2163 | neither (p≥0.05)                   |
| mamba_recon_levelwise_wls          | mamba_recon_feat_sharq_inspired    |    0.4984 |    0.6182 | neither (p≥0.05)                   |
| mamba_recon_levelwise_wls          | mamba_recon_learned_mint           |    2.8224 |    0.0048 | mamba_recon_learned_mint           |
| mamba_recon_levelwise_wls          | mamba_recon_learned_mint_hier_film |    3.042  |    0.0024 | mamba_recon_learned_mint_hier_film |
| mamba_recon_levelwise_wls          | mamba_recon_learned_mint_node      |    2.8224 |    0.0048 | mamba_recon_learned_mint_node      |
| mamba_recon_levelwise_wls          | mamba_recon_learned_mint_treescan  |    3.042  |    0.0024 | mamba_recon_learned_mint_treescan  |
| mamba_recon_sharq_inspired         | mamba_recon_feat_wrmsse            |   -1.3848 |    0.1661 | neither (p≥0.05)                   |
| mamba_recon_sharq_inspired         | mamba_recon_feat_levelwise         |   -1.237  |    0.2161 | neither (p≥0.05)                   |
| mamba_recon_sharq_inspired         | mamba_recon_feat_sharq_inspired    |   -1.7591 |    0.0786 | neither (p≥0.05)                   |
| mamba_recon_sharq_inspired         | mamba_recon_learned_mint           |    0.7778 |    0.4367 | neither (p≥0.05)                   |
| mamba_recon_sharq_inspired         | mamba_recon_learned_mint_hier_film |    3.214  |    0.0013 | mamba_recon_learned_mint_hier_film |
| mamba_recon_sharq_inspired         | mamba_recon_learned_mint_node      |    0.7778 |    0.4367 | neither (p≥0.05)                   |
| mamba_recon_sharq_inspired         | mamba_recon_learned_mint_treescan  |    3.214  |    0.0013 | mamba_recon_learned_mint_treescan  |
| mamba_recon_feat_wrmsse            | mamba_recon_feat_levelwise         |    4.1256 |    0      | mamba_recon_feat_levelwise         |
| mamba_recon_feat_wrmsse            | mamba_recon_feat_sharq_inspired    |   -2.9985 |    0.0027 | mamba_recon_feat_wrmsse            |
| mamba_recon_feat_wrmsse            | mamba_recon_learned_mint           |    1.3375 |    0.1811 | neither (p≥0.05)                   |
| mamba_recon_feat_wrmsse            | mamba_recon_learned_mint_hier_film |    1.8384 |    0.066  | neither (p≥0.05)                   |
| mamba_recon_feat_wrmsse            | mamba_recon_learned_mint_node      |    1.3375 |    0.1811 | neither (p≥0.05)                   |
| mamba_recon_feat_wrmsse            | mamba_recon_learned_mint_treescan  |    1.8384 |    0.066  | neither (p≥0.05)                   |
| mamba_recon_feat_levelwise         | mamba_recon_feat_sharq_inspired    |   -3.2872 |    0.001  | mamba_recon_feat_levelwise         |
| mamba_recon_feat_levelwise         | mamba_recon_learned_mint           |    1.2125 |    0.2253 | neither (p≥0.05)                   |
| mamba_recon_feat_levelwise         | mamba_recon_learned_mint_hier_film |    1.7304 |    0.0836 | neither (p≥0.05)                   |
| mamba_recon_feat_levelwise         | mamba_recon_learned_mint_node      |    1.2125 |    0.2253 | neither (p≥0.05)                   |
| mamba_recon_feat_levelwise         | mamba_recon_learned_mint_treescan  |    1.7304 |    0.0836 | neither (p≥0.05)                   |
| mamba_recon_feat_sharq_inspired    | mamba_recon_learned_mint           |    1.6761 |    0.0937 | neither (p≥0.05)                   |
| mamba_recon_feat_sharq_inspired    | mamba_recon_learned_mint_hier_film |    2.0695 |    0.0385 | mamba_recon_learned_mint_hier_film |
| mamba_recon_feat_sharq_inspired    | mamba_recon_learned_mint_node      |    1.6761 |    0.0937 | neither (p≥0.05)                   |
| mamba_recon_feat_sharq_inspired    | mamba_recon_learned_mint_treescan  |    2.0695 |    0.0385 | mamba_recon_learned_mint_treescan  |
| mamba_recon_learned_mint           | mamba_recon_learned_mint_hier_film |    3.7655 |    0.0002 | mamba_recon_learned_mint_hier_film |
| mamba_recon_learned_mint           | mamba_recon_learned_mint_node      |   -0.7276 |    0.4669 | neither (p≥0.05)                   |
| mamba_recon_learned_mint           | mamba_recon_learned_mint_treescan  |    3.7657 |    0.0002 | mamba_recon_learned_mint_treescan  |
| mamba_recon_learned_mint_hier_film | mamba_recon_learned_mint_node      |   -3.7655 |    0.0002 | mamba_recon_learned_mint_hier_film |
| mamba_recon_learned_mint_hier_film | mamba_recon_learned_mint_treescan  |    0.9878 |    0.3232 | neither (p≥0.05)                   |
| mamba_recon_learned_mint_node      | mamba_recon_learned_mint_treescan  |    3.7657 |    0.0002 | mamba_recon_learned_mint_treescan  |

## Notes

- WRMSSE = (1/12) Σ_l level-WRMSSE (official M5 formula).
- Stage-2 fine-tuning: 10 epochs, lr×0.1, AdamW.
- ERM: reconciliation matrix G (n_bottom×n_all) trained jointly; OLS-initialised.
- DM test: d = e₁²−e₂²; positive stat → model_1 higher loss → model_2 better.
