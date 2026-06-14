# Multi-Seed DM Test Summary

frac_sig = fraction of seeds where p < 0.05  |  consensus = winner if all seeds agree
sub_add_flag = sub-additivity claim pair (see Discussion §10.4)

| model_1 | model_2 | n_seeds | n_sig | frac_sig | mean DM | std DM | consensus | sub_add? |
|:--------|:--------|--------:|------:|---------:|--------:|-------:|:----------|:---------|
| mamba_recon_levelwise | mamba_recon_feat_levelwise | 3 | 1 | 0.33 | -1.2523 | 2.2244 | mixed | ✓ |
| mamba_recon_levelwise | mamba_recon_feat_sharq_inspired | 3 | 1 | 0.33 | -1.6332 | 1.7871 | mixed | ✓ |
| mamba_recon_levelwise | mamba_recon_feat_wrmsse | 3 | 1 | 0.33 | -1.1190 | 1.8595 | mixed | ✓ |
| mamba_recon_projection_ols | mamba_recon_feat_levelwise | 3 | 1 | 0.33 | -0.8992 | 1.9529 | mixed | ✓ |
| mamba_recon_projection_ols | mamba_recon_feat_sharq_inspired | 3 | 1 | 0.33 | -1.2658 | 1.5010 | mixed | ✓ |
| mamba_recon_projection_ols | mamba_recon_feat_wrmsse | 3 | 1 | 0.33 | -0.8343 | 1.7394 | mixed | ✓ |
| mamba_feat | mamba_recon_feat_levelwise | 3 | 0 | 0.00 | 1.0415 | 0.6666 | neither | ✓ |
| mamba_feat | mamba_recon_feat_sharq_inspired | 3 | 0 | 0.00 | 0.0044 | 1.1471 | neither | ✓ |
| mamba_feat | mamba_recon_feat_wrmsse | 3 | 0 | 0.00 | 0.1329 | 1.1143 | neither | ✓ |
| mamba_feat | mamba_recon_diff_mint_log | 3 | 3 | 1.00 | -2.6163 | 0.7521 | mamba_feat |  |
| mamba_global | mamba_recon_erm | 3 | 3 | 1.00 | 3.3939 | 0.8519 | mamba_recon_erm |  |
| mamba_global | mamba_recon_feat_levelwise | 3 | 3 | 1.00 | 2.4715 | 0.6143 | mamba_recon_feat_levelwise |  |
| mamba_global | mamba_recon_levelwise | 3 | 3 | 1.00 | 3.9206 | 0.5989 | mamba_recon_levelwise |  |
| mamba_global | mamba_recon_levelwise_wls | 3 | 3 | 1.00 | 3.5480 | 0.7610 | mamba_recon_levelwise_wls |  |
| mamba_global | mamba_recon_projection_ols | 3 | 3 | 1.00 | 4.0658 | 0.6092 | mamba_recon_projection_ols |  |
| mamba_global | mamba_recon_sharq_inspired | 3 | 3 | 1.00 | 2.8535 | 0.4087 | mamba_recon_sharq_inspired |  |
| mamba_global | mamba_recon_wrmsse | 3 | 3 | 1.00 | 3.7878 | 0.5354 | mamba_recon_wrmsse |  |
| mamba_recon_diff_mint_log | mamba_recon_feat_levelwise | 3 | 3 | 1.00 | 3.0777 | 0.5486 | mamba_recon_feat_levelwise |  |
| mamba_recon_diff_mint_log | mamba_recon_feat_wrmsse | 3 | 3 | 1.00 | 2.9441 | 0.2641 | mamba_recon_feat_wrmsse |  |
| mamba_recon_diff_mint_log | mamba_recon_levelwise | 3 | 3 | 1.00 | 2.7336 | 0.7087 | mamba_recon_levelwise |  |
| mamba_recon_levelwise | mamba_recon_erm | 3 | 3 | 1.00 | -3.5254 | 0.5783 | mamba_recon_levelwise |  |
| mamba_recon_levelwise | mamba_recon_levelwise_wls | 3 | 3 | 1.00 | -3.2394 | 0.2698 | mamba_recon_levelwise |  |
| mamba_recon_projection_ols | mamba_recon_erm | 3 | 3 | 1.00 | -3.3424 | 0.4773 | mamba_recon_projection_ols |  |
| mamba_recon_projection_ols | mamba_recon_levelwise_wls | 3 | 3 | 1.00 | -2.9452 | 0.6339 | mamba_recon_projection_ols |  |
| mamba_recon_wrmsse | mamba_recon_erm | 3 | 3 | 1.00 | -3.2297 | 0.4450 | mamba_recon_wrmsse |  |
| mamba_recon_wrmsse | mamba_recon_levelwise | 3 | 3 | 1.00 | 3.5199 | 1.1654 | mamba_recon_levelwise |  |
| mamba_recon_wrmsse | mamba_recon_levelwise_wls | 3 | 3 | 1.00 | -2.8769 | 0.2266 | mamba_recon_wrmsse |  |
| mamba_feat | mamba_recon_levelwise | 3 | 2 | 0.67 | 1.7612 | 2.1657 | mixed |  |
| mamba_feat | mamba_recon_sharq_inspired | 3 | 2 | 0.67 | -0.3559 | 2.6741 | mixed |  |
| mamba_global | mamba_feat | 3 | 2 | 0.67 | 2.2058 | 0.4645 | mixed |  |
| mamba_global | mamba_recon_feat_sharq_inspired | 3 | 2 | 0.67 | 1.9172 | 0.6433 | mixed |  |
| mamba_recon_diff_mint_log | mamba_recon_feat_sharq_inspired | 3 | 2 | 0.67 | 2.6144 | 1.9263 | mixed |  |
| mamba_recon_diff_mint_log | mamba_recon_projection_ols | 3 | 2 | 0.67 | 2.3627 | 0.6616 | mixed |  |
| mamba_recon_diff_mint_log | mamba_recon_sharq_inspired | 3 | 2 | 0.67 | 2.1953 | 1.6088 | mixed |  |
| mamba_recon_diff_mint_log | mamba_recon_wrmsse | 3 | 2 | 0.67 | 2.5099 | 0.6562 | mixed |  |
| mamba_recon_erm | mamba_recon_sharq_inspired | 3 | 2 | 0.67 | 1.8977 | 1.0935 | mixed |  |
| mamba_feat | mamba_recon_erm | 3 | 1 | 0.33 | -1.2369 | 1.2198 | mixed |  |
| mamba_feat | mamba_recon_projection_ols | 3 | 1 | 0.33 | 1.3678 | 1.9193 | mixed |  |
| mamba_feat | mamba_recon_wrmsse | 3 | 1 | 0.33 | 1.4841 | 2.0284 | mixed |  |
| mamba_global | mamba_recon_feat_wrmsse | 3 | 1 | 0.33 | 2.4192 | 0.8711 | mixed |  |
| mamba_recon_erm | mamba_recon_feat_levelwise | 3 | 1 | 0.33 | 1.6801 | 1.2843 | mixed |  |
| mamba_recon_erm | mamba_recon_feat_sharq_inspired | 3 | 1 | 0.33 | 1.0197 | 1.1503 | mixed |  |
| mamba_recon_erm | mamba_recon_feat_wrmsse | 3 | 1 | 0.33 | 1.5502 | 1.4929 | mixed |  |
| mamba_recon_erm | mamba_recon_levelwise_wls | 3 | 1 | 0.33 | 0.7055 | 2.3659 | mixed |  |
| mamba_recon_feat_levelwise | mamba_recon_feat_sharq_inspired | 3 | 1 | 0.33 | -0.8516 | 2.6419 | mixed |  |
| mamba_recon_feat_wrmsse | mamba_recon_feat_levelwise | 3 | 1 | 0.33 | 2.0605 | 1.7977 | mixed |  |
| mamba_recon_feat_wrmsse | mamba_recon_feat_sharq_inspired | 3 | 1 | 0.33 | -0.7438 | 2.2279 | mixed |  |
| mamba_recon_levelwise | mamba_recon_sharq_inspired | 3 | 1 | 0.33 | -1.6102 | 1.6886 | mixed |  |
| mamba_recon_levelwise_wls | mamba_recon_feat_levelwise | 3 | 1 | 0.33 | 1.5640 | 0.6371 | mixed |  |
| mamba_recon_levelwise_wls | mamba_recon_feat_wrmsse | 3 | 1 | 0.33 | 1.4348 | 0.8344 | mixed |  |
| mamba_recon_levelwise_wls | mamba_recon_sharq_inspired | 3 | 1 | 0.33 | 0.9743 | 1.3842 | mixed |  |
| mamba_recon_projection_ols | mamba_recon_sharq_inspired | 3 | 1 | 0.33 | -1.3678 | 2.0048 | mixed |  |
| mamba_recon_sharq_inspired | mamba_recon_feat_levelwise | 3 | 1 | 0.33 | 1.0584 | 2.2016 | mixed |  |
| mamba_recon_sharq_inspired | mamba_recon_feat_wrmsse | 3 | 1 | 0.33 | 0.7552 | 2.0968 | mixed |  |
| mamba_recon_wrmsse | mamba_recon_feat_levelwise | 3 | 1 | 0.33 | -0.9843 | 2.0659 | mixed |  |
| mamba_recon_wrmsse | mamba_recon_feat_sharq_inspired | 3 | 1 | 0.33 | -1.3715 | 1.6031 | mixed |  |
| mamba_recon_wrmsse | mamba_recon_feat_wrmsse | 3 | 1 | 0.33 | -0.8869 | 1.8049 | mixed |  |
| mamba_recon_wrmsse | mamba_recon_sharq_inspired | 3 | 1 | 0.33 | -1.3669 | 1.7674 | mixed |  |
| mamba_feat | mamba_recon_levelwise_wls | 3 | 0 | 0.00 | -1.2576 | 0.4394 | neither |  |
| mamba_global | mamba_recon_diff_mint_log | 3 | 0 | 0.00 | 0.8938 | 0.3215 | neither |  |
| mamba_recon_diff_mint_log | mamba_recon_erm | 3 | 0 | 0.00 | 0.5846 | 0.4894 | neither |  |
| mamba_recon_diff_mint_log | mamba_recon_levelwise_wls | 3 | 0 | 0.00 | 0.4672 | 0.9939 | neither |  |
| mamba_recon_levelwise | mamba_recon_projection_ols | 3 | 0 | 0.00 | -1.5456 | 0.1764 | neither |  |
| mamba_recon_levelwise_wls | mamba_recon_feat_sharq_inspired | 3 | 0 | 0.00 | 0.9276 | 0.3778 | neither |  |
| mamba_recon_sharq_inspired | mamba_recon_feat_sharq_inspired | 3 | 0 | 0.00 | 0.4960 | 1.9761 | neither |  |
| mamba_recon_wrmsse | mamba_recon_projection_ols | 3 | 0 | 0.00 | -0.2409 | 0.6318 | neither |  |
