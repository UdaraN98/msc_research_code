# Multi-Seed DM Test Summary

frac_sig = fraction of seeds where p < 0.05  |  consensus = winner if all seeds agree
sub_add_flag = sub-additivity claim pair (see Discussion §10.4)

| model_1 | model_2 | n_seeds | n_sig | frac_sig | mean DM | std DM | consensus | sub_add? |
|:--------|:--------|--------:|------:|---------:|--------:|-------:|:----------|:---------|
| mamba_feat | mamba_recon_feat_levelwise | 3 | 3 | 1.00 | 3.3719 | 0.0955 | mamba_recon_feat_levelwise | ✓ |
| mamba_feat | mamba_recon_feat_wrmsse | 3 | 3 | 1.00 | 3.5515 | 0.2213 | mamba_recon_feat_wrmsse | ✓ |
| mamba_recon_levelwise | mamba_recon_feat_levelwise | 3 | 3 | 1.00 | 2.8349 | 0.3908 | mamba_recon_feat_levelwise | ✓ |
| mamba_recon_levelwise | mamba_recon_feat_wrmsse | 3 | 3 | 1.00 | 2.8026 | 0.4212 | mamba_recon_feat_wrmsse | ✓ |
| mamba_recon_projection_ols | mamba_recon_feat_levelwise | 3 | 1 | 0.33 | 2.2007 | 0.5665 | mixed | ✓ |
| mamba_recon_projection_ols | mamba_recon_feat_wrmsse | 3 | 1 | 0.33 | 2.1974 | 0.6021 | mixed | ✓ |
| mamba_feat | mamba_recon_feat_sharq_inspired | 3 | 0 | 0.00 | 0.7305 | 0.3933 | neither | ✓ |
| mamba_recon_levelwise | mamba_recon_feat_sharq_inspired | 3 | 0 | 0.00 | -0.2719 | 0.5834 | neither | ✓ |
| mamba_recon_projection_ols | mamba_recon_feat_sharq_inspired | 3 | 0 | 0.00 | 0.9216 | 0.2213 | neither | ✓ |
| mamba_feat | mamba_recon_diff_mint_log | 3 | 3 | 1.00 | -3.4979 | 0.1834 | mamba_feat |  |
| mamba_feat | mamba_recon_erm | 3 | 3 | 1.00 | -3.5585 | 0.1422 | mamba_feat |  |
| mamba_global | mamba_feat | 3 | 3 | 1.00 | 2.9692 | 0.7599 | mamba_feat |  |
| mamba_global | mamba_recon_feat_levelwise | 3 | 3 | 1.00 | 3.8902 | 0.5832 | mamba_recon_feat_levelwise |  |
| mamba_global | mamba_recon_feat_sharq_inspired | 3 | 3 | 1.00 | 3.4934 | 0.4042 | mamba_recon_feat_sharq_inspired |  |
| mamba_global | mamba_recon_feat_wrmsse | 3 | 3 | 1.00 | 3.8422 | 0.6270 | mamba_recon_feat_wrmsse |  |
| mamba_global | mamba_recon_levelwise | 3 | 3 | 1.00 | 3.7248 | 0.3505 | mamba_recon_levelwise |  |
| mamba_global | mamba_recon_levelwise_wls | 3 | 3 | 1.00 | 3.8676 | 0.4068 | mamba_recon_levelwise_wls |  |
| mamba_global | mamba_recon_projection_ols | 3 | 3 | 1.00 | 3.2451 | 0.8980 | mamba_recon_projection_ols |  |
| mamba_global | mamba_recon_sharq_inspired | 3 | 3 | 1.00 | 3.2170 | 0.6102 | mamba_recon_sharq_inspired |  |
| mamba_global | mamba_recon_wrmsse | 3 | 3 | 1.00 | 3.8676 | 0.4068 | mamba_recon_wrmsse |  |
| mamba_recon_diff_mint_log | mamba_recon_erm | 3 | 3 | 1.00 | -2.8142 | 0.3838 | mamba_recon_diff_mint_log |  |
| mamba_recon_diff_mint_log | mamba_recon_feat_levelwise | 3 | 3 | 1.00 | 4.1175 | 0.0574 | mamba_recon_feat_levelwise |  |
| mamba_recon_diff_mint_log | mamba_recon_feat_sharq_inspired | 3 | 3 | 1.00 | 4.0443 | 0.0314 | mamba_recon_feat_sharq_inspired |  |
| mamba_recon_diff_mint_log | mamba_recon_feat_wrmsse | 3 | 3 | 1.00 | 4.0891 | 0.0685 | mamba_recon_feat_wrmsse |  |
| mamba_recon_diff_mint_log | mamba_recon_levelwise | 3 | 3 | 1.00 | 3.1919 | 0.2126 | mamba_recon_levelwise |  |
| mamba_recon_diff_mint_log | mamba_recon_levelwise_wls | 3 | 3 | 1.00 | 3.1695 | 0.0735 | mamba_recon_levelwise_wls |  |
| mamba_recon_diff_mint_log | mamba_recon_sharq_inspired | 3 | 3 | 1.00 | 4.2202 | 0.1230 | mamba_recon_sharq_inspired |  |
| mamba_recon_diff_mint_log | mamba_recon_wrmsse | 3 | 3 | 1.00 | 3.1695 | 0.0735 | mamba_recon_wrmsse |  |
| mamba_recon_erm | mamba_recon_feat_levelwise | 3 | 3 | 1.00 | 3.7764 | 0.1881 | mamba_recon_feat_levelwise |  |
| mamba_recon_erm | mamba_recon_feat_sharq_inspired | 3 | 3 | 1.00 | 3.5476 | 0.2166 | mamba_recon_feat_sharq_inspired |  |
| mamba_recon_erm | mamba_recon_feat_wrmsse | 3 | 3 | 1.00 | 3.7802 | 0.2005 | mamba_recon_feat_wrmsse |  |
| mamba_recon_erm | mamba_recon_levelwise_wls | 3 | 3 | 1.00 | 3.0937 | 0.1851 | mamba_recon_levelwise_wls |  |
| mamba_recon_erm | mamba_recon_sharq_inspired | 3 | 3 | 1.00 | 3.5862 | 0.1908 | mamba_recon_sharq_inspired |  |
| mamba_recon_feat_levelwise | mamba_recon_feat_sharq_inspired | 3 | 3 | 1.00 | -3.3636 | 0.2343 | mamba_recon_feat_levelwise |  |
| mamba_recon_feat_wrmsse | mamba_recon_feat_sharq_inspired | 3 | 3 | 1.00 | -3.2363 | 0.3284 | mamba_recon_feat_wrmsse |  |
| mamba_recon_levelwise | mamba_recon_erm | 3 | 3 | 1.00 | -3.1074 | 0.0526 | mamba_recon_levelwise |  |
| mamba_recon_levelwise_wls | mamba_recon_feat_levelwise | 3 | 3 | 1.00 | 2.7672 | 0.6191 | mamba_recon_feat_levelwise |  |
| mamba_recon_levelwise_wls | mamba_recon_feat_wrmsse | 3 | 3 | 1.00 | 2.7635 | 0.7182 | mamba_recon_feat_wrmsse |  |
| mamba_recon_sharq_inspired | mamba_recon_feat_levelwise | 3 | 3 | 1.00 | 3.8289 | 0.2314 | mamba_recon_feat_levelwise |  |
| mamba_recon_sharq_inspired | mamba_recon_feat_wrmsse | 3 | 3 | 1.00 | 3.7780 | 0.2529 | mamba_recon_feat_wrmsse |  |
| mamba_recon_wrmsse | mamba_recon_erm | 3 | 3 | 1.00 | -3.0937 | 0.1851 | mamba_recon_wrmsse |  |
| mamba_recon_wrmsse | mamba_recon_feat_levelwise | 3 | 3 | 1.00 | 2.7672 | 0.6191 | mamba_recon_feat_levelwise |  |
| mamba_recon_wrmsse | mamba_recon_feat_wrmsse | 3 | 3 | 1.00 | 2.7635 | 0.7182 | mamba_recon_feat_wrmsse |  |
| mamba_recon_projection_ols | mamba_recon_erm | 3 | 2 | 0.67 | -2.1942 | 0.6252 | mixed |  |
| mamba_recon_sharq_inspired | mamba_recon_feat_sharq_inspired | 3 | 2 | 0.67 | 2.2054 | 0.9536 | mixed |  |
| mamba_global | mamba_recon_erm | 3 | 1 | 0.33 | -1.2727 | 0.7636 | mixed |  |
| mamba_recon_diff_mint_log | mamba_recon_projection_ols | 3 | 1 | 0.33 | 1.7127 | 0.7663 | mixed |  |
| mamba_feat | mamba_recon_levelwise | 3 | 0 | 0.00 | 0.7049 | 0.5681 | neither |  |
| mamba_feat | mamba_recon_levelwise_wls | 3 | 0 | 0.00 | 0.6662 | 0.2606 | neither |  |
| mamba_feat | mamba_recon_projection_ols | 3 | 0 | 0.00 | -0.4568 | 0.0894 | neither |  |
| mamba_feat | mamba_recon_sharq_inspired | 3 | 0 | 0.00 | -0.6916 | 1.1062 | neither |  |
| mamba_feat | mamba_recon_wrmsse | 3 | 0 | 0.00 | 0.6662 | 0.2606 | neither |  |
| mamba_global | mamba_recon_diff_mint_log | 3 | 0 | 0.00 | 0.4787 | 0.4879 | neither |  |
| mamba_recon_feat_wrmsse | mamba_recon_feat_levelwise | 3 | 0 | 0.00 | -0.9960 | 0.8916 | neither |  |
| mamba_recon_levelwise | mamba_recon_levelwise_wls | 3 | 0 | 0.00 | -0.2994 | 1.3916 | neither |  |
| mamba_recon_levelwise | mamba_recon_projection_ols | 3 | 0 | 0.00 | -1.5586 | 0.1766 | neither |  |
| mamba_recon_levelwise | mamba_recon_sharq_inspired | 3 | 0 | 0.00 | -1.4275 | 0.3170 | neither |  |
| mamba_recon_levelwise_wls | mamba_recon_feat_sharq_inspired | 3 | 0 | 0.00 | -0.2038 | 0.3896 | neither |  |
| mamba_recon_levelwise_wls | mamba_recon_sharq_inspired | 3 | 0 | 0.00 | -1.3723 | 0.3660 | neither |  |
| mamba_recon_projection_ols | mamba_recon_levelwise_wls | 3 | 0 | 0.00 | 1.5185 | 0.0629 | neither |  |
| mamba_recon_projection_ols | mamba_recon_sharq_inspired | 3 | 0 | 0.00 | 0.1686 | 0.6045 | neither |  |
| mamba_recon_wrmsse | mamba_recon_feat_sharq_inspired | 3 | 0 | 0.00 | -0.2038 | 0.3896 | neither |  |
| mamba_recon_wrmsse | mamba_recon_levelwise | 3 | 0 | 0.00 | 0.2994 | 1.3916 | neither |  |
| mamba_recon_wrmsse | mamba_recon_levelwise_wls | 3 | 0 | 0.00 | -0.2055 | 0.6755 | neither |  |
| mamba_recon_wrmsse | mamba_recon_projection_ols | 3 | 0 | 0.00 | -1.5185 | 0.0629 | neither |  |
| mamba_recon_wrmsse | mamba_recon_sharq_inspired | 3 | 0 | 0.00 | -1.3723 | 0.3660 | neither |  |
