# Multi-Seed WRMSSE Leaderboard

Seeds: [np.int64(1), np.int64(7), np.int64(42)]  |  Instability flag: std/mean > 5%

| Model | N seeds | mean WRMSSE | std | Rel std% | Unstable? |
|:------|--------:|------------:|----:|---------:|:---------:|
| mamba_recon_feat_wrmsse | 3 | 0.62834 | 0.01888 | 3.0 |  |
| mamba_recon_feat_levelwise | 3 | 0.63592 | 0.01696 | 2.7 |  |
| mamba_recon_levelwise_wls | 3 | 0.63622 | 0.01022 | 1.6 |  |
| mamba_recon_wrmsse | 3 | 0.63622 | 0.01022 | 1.6 |  |
| mamba_recon_projection_ols | 3 | 0.66613 | 0.00390 | 0.6 |  |
| mamba_recon_levelwise | 3 | 0.67600 | 0.00433 | 0.6 |  |
| mamba_recon_feat_sharq_inspired | 3 | 0.99267 | 0.04361 | 4.4 |  |
| mamba_recon_sharq_inspired | 3 | 1.03946 | 0.02132 | 2.0 |  |
| mamba_feat | 3 | 1.14408 | 0.03185 | 2.8 |  |
| mamba_global | 3 | 1.32138 | 0.00988 | 0.8 |  |
| mamba_recon_diff_mint_log | 3 | 1.48083 | 0.00781 | 0.5 |  |
| mamba_recon_erm | 3 | 1.75811 | 0.02527 | 1.4 |  |
