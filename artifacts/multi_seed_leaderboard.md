# Multi-Seed WRMSSE Leaderboard

Seeds: [np.int64(1), np.int64(7), np.int64(42)]  |  Instability flag: std/mean > 5%

| Model | N seeds | mean WRMSSE | std | Rel std% | Unstable? |
|:------|--------:|------------:|----:|---------:|:---------:|
| mamba_recon_projection_ols | 3 | 0.89774 | 0.03711 | 4.1 |  |
| mamba_recon_levelwise | 3 | 0.90026 | 0.03580 | 4.0 |  |
| mamba_recon_wrmsse | 3 | 0.90692 | 0.03844 | 4.2 |  |
| mamba_recon_sharq_inspired | 3 | 1.06596 | 0.08497 | 8.0 | ⚠️ |
| mamba_recon_feat_levelwise | 3 | 1.09088 | 0.07128 | 6.5 | ⚠️ |
| mamba_recon_feat_wrmsse | 3 | 1.10000 | 0.07988 | 7.3 | ⚠️ |
| mamba_recon_levelwise_wls | 3 | 1.10940 | 0.04745 | 4.3 |  |
| mamba_recon_erm | 3 | 1.12798 | 0.03667 | 3.2 |  |
| mamba_recon_feat_sharq_inspired | 3 | 1.14705 | 0.06232 | 5.4 | ⚠️ |
| mamba_feat | 3 | 1.15546 | 0.04062 | 3.5 |  |
| mamba_global | 3 | 1.27945 | 0.00654 | 0.5 |  |
| mamba_recon_diff_mint_log | 3 | 1.33772 | 0.01319 | 1.0 |  |
