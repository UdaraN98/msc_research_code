# Failed regeneration — all ten variants in one interpreter (2026-09-01)

Kept as the evidence for why the regeneration runner now uses one process per
variant. Everything here was produced under a single git SHA (f66dcd065) at
10 Stage-1 epochs.

Ordered as the sweep ran them:

| # | variant | outcome |
|---|---|---|
| 1 | `mamba_recon_diff_mint_log`   | clean |
| 2 | `mamba_recon_wrmsse`          | clean |
| 3 | `mamba_recon_levelwise`       | clean |
| 4 | `mamba_recon_projection_ols`  | clean |
| 5 | `mamba_recon_erm`             | clean (heaviest step: free-form 3049x9180 matrix) |
| 6 | `mamba_recon_levelwise_wls`   | **100% NaN** |
| 7 | `mamba_recon_sharq_inspired`  | **100% NaN** |
| 8 | `mamba_recon_feat_wrmsse`     | **100% NaN** |
| 9 | `mamba_recon_feat_levelwise`  | **100% NaN** |
| 10 | `mamba_recon_feat_sharq_inspired` | never written |

The failure tracks position in the sweep, not the objective. `wrmsse` (#2,
clean) and `levelwise_wls` (#6, NaN) are the same function on this data.

`../regen_iso/seed_42/` holds the control: `levelwise_wls` re-run on these
exact Stage-1 weights, alone in its own process, 0% NaN.
