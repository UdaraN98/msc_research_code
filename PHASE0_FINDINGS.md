# Phase 0 — the weekly-phase bug

**Date:** 2026-08-30 · **Seed:** 42 · **Subset:** CA_1 · **No retraining** (cached Stage-1 weights)

## Summary

Every SSM forecast in this project was emitted **2 days out of phase** with the weekly
cycle. Correcting the phase at inference time — from the *same cached weights*, changing
no learned parameter — moves `mamba_global` from **1.2640 → 0.5096** WRMSSE (**−59.7%**),
past every hierarchical-reconciliation variant built on top of it.

## Root cause

`STRIDE = 7` (`m5_baselines/models/ssm_base.py:28`) emits one training window per week, so
**every** window's context ends at the same residue mod 7:

```
training ctx_end residues mod 7  =  {0}      # verified empirically
inference ctx_end residue        =  2
```

The SSM has no calendar features (`SSM_SAFE_FEATURE_COLS` deliberately excludes them), so
the only way it can represent weekly seasonality is **positionally** — output slot *j*
learns a fixed weekday. At inference `predict()` slices `hist[-SEQ_LEN:]`, whose end lands
on a different weekday, rotating the entire weekly pattern by

```
(len(history) - SEQ_LEN) mod STRIDE  =  (1731 - 56) mod 7  =  2 days
```

Measured optimum correction shift: **−2**. Predicted from arithmetic: **2**. Exact match.
Every one of the 3,045 bottom series has the same offset, so the rotation is uniform.

The damage is concentrated where WRMSSE weights it most. The day-of-week profile of the
CA_1 store total was **inverted** — the model peaked Mon/Tue where the actuals peak Sat/Sun:

| | Mon | Tue | Wed | Thu | Fri | Sat | Sun | weekend/weekday |
|---|---|---|---|---|---|---|---|---|
| actual | 4673 | 4088 | 3982 | 3930 | 4690 | **5994** | **6151** | 1.42 |
| `mamba_global` | **6036** | **5839** | 4604 | 4111 | 4056 | 4149 | 4917 | 0.92 |
| lightgbm | 4464 | 4016 | 3905 | 3870 | 4654 | **5908** | **5738** | 1.39 |

## Result (identical 26-day scoring window)

| model | WRMSSE | Level_1 | Level_10 |
|---|---|---|---|
| lightgbm | **0.4933** | 0.2918 | 0.7814 |
| **`mamba_global` + phase fix** | **0.5096** | 0.3528 | **0.7700** |
| clustered_lstm | 0.7238 | 0.6778 | 0.7912 |
| F2 treescan *(previous best)* | 0.8239 | 0.8301 | 0.7869 |
| mamba_recon_projection_ols | 0.8735 | 0.9032 | 0.7907 |
| mamba_recon_learned_mint | 0.8817 | 0.9156 | 0.7916 |
| `mamba_global` *(as published)* | 1.2640 | 1.4774 | 0.8157 |

Corrected `mamba_global` — raw sales only, no features, no reconciliation — lands within
**3.3%** of LightGBM overall and has the **best bottom-level RMSSE of any model tested**
(0.7700 vs LightGBM's 0.7814).

**This is not a leakage artefact.** The correction *trims* context (uses strictly less and
older data) and reads output slots 2..27, so the aligned run forecasts **3–28 steps ahead**
where the baseline forecast 1–26 steps ahead. It solves a strictly harder problem and still
wins by 60%.

## What this means for the reconciliation work package

The Stage-2 losses were substantially **compensating for the bug**, not reconciling
hierarchies. Evidence — the phase fingerprint of each cached variant (best-correlating
circular shift against the store total; 0 = correctly phased):

| variant | corr @ shift 0 | best shift | corr @ best |
|---|---|---|---|
| `mamba_global` | −0.13 | −2 | 0.93 |
| `mamba_recon_projection_ols` | 0.58 | +6 | 0.83 |
| `mamba_recon_learned_mint` (F1) | 0.58 | +6 | 0.83 |
| `mamba_recon_learned_mint_treescan` (F2) | 0.70 | +6 | 0.78 |

Variants "improve" in lockstep with how much of the rotation they undo, and they buy it by
**damping amplitude** (forecast std 548 vs actual 911 — heavily under-dispersed). The
headline claim that *cross-level state exchange is a bigger lever than Stage-2
reconciliation* does not survive: F2's 0.8239 is beaten by a two-line phase fix at 0.5096.

## Changes landed

- `m5_baselines/models/ssm_base.py` — `inference.phase_aligned` config flag (**default off**,
  so every existing config reproduces published numbers). When on, the context is trimmed to
  the training residue and output slots are re-mapped; the horizon shrinks by the offset
  (26 of 28 days here), which is why this is a diagnostic, not the production fix.
- `scripts/diagnose_phase_alignment.py` — reproduces this table end-to-end.
- `tests/test_phase_alignment.py` — 8 regression tests (77 pass overall).

## Next

Phase 0's trim costs 2 horizon days and leaves the positional encoding in place. The real
fix (Phase 1) removes the positional dependence entirely:

1. **STRIDE coprime with 7** (e.g. 5) so training sees all seven phases.
2. **Horizon-aligned known-future covariates** (day-of-week, SNAP, events) injected at the
   head — the principled fix, and the likely explanation for the earlier
   *"calendar features caused 62% zero predictions"* failure, which fed calendar into the
   **encoder** where it fought the positional prior.
