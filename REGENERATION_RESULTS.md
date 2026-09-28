# Part I ablation, regenerated (Task 1 item 3)

**Seeds 42, 1, 7 · CA_1 · h=28 · one git SHA `026881371` · 10 Stage-1 epochs ·
one interpreter per variant · 2026-09-27**

36/36 steps OK, 0 failures, 3/3 health checks passed, 0 NaN.

## Why the first attempt failed

The September attempt ran all ten variants in a single interpreter and was read
as the Stage-1 budget (10 epochs vs 30) destabilising Stage-2. **That diagnosis
was wrong.** The evidence cited for it does not reproduce: `wrmsse` and
`levelwise_wls` — the same objective on this data — were recorded opening
Stage-2 at 2.09 and 21.4, but re-run from the *same saved weights* both open at
**2.08719**.

The signature was positional, not per-method:

| # | variant | September (shared process) | now (isolated) |
|---|---|---|---|
| 1 | `diff_mint_log` | clean, 7.2 min | reproduces **exactly** |
| 2 | `wrmsse` | clean, 5.9 min | reproduces **exactly** |
| 3 | `levelwise` | clean, 7.5 min | reproduces **exactly** |
| 4 | `projection_ols` | clean, 7.3 min | reproduces **exactly** |
| 5 | `erm` | clean, **37.8 min** | **differs −17.2%**, 7.0 min |
| 6 | `levelwise_wls` | **100% NaN** | clean |
| 7 | `sharq_inspired` | **100% NaN** | clean |
| 8 | `feat_wrmsse` | **100% NaN** | clean |
| 9 | `feat_levelwise` | **100% NaN** | clean |
| 10 | `feat_sharq_inspired` | never completed | clean |

Isolation perturbs nothing that was already sound — variants 1–4 are
bit-identical — which is what licenses attributing the rest to process state.
`erm` is the pivot: the only variant fitting a free-form 3049×9180 matrix
(~450 MB with AdamW moments), it ran **5.4× slower** and returned a **17%
different answer**, and everything after it was destroyed.

**The NaN variants were the safe failure.** They were visibly broken. `erm` is
the dangerous one: it produced a plausible number that entered the results
table looking entirely normal. Per-variant re-seeding, added earlier in Task 1,
resets RNG but not allocator or library state.

## Result 1 — the aliased pair collapses

Part I reports `wrmsse` and `levelwise_wls` **28% apart** (0.9038 vs 1.16415).
In one code state they are identical in *every* column, on every seed:

| | WRMSSE | mean_rmsse | Level_1 | Level_4 | Level_5 |
|---|---|---|---|---|---|
| `mamba_recon_wrmsse` | 0.63931 | 0.76012 | 0.52346 | 0.59133 | 0.64528 |
| `mamba_recon_levelwise_wls` | 0.63931 | 0.76012 | 0.52346 | 0.59133 | 0.64528 |

(seed 42; seed 1 gives 0.6248/0.6248, seed 7 likewise. Multi-seed both
0.63622 ± 0.01022.) The residual between their *forecasts* is 7.7e-05 — float32
`mse/d²` vs `mse·(1/d²)` differing in the last ULP over 10 epochs.

## Result 2 — the seed instability was the harness

Part I flags four variants as seed-unstable at >5% relative std. **The
regenerated table has none**, and relative std falls for every variant:

| variant | regenerated | rel% | Part I | rel% |
|---|---|---:|---|---:|
| `feat_wrmsse` | 0.62834 ± 0.01888 | 3.0 | 1.100 ± 0.080 | 7.3 † |
| `feat_levelwise` | 0.63592 ± 0.01696 | 2.7 | 1.091 ± 0.071 | 6.5 † |
| `levelwise_wls` | 0.63622 ± 0.01022 | 1.6 | 1.109 ± 0.047 | 4.2 |
| `wrmsse` | 0.63622 ± 0.01022 | 1.6 | 0.907 ± 0.038 | 4.2 |
| `projection_ols` | 0.66613 ± 0.00390 | 0.6 | 0.898 ± 0.037 | 4.1 |
| `levelwise` | 0.67600 ± 0.00433 | 0.6 | 0.900 ± 0.036 | 4.0 |
| `feat_sharq_inspired` | 0.99267 ± 0.04361 | 4.4 | 1.147 ± 0.062 | 5.4 † |
| `sharq_inspired` | 1.03946 ± 0.02132 | 2.0 | 1.066 ± 0.085 | 8.0 † |
| `mamba_feat` | 1.14408 ± 0.03185 | 2.8 | — | — |
| `mamba_global` | 1.32138 ± 0.00988 | 0.8 | 1.279 ± 0.007 | 0.5 |
| `diff_mint_log` | 1.48083 ± 0.00781 | 0.5 | — | — |
| `erm` | 1.75811 ± 0.02527 | 1.4 | 1.128 ± 0.037 | 3.3 |

† Part I flagged unstable. Seed variation was never a property of these
methods.

## What this table does and does not license

**Does:** it is internally consistent, reproducible from commit `026881371`,
and every row comes from one code state. The ranking differs from Part I — the
best method is `feat_wrmsse`, not `projection_ols`, and `erm` is unambiguously
worst rather than mid-table.

**Does not:** the per-variant deltas against Part I are **not** the size of the
provenance error. This run is at 10 Stage-1 epochs against Part I's 30, so
epoch budget and code state both changed and the two are confounded.

**A 30-epoch repeat is ruled out** (decision, 2026-09-28): the models converge
well before 10 epochs and longer schedules overfit. From this run's own curves,
seed 42 — `mamba_global` best val at **epoch 8** (train falls 6.0% monotonically,
val then flat in 0.0203–0.0207); `mamba_feat` best val at **epoch 6** (train
falls 9.0%, still improving for four epochs after val stops). Both pass their
optimum before epoch 10, so 30 would leave every model past its best. The
confound is instead resolved by noting that the Part I figures are not
reproducible at *any* epoch count, since they predate their own code — which is
why the table was regenerated rather than revised. The right fix for per-seed
variation in the optimum is early stopping, not a longer fixed schedule.

Note also that this reproduces the *original* experiment (stride 7, no
covariates), i.e. the pre-phase-fix backbone. It is a trustworthy record of
what that experiment shows, not a corrected model.

**Scope.** This study is deliberately confined to the single store CA_1 for
computational reasons. Its known consequences — duplicate hierarchy levels, 25%
of WRMSSE resting on one series, and only 11 genuinely distinct aggregate series
— are limitations to be stated, not defects to be fixed. In particular the
negative reconciliation result should be reported as a finding *on CA_1*, since
11 aggregates is very likely too few to support a reconciliation study and this
study cannot distinguish the two explanations.

## Reproducing

```bash
./scripts/run_task1_regeneration.sh                       # seeds 42, 1, 7
uv run python scripts/aggregate_seeds.py --seeds 42 1 7 \
    --artifacts-dir artifacts/regen                       # multi-seed CI tables
```

Outputs in `artifacts/regen/seed_{42,1,7}/` and `artifacts/regen/multi_seed_*`.
The failed serial attempt is preserved in `artifacts/regen_failed_serial/`.
