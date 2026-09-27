# Post-hoc vs trainable hierarchical reconciliation

**Seed 42 · CA_1 · 28-day horizon · phase-corrected backbone (WRMSSE 0.4896)**

## Headline

**No reconciliation method beats doing nothing.** On a correctly-phased
backbone, one post-hoc method ties bottom-up and every other method — post-hoc
or trainable — is worse, most of them significantly so.

| arm | method | WRMSSE | Level_1 | Level_10 |
|---|---|---:|---:|---:|
| post-hoc | `wls_var` | **0.48562** | 0.28810 | 0.78688 |
| post-hoc | **`bu`** (no reconciliation) | **0.48964** | 0.29411 | 0.78678 |
| post-hoc | `mint_shrink` | 0.52752 | 0.34561 | 0.79213 |
| post-hoc | `wls_struct` | 0.60971 | 0.47829 | 0.78885 |
| post-hoc | `ols` | 0.72896 | 0.63411 | 0.79346 |
| trainable | `projection_ols` | 0.87176 | 0.87685 | 0.82878 |
| trainable | `levelwise` | 0.87449 | 0.88335 | 0.82653 |
| trainable | `wrmsse` | 0.88663 | 0.90240 | 0.82669 |
| trainable | `levelwise_wls` | 0.88663 | 0.90240 | 0.82669 |
| trainable | `sharq_inspired` | 1.07532 | 1.18792 | 0.82611 |
| trainable | `diff_mint_log` | 1.20042 | 1.37364 | 0.83138 |
| trainable | `erm` | 1.26131 | 1.46228 | 0.84333 |

## Significance (Diebold-Mariano vs bottom-up, bottom-level squared error)

| method | DM | p | verdict |
|---|---:|---:|---|
| `wls_var` | +0.732 | 0.464 | **indistinguishable from bu** |
| `mint_shrink` | +4.316 | 1.6e-05 | significantly worse |
| `wls_struct` | +5.758 | 8.5e-09 | significantly worse |
| `ols` | +10.063 | ~0 | significantly worse |

`wls_var` has the lower WRMSSE (0.48562 vs 0.48964) but a positive DM stat.
These measure different things: DM here is bottom-level squared error, WRMSSE
is dollar-weighted across all 12 levels. Neither difference is significant, so
the honest reading is a tie.

## Why post-hoc reconciliation cannot help here

Reconciliation blends independent aggregate forecasts into the bottom level.
It can only help if those aggregate forecasts carry information the bottom
level lacks. They do not: the network is trained overwhelmingly on bottom
series, so its aggregate forecasts are worse than simply summing the bottom
ones. Methods are ordered exactly by how much they trust the aggregates —
`ols` weights every node equally and is worst; `wls_var` down-weights by
inverse variance and is the only one that ties.

An earlier run of this study on the *uncorrected* backbone produced far worse
numbers (`ols` 2.27, `mint_shrink` 1.99) because the aggregate base forecasts
were biased −82.9% at the top level. Training on aggregates cut base-forecast
incoherence from 4,572.9 to 988.1 and improved those methods by ~70% — but not
enough to change the conclusion.

## Why trainable Stage-2 actively hurts

Stage-2 lands at ~0.87-0.89 regardless of Stage-1 quality:

| Stage-1 | → `projection_ols` | → `levelwise` | → `wrmsse` |
|---|---|---|---|
| published, 1.2821 | 0.901 | 0.9039 | 0.9038 |
| corrected, **0.4896** | 0.87176 | 0.87449 | 0.88663 |

A 2.6x better starting point buys ~2% at the end. Stage-2 is not refining the
forecast, it is overwriting it — consistent with fine-tuning on a *single*
28-day window (train tail → val period) for 10 epochs until the backbone fits
that slice and little else. `erm`, which learns a free-form 3,049x9,180 matrix,
is worst (1.26131) and is the only method that got *worse* than its published
value — the more flexibility Stage-2 has, the more damage it does. Its loss
trace oscillated without converging (8163 → 4717 → 7690 over the last three
epochs).

## `wrmsse` and `levelwise_wls` are the same loss

Verified on this data:

- `WRMSSESurrogateLoss` computes `(mse / d²).mean()`
- `LevelWiseWLSLoss` computes `(w · sq_err).mean()` with `w = (1/d²).clamp(max=1e4)`
- **0 of 9,180 series hit the clip** (max `1/d²` = 17.02), and `max|w − 1/d²| = 0.0`

They are algebraically identical here, and this run confirms it — identical to
five decimals in *every* column (0.88663 / 0.76622 / 0.90240 / 0.91332 /
0.90411 / 0.82669). Stage-2 is therefore deterministic in the current harness.

**This contradicts the published ablation**, which reports them 28% apart
(0.9038 vs 1.16415; across three seeds 0.90692 vs 1.10940).

### Cause: the table predates its own code

Reproducing both under the published conditions — original pre-fix weights,
`configs/default.yaml`, variants run in sequence — plus one objective repeated
as a determinism check:

| run | objective | WRMSSE | Level_1 | Level_10 |
|---|---|---:|---:|---:|
| A | `wrmsse` | 0.90945 | 0.95185 | 0.80722 |
| B | `levelwise_wls` | 0.90945 | 0.95185 | 0.80722 |
| C | `wrmsse` (repeat) | 0.90945 | 0.95185 | 0.80722 |

**Measured noise floor: 0.00000.** The harness is deterministic, so the
published spread was never nondeterminism — and neither published value is
reproducible.

The cause is provenance:

| event | timestamp |
|---|---|
| `mamba_recon_wrmsse_forecasts.csv` written | 2026-06-10 07:22 |
| `mamba_recon_levelwise_wls_forecasts.csv` written | 2026-06-10 09:01 |
| `learned_mint` family written | 2026-08-09 12:27-13:30 |
| **first commit of the ablation code** (`5cf8177`) | **2026-06-14 22:34** |

The June forecasts predate the first commit of the code by four days, so they
came from a version that no longer exists. `run_mamba_ablation.py` **skips any
variant whose forecast cache is present**, so they were never regenerated —
they were carried forward into every later table, including the August master
results. The published table is a merge of outputs spanning two months and
multiple code states, not a single experiment.

### Consequence

The ablation needs **regenerating, not revising**: delete the cached forecasts
and re-run with `--force` so every row comes from one code state. No figure in
it — including the F1-vs-F2 comparison at p=0.0002 — can currently be
attributed to the committed code.

This matters because the differences the ablation reports between its best
methods are ~0.003-0.06 WRMSSE. If two *identical* losses can land 0.26 apart
in that harness, its rankings — including the F1-vs-F2 comparison reported at
p=0.0002 — cannot be trusted until the discrepancy is explained.

Separately, `run_mamba_ablation.py` originally called `set_seed` once and never
re-seeded per variant, so every variant started from whatever RNG state its
predecessors left behind. Per-variant re-seeding was added in `1240338`. That
turned out to be necessary but *not sufficient* — re-seeding resets RNG and
nothing else, which is why the sweep is now split across processes; see the
update at the end of this file.

## Recommended next step

Regenerate the ablation from a clean cache so every row comes from one code
state. Until then no ranking from it should be quoted.

**Update (2026-09-27).** `--force` alone is not enough, and the first attempt
at this failed in an instructive way. Running all ten variants in one
interpreter produced entirely-NaN forecasts for every variant from the sixth
onward, while the first five were clean — and because a NaN forecast scores as
missing data rather than as an error, all four reached the results table
looking like ordinary rows. This was first read as the reduced Stage-1 budget
(10 epochs) destabilising Stage-2. It is not: `wrmsse` and `levelwise_wls` both
open Stage-2 at **2.08719** on those same weights, and `levelwise_wls` run
alone trains them to completion (0% NaN, against 100% inside the sweep — same
SHA, same config hash, same seed). The failure tracks position in the sweep,
not the objective.

The regeneration therefore runs **one process per variant**
(`--stage1-only`, then `--only VARIANT`, then a scoring pass), via
`scripts/run_task1_regeneration.sh`. See that script's header and
`artifacts/regen_failed_serial/README.md` for the full record.
