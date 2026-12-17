# Response to the 8 December review

Each point was checked against the code and the run outputs. Status codes:
- **Done:** changed or run on 8 Dec.
- **Queued:** code ready; waiting for GPU time.
- **To do:** not started.
- **Disputed:** partly disagreed, with the evidence.

## Fix before submission

### 1. O3 is not sealed and is not the M5 evaluation window
**Accepted. Wording done; the replacement window is open.**
- **Confirmed.** O3 is d_1914–1941, the M5 public-leaderboard (validation)
  window. RQ1 and RQ3 were produced on it, so it is a previously seen window.
- **Labels for d_1942–1969 are not available locally.**
  - Our Kaggle zip ends at d_1941.
  - The Zenodo mirror (record 12636070) is byte-identical (48,009,163 bytes).
  - The Mcompetitions/M5-methods repo has no test labels.
  - **To do:** check the MOFC site.
- **Wording fixed** in the thesis (Ch. 3 caption and text, "held back", not
  "sealed"), the paper (§4) and the summary.
- **The only genuinely unseen final window** is NN5's O3.

### 2. Missing control: stride 7, phase-aligned
**Done (inference-only) and queued (training-time).** This is the strongest new
result.
- **Inference-only control.**
  - What it does: the 12 trained stride-7 Mamba models are re-forecast with the
    same weights from a context trimmed by δ = 2 days, so it ends on the phase
    the training windows ended on. Scored on the first 26 test days.
  - Code: `scripts/aligned_control.py`. Output:
    `artifacts/stride_study/aligned_control.md`.

  | Effect (Δ WRMSSE) | Off-phase | On-phase |
  |---|---|---|
  | Covariates at stride 7: mean (across-seed SD) | +0.14 (0.145) | −0.014 (0.008) |
  | Stride 7 − stride 5, no covariates | ≈ +0.5 | −0.25 |
  | Stride 7 − stride 5, covariates | ≈ +0.8 | ≈ 0 |

  - The whole stride penalty is off-phase.
  - The seed dependence vanishes on-phase, exactly as Cor. 1 predicts.
  - The two claims the review wanted separated are now separated:
    - aliasing does **not** make the model worse at its trained phase;
    - it makes off-phase forecasts wrong and their covariate effect unidentified.
- **Training-time version.**
  - New option `train.grid_anchor: end` (Darts-style). The last training context
    ends 2H = 56 ≡ 0 (mod 7) steps before the forecast context.
  - Configs: `stride_s7a_{cov,nocov}`, `nn5_stride_s7a_{cov,nocov}`.
  - Tests: `tests/test_grid_anchor.py`.
  - Queued on the fast families first. It avoids the 2-day recency cost of the
    trim.

### 3. The unit of replication is the seed, and n = 3
**Accepted. Analysis done; more seeds queued.**
- Script: `scripts/covariate_dispersion.py`. Output:
  `artifacts/stride_study/covariate_dispersion.md`. Seed-level values average the
  two origins.
- **M5 Mamba.**
  - Across-seed SD 0.171 aliased vs 0.014 coprime: ratio 11.8.
  - Exact permutation p = 0.05, the minimum with 3 vs 3 seeds.
  - Brown–Forsythe p = 0.35.
  - A seed's effect at O1 predicts its effect at O2.
- **NN5 (MLP / LSTM / S4D): the prediction does not show.** The ratio is below 1
  (0.42–0.68). Under aliasing the covariate effect is ≈ 0 and stable.
- **Consequence: the claim is reworded everywhere.**
  - Non-identification *permits* seed dependence; it does not force it.
  - The sharp prediction is the on-phase/off-phase contrast (point 2), which is
    confirmed.
- **Stride 7 without covariates is very stable:** WRMSSE 1.348–1.381, shift −2
  in all 6 runs. This is now stated in the paper.
- **Queued:** fast families to 10 seeds on the headline cells; Mamba to 5.

### 4. Stride 5 vs 7 is confounded twice
**Mostly in place; one cell added.**
- `max_windows` subsamples to the stride-7 window count. At a fixed 10 epochs and
  the same batch size, that also matches the gradient steps.
- The existing count-matched cells covered covariates only. **Added**
  `stride_s5_nocov_cm`, because the stride effect is measured without
  covariates.
- The stride-1 cells (`stride_s1_*`) already exist and are queued.
- The aligned control (point 2) is itself a count-free answer: the same weights,
  with only the phase changed.

### 5. Restore the Diebold–Mariano test
**Accepted as framing. Done in the docs.**
- The thesis already explains the structural mismatch: DM on bottom-level errors
  ignores the 11 aggregate levels.
- **Added** the per-level breakdown:
  - item levels L10–12: stride 7 vs 5 differ by 6% (0.837 vs 0.790);
  - the store total differs 2× (1.59 vs 0.82).
- So aliasing is an aggregate-seasonality failure, which bottom-level tests miss.
- **To do:** report the bottom-level DM result next to the per-level table in the
  paper.

## Theory refinements

- **Connectedness.**
  - **Accepted.** Cite Bose's connectedness, Searle's *Linear Models for
    Unbalanced Data*, and Weeks & Williams (1964, *Technometrics*).
  - The AKM connected-set identification in labour economics is a familiar
    modern instance.
  - **To do:** add these to `refs.bib` (verify the bibliographic details).
- **Zero-init and AdamW.**
  - **Disputed in part.** The per-slot output biases (`self.head`, the default
    `nn.Linear`) are *randomly* initialised. So the free directions start out
    seed-dependent even though the covariate head is zero-init.
  - AdamW's diagonal preconditioning does not preserve null-space components, so
    the minimum-norm argument for gradient descent does not carry over.
  - Weight decay is 1e-4 on every parameter at lr 1e-3, which is a negligible
    pull over 10 epochs.
  - The review's co-adaptation point stands.
  - **Corollary reworded** to "set by the optimisation path (random bias init,
    adaptive preconditioning, co-adaptation with the backbone), not by data".
  - **Optional ablation:** zero-initialise the per-slot biases and see whether
    the M5 seed dependence shrinks.
- **Phase shifts wrap.**
  - **Accepted, and fixed.** The training log scanned −6…6, so the "+4" for
    seed 7 at O1 is −3 mod 7.
  - The correct stride-7 + covariates shifts are:
    - seed 42: −3 / −3;
    - seed 1: −2 / −2;
    - seed 7: −3 / −2.
  - The aggregator already used ±3. `train_stage1.py` now also writes
    `best_shift_mod7`.
  - **The review's hypothesis is not supported.** It proposed that the harmful
    seeds get one extra day of rotation, but seed 1 is harmful at −2 and seed 7
    is helpful at −3 (O1).
- **Partial aliasing.**
  - **Accepted.** The rotation claim is restricted to g = P.
  - Partial aliasing cannot occur on the daily data (P = 7 is prime).
  - Caveat to add: stride 5 shares a factor with 365 (yearly). That is
    irrelevant with a 56-day context, but worth a sentence.
- **Wording.** 0.357 → 0.390 is now "+9%". Fixed.

## Detection test
**To do; the next coding item.**
- The fingerprint is an argmax with no null distribution.
- **Plan: a phase-stratified backtest.**
  - Use `predict_at` from P consecutive issue days.
  - Test whether error varies with the issue day's residue mod P, using a
    permutation null over residues.
  - Calibrate size and power on the synthetic grid.
- **Then:** audit N-BEATS (neuralforecast step size) and the clustered LSTM with
  it.

## Framing
**Accepted.**
- Lead with the deployment risk; the aligned control now carries it.
- Put the reconciliation artefact in the paper as the motivating example.
- Multiple seasonalities: the coprime electricity strides 23 and 25 are also
  coprime to 168; 24, 12 and 8 are not.
- Narrow the paper's scope.
- arXiv preprint: the user's decision.

## Run-queue order
**Adopted.** See `PROGRESS_AND_TODO.md` §2.

# Response to the 17 December review

The review read the 19-page draft from before the figures were added.

| Point | Verdict | Action |
|---|---|---|
| 1. Novelty vs Saleem et al. | Accepted | Comparison table and an explicit "mechanism and identifiability, not discovery" statement in Related work. Title changed as suggested. |
| 2a. Prop. 1 needs H >= P | Correct | Condition added to statement and proof. All experiments satisfy it. |
| 2b. Prop. 2 needs H >= g | Correct | Condition added, and the component count for H < g. Tested for every P <= 24. |
| 3. What are the 15 covariates? | Accepted | Listed. Prop. 2 extends to the full linear design; `scripts/identifiability_check.py` confirms an excess of exactly g - 1 on the real calendars. |
| 4. More validation | Open | No new runs. Multi-store and a held-back window were ruled out earlier by the author. Weekday-only covariates are a new listed limitation. |
| 5. Reproducibility | Partly done | Settings appendix, detection procedure, availability statement; internal paths removed. The public repository link is the author's decision. |
| 6. Figures | Done | Two of the three suggested figures already existed; the slot-by-phase graph was added. |
| Coprime is not always best | Correct | Recommendations now depend on deployment. Our aligned stride-7 cell is the best no-covariate cell in all four families. |

Found while checking, not raised by the review:
- The paper listed a stride-14 cell on M5. It was never run there (only on NN5). Removed.
- The abstract said aliased strides are "defaults" of popular tools; the library table says none is. Reworded.
- The conclusion said a coprime stride has "no cost"; without covariates the aligned model is better. Reworded.
