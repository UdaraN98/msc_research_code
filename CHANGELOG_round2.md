# Changelog: revision round 2 (20 Dec 2026)

This log covers the "Revision brief, round 2" for `paper/main.tex`. The same
number and claim fixes are mirrored in `thesis/chapters/ch05_stride_aliasing.tex`,
`ch01_introduction.tex` and `ch04_baselines_ssms.tex` (table width only).
No model was retrained. Every changed number was recomputed from saved results.

## Changed numbers

Format: `location | old → new | source file`.

| Location | Old → new | Source |
|---|---|---|
| Abstract | (no run count) → none added; "Pre-specified tests ... confirm all 24 predictions" → names the three held-out sets and what was tested | `artifacts/stride_study/review_experiments.md` |
| Contribution 1 | 672 trained models → 671 | `artifacts/stride_study/surgery.md` (regenerated) |
| §5.4 text | "in all 672 runs" → 671 runs analysed, of 672 planned; one excluded | `artifacts/stride_study/surgery/surgery_*.csv`, `surgery/log2_CA_1_CA_2_CA_3.txt` |
| §5.4 Table (tab:surgery), MLP stride 7, variance removed | 87% → 84% | `surgery.md` (0.867 → 0.843) |
| §5.4 Table (tab:surgery), MLP stride 7, r(change, effect) | −0.85 → −0.86 | `surgery.md` (−0.852 → −0.856) |
| §5.4 bullet 2 | 87% → 84%; r = −0.85 → −0.86 | `surgery.md` |
| §5.4 new "Runs" paragraph | new: 168 per family; reproduction difference < 0.02 unit sales (max 0.0179); WRMSSE within 3×10⁻⁴ of saved (max 2.65×10⁻⁴); excluded run difference 0.022 | `surgery/surgery_*.csv` (`reproduce_max_diff`, `wrmsse` vs `wrmsse_saved`), `surgery/log2_CA_1_CA_2_CA_3.txt` |
| §5.4 Mamba switch-off | "recovers on average 38% of the damage" → "38% of the summed damage" in the four harmed runs; per-run 52/48/35/10% in new Appendix (tab:switchoff) | `artifacts/mechanism/summary.csv` (0.350 / 0.926 = 0.379; mean of shares 0.364) |
| §5.2 stride-5 test | "sign test p = 0.002" (ten (origin, seed) pairs) → seed as unit: 5 of 5, one-sided p = 0.031, two-sided p = 0.063; pooled over five families 25 of 25, one-sided p = 3×10⁻⁸ | `stage1_summary.json` under `artifacts/stride`, `artifacts/stride_cuda`, `artifacts/review_runs/runs` (loaded with `scripts/confirmatory_check.load`; exact binomial) |
| §5.5 NN5 on/off-phase | 55–90% → 56–91% | `tab:nn5-phase` values; per-run `by_issue` in NN5 `stage1_summary.json` (ratio of means: PatchTST cov 56.4%, LSTM no-cov 91.4%) |
| §6 Detection | "about 0.6 against 1.1–1.2 RMSSE" → adds "for the MLP, LSTM and S4D and 0.93–0.94 for PatchTST" | `tab:nn5-phase` (PatchTST 0.941 / 0.928) |

## Numbers checked and left unchanged

| Location | Value | Recomputed | Source |
|---|---|---|---|
| §5.7 stores bullet | aligned beats stride 5 "by 0.13–0.28" | store-mean differences 0.128 (PatchTST), 0.129 (LSTM), 0.145 (MLP), 0.282 (S4D); Mamba CA_1 0.243. The brief's 0.12–0.29 comes from differencing the two-decimal entries of Table 9a. | run index, seeds 42/1/7, O1+O2 |
| §5.7 stores bullet | with covariates "−0.01 to −0.02" | −0.009 to −0.024 | same |
| tab:surgery, PatchTST stride 5 | −0.17 (0.008) | all runs: −0.174 (0.008). `surgery.md` gives −0.176 (0.010) because it lacks the excluded run. Kept the all-runs value; the caption now says so. | run index; `surgery.md` |
| tab:surgery, all other entries | as printed | match `surgery.md` after de-duplication | `surgery.md` |
| Abstract "four of the five families", "every family", "up to 1.9 WRMSSE", "every store" | as printed | Table 9b means (+0.36, +0.17, +0.07, −0.05, +0.14); stride-5 all negative; S4D max change 1.924; ten of ten stores (Mamba three of three) | Tables 9a/9b, `surgery.md` |
| 24 confirmatory tests, Holm p = 0.023 | as printed | 16 tests at p = 1/1024 and 8 at 1/512; Holm-adjusted 0.0234 for all | `review_experiments.md` |
| Other tests over (origin, seed) pairs | none left | The remaining tests use seeds at one window (NN5/electricity O3) or stores; the "all ten pairs" statements are descriptive counts with no p-value | `paper/main.tex` |

## Data defect found and fixed (affects `surgery.md`)

- `scripts/surgery_summary.py` de-duplicated on the run path. One MLP run
  (CA_1, O1, s7_cov, seed 42) is stored under both `artifacts/stride` and
  `artifacts/stride_cuda` with identical forecasts, so it was counted twice.
  The script now de-duplicates on (store, model, origin, cell, seed), as the
  paper's hardware paragraph promises.
- Effect on `surgery.md`:
  - 672 → 671 runs;
  - MLP s7_cov, CA_1: mean before 0.178 → 0.176, SD before 0.162 → 0.160,
    mean after −0.470 → −0.472, SD after 0.059 → 0.063, variance removed
    0.867 → 0.843;
  - correlation table: runs 75 → 74, r −0.852 → −0.856.
- Run breakdown (brief B1):
  - Planned per family: 9 stores × 3 seeds × 2 windows × 2 strides = 108;
    CA_1 5 seeds × 4 windows × 2 strides = 40; weekday-only 5 seeds × 2 windows
    × 2 strides = 20. That is 168 per family, 672 in all.
  - Actual rows: MLP 169 (one duplicate), LSTM 168, S4D 168, PatchTST 167.
  - Missing run: PatchTST CA_1 s5_cov O1 seed 42 failed reproduction in both
    passes (max diff 2.19×10⁻²). Unique runs: 671.
- The second surgery pass accepted reproduction differences up to 0.0179 unit
  sales (PatchTST). The first pass's tolerance of 2×10⁻³ rejected many PatchTST
  and some LSTM runs. The paper now states the tolerance actually met.

## Text changes (no numbers)

- **A1, tables.**
  - Table 9 is split into 9a (`tab:stores`: WRMSSE and store counts) and 9b
    (`tab:stores-effect`: covariate effect and across-seed SD), with families
    as rows.
  - Table 8 (`tab:m5-families`) and Table 4 (`tab:m5-dispersion`) are now
    `\footnotesize` with `\tabcolsep` 4pt and shorter row labels.
  - Table 2 (`tab:m5-2x2`): `\tabcolsep` 4pt, shorter labels.
  - NN5 table: "none → covariates" moved from the row labels to the caption.
  - Widths come from `scripts/table_widths.py`, an estimator using Computer
    Modern metrics; no TeX is installed here. Every paper table is estimated
    at ≤ 15.7 cm of the 16 cm text width.
  - Thesis tables are fixed the same way; the widest is 15.5 cm with the
    12 pt class.
- **A2.**
  - Abstract: names the three held-out sets and the P1/P2 test.
  - Contribution 2: says that the confirmatory tests replicate the penalty of
    Saleem et al. and that P3–P6 are reported as counts.
  - Pre-specification paragraph: one added sentence.
- **A3.**
  - "External reviews of an earlier draft asked" → "Feedback on an earlier
    draft asked".
  - New section "Declaration of generative AI use", before the references,
    with an `[AUTHOR]` placeholder only.
- **A5.**
  - `\author{[AUTHOR: author list]}`; DOI → `[AUTHOR: insert DOI after minting]`.
  - New: `CITATION.cff`, `.zenodo.json`, README section "Reproducing the
    stride-aliasing paper" (run order), and `scripts/make_anonymous.py`.
  - The anonymised zip is `report/v5_attachments/paper_anon_overleaf.zip`.
- **A6.** Abstract: `\citep{saleem2026phase}` ([44]) → "Saleem et al., 2026" in
  plain text.
- **B1.** Abstract, contribution 1, §3.3 (two sentences) and §5.4 now present
  the surgery as follows:
  - "training forecasts unchanged" is a correctness check, true by construction;
  - the result is a sensitivity analysis;
  - it explains the seed dependence only for the MLP.
  - Table 1 row: "verified by removing the free component" → "off-phase
    forecasts sensitive to the free component".
- **B2.** New "Scope" paragraph after Proposition 1:
  - the proposition is exact for a linear covariate head shared across slots;
  - MQ-RNN's local MLP and TiDE's temporal decoder are nonlinear, so they are
    not covered exactly.
  - Verified against both papers: MQ-RNN §3.2 shares local-MLP parameters
    across horizons; TiDE §4 applies its temporal decoder, a residual block,
    per step. The abstract now says "linear covariate head".
- **B3.** The paragraph is labelled a heuristic explanation. The slot mean is
  now "the panel-average profile at phase (r+h) mod P", and "nothing moves" is
  now "little in the loss moves".
- **B4.** §5.10 gains a reading via Proposition 1, phrased as "consistent with"
  (MLP gap 0.013); it says the LSTM gap of 0.10 remains.
- **B5.** In §5.2, the Table 3 caption and §5.3, r ≈ 0.99 is now described as
  reproducibility: the training sets differ by four weeks and share the seed's
  initialisation.
- **C1.** The 38% claim is kept and backed by new Appendix C (`tab:switchoff`),
  which states the definition: a ratio of sums over the four harmed runs.
- **C2.** Table 16 caption (`tab:freedirs`): M5's second null direction is the
  event indicator, which equals the sum of the four event-type flags on every
  training day. Electricity's is the hour/weekday dummy constant. No feature
  was dropped.
- **C3.** Time-MoE verified at commit 915bfda4c78a544d62a2bec6ab22948423059236:
  in `main.py`, `--stride` "Defaults to the value of max_length";
  `TimeMoEWindowDataset` sets `stride = window_size`.
  - New bib entry `timemoe2025code`, added to `thesis/refs.bib`, with
    `paper/refs.bib` regenerated by `scripts/paper_bib.py`. Regeneration also
    dropped three stale entries that were never cited.
  - Added a caveat that the model is decoder-only.
- **C5.** "better even than stride 1" → "in the three families with a stride-1
  run (MLP, LSTM and S4D)"; same in the Recommendations section.
- **C7.** Title unchanged; `[AUTHOR]` note added under `\maketitle` (and as a
  source comment).
- Macro: `\todo` → `\authornote` (`[AUTHOR: ...]` in red). No `TODO` or `??`
  remains in the paper.

## Not done here

- **PDFs were not compiled.** No LaTeX is installed, and the one authorised
  Tectonic run was used on 15 Dec. "No Overfull \hbox for any table" is
  verified only by the width estimator. The Overleaf log must confirm it.
- **Release tag.** Not created, because it needs a commit; see the summary.
- **Git history.** Not rewritten (as instructed).
