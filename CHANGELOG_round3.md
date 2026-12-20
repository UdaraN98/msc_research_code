# Changelog: round 3, IJF conversion (20 Dec 2026)

This round covers the "IJF conversion brief (round 3)" for `paper/main.tex`.

- No deep model was retrained.
- The new numbers come from CPU-only benchmarks (I1) or from saved run summaries.
- Format of the number log: `location | old → new | source file`.
- The thesis is **not** mirrored in this round.

## Numbers added or changed

| Location | Old → new | Source |
|---|---|---|
| Table 9 (`tab:stores`), new rows | new: seasonal naive 0.98 [store means 0.71, 1.62]; ETS 0.78 [0.59, 1.39]. Mean over 10 stores × windows O1/O2 (20 store-windows; per-window range 0.653–1.657 and 0.552–1.420) | `artifacts/stride_study/simple_benchmarks.csv` (`scripts/simple_benchmarks.py`) |
| §5.7, introduction, abstract | new benchmark sentences (see the I1 section below) | same, compared with the deep store means of seeds 42/1/7 |
| Limitations | new bullet "Absolute accuracy" | same, and the electricity summaries |
| Table 6 (`tab:nn5`), new reference row | new: seasonal naive (lag 7) 0.671 RMSSE (O1 0.7585, O2 0.5834, mean) | `snaive_mean_rmsse` in every NN5 `stage1_summary.json`; identical across runs within a window |
| Table 12 (`tab:elec`, now in the appendix), new reference rows | new: seasonal naive (lag 24) on the same issue-hour groups. Trained / other hours: stride 8: 0.579 / 0.568; stride 12: 0.562 / 0.570; stride 24: 0.572 / 0.569 | `issue_hour_table[*].snaive_mean_rmsse` in the electricity summaries. The per-hour mean uses the same aggregation as the table's deep-model entries (checked: MLP s24 no-cov 0.667 / 0.937 reproduced) |
| Electricity and NN5 text | new sentences comparing with seasonal naive | same |

No previously reported number changed in this round.

## Changes carried from round 2 (I5): why the MLP surgery figures moved

- `scripts/surgery_summary.py` de-duplicated runs by path. One MLP run (CA_1,
  O1, s7_cov, seed 42) is stored under both `artifacts/stride` and
  `artifacts/stride_cuda` with identical forecasts, so it was counted twice.
  - This gave the O1 window of seed 42 double weight in that seed's
    O1+O2 average.
  - It also added one row to the correlation over runs.
- De-duplicating on (store, model, origin, cell, seed) changes:
  - variance removed: 0.867 → 0.843 (87% → 84%);
  - r(change, effect): −0.852 → −0.856 (−0.85 → −0.86);
  - run count: 672 → 671.
- Source: `artifacts/stride_study/surgery.md`. Details are in
  `CHANGELOG_round2.md`.

## I1: benchmark results and the sentences they produced

Method (`scripts/simple_benchmarks.py`):
- item-level forecasts, fitted on all sales up to the issue day (train + val
  of `rolling_origin_split`), clipped at 0, aggregated with each store's S
  matrix and scored by the same `compute_wrmsse` with the same weights and
  scales as the deep models;
- seasonal naive = value on the same weekday in the last observed week;
- ETS = `statsforecast` `AutoETS(season_length=7)`. Items with fewer than 21
  days of history fall back to seasonal naive: at most 10 per store-window,
  44 in total;
- check: re-scoring saved deep forecasts with the same code reproduced their
  saved WRMSSE exactly (CA_1 0.58935, TX_2 1.679376).

Results (store means over O1 and O2; deep models also averaged over seeds 42/1/7):

| Store | Seasonal naive | ETS |
|---|---|---|
| CA_1 | 0.846 | 0.590 |
| CA_2 | 1.045 | 0.916 |
| CA_3 | 0.710 | 0.615 |
| CA_4 | 0.972 | 0.743 |
| TX_1 | 0.792 | 0.628 |
| TX_2 | 0.746 | 0.600 |
| TX_3 | 0.962 | 0.720 |
| WI_1 | 1.068 | 0.776 |
| WI_2 | 1.615 | 1.394 |
| WI_3 | 1.006 | 0.805 |
| Mean | 0.976 | 0.779 |

Stores (of 10; Mamba of 3) in which the benchmark beats the deep model:

| Deep cell | Seasonal naive | ETS |
|---|---|---|
| Stride 7, no cov. | 9 in every family (only WI_2 lost); Mamba 3/3 | 9–10; Mamba 3/3 |
| Stride 7, cov. | 9 in every family; Mamba 3/3 | 9–10; Mamba 3/3 |
| Aligned stride 7, no cov. | 0 | 2–3 |
| Aligned stride 7, cov. | 0 | 4–5 |
| Stride 5, no cov. | 2 (S4D 7; Mamba 1/3) | 9 in every family; Mamba 3/3 |
| Stride 5, cov. (deep means 0.708–0.750) | 0 | 5 (S4D 7; Mamba 2/3) |

Sentences added:
- Abstract: "On M5, weekly seasonal naive and exponential smoothing forecasts,
  which need no training windows, were more accurate than the aliased models in
  at least nine of ten stores."
- §1 Implications for practice: "The cost is large: on M5, weekly seasonal
  naive and ETS forecasts beat the aliased model of every family in at least
  nine of ten stores, while coprime models with covariates are better than ETS
  on average but not in every store."
- §5.7, new bullet "Simple benchmarks beat the aliased models".
- §5.5 (NN5): "Weekly seasonal naive (0.671) beats every aliased model and
  loses to every coprime model with covariates." (aliased 0.896–1.184;
  coprime with covariates 0.596–0.657.)
- §5.9 (electricity), new bullet "Seasonal naive is hard to beat here".
  Seasonal naive gives 0.56–0.58; no coprime model beats it (PatchTST
  0.585–0.611, MLP 0.65–0.67, LSTM 0.72, Mamba 0.665, S4D 0.94–0.97). Only
  some aliased PatchTST models do, from their trained hours.
- Limitations, new bullet "Absolute accuracy".

What this weakens: on M5 the coprime deep models with covariates are not
clearly better than ETS (better on average, ETS wins in about half the
stores). On electricity no deep model in our setup beats seasonal naive. The
paper's claims are about strides within a family, and they are unaffected, but
the models are not competitive forecasters on electricity.

## Text and structure

- **I2, abstract.** Replaced with the supplied text, with these changes after
  checking it against the tables:
  - "a calendar-covariate head" → "a **linear** calendar-covariate head".
    Proposition 1 is exact only for a linear head (round 2, B2).
  - "a model trained one window per week forecasts as well as a correctly
    trained model from the weekday it was trained on, and shifts the weekly
    pattern by a predictable number of days when used from any other weekday"
    → "a model trained on one window per seasonal period forecasts as well as a
    correctly trained model from the phase it was trained on. On the daily data
    it shifts the weekly pattern by a predictable number of days ...".
    Reason: the sentence covers electricity, where the stride is per day, not
    per week, and where the paper states that the exact rotation does not hold.
  - "Adding calendar covariates made these models worse on average in four of
    five families" → "**On M5**, adding ...".
    - The four-of-five and helped-every-family statements are ten-store M5
      results (Table 9b).
    - On NN5, covariates slightly help the aliased models (Table 6).
    - On electricity they change coprime models by less than 0.003.
  - "nearly invisible at the item level" → "much smaller at the item level".
    Table 11 gives a stride-7 / stride-5 ratio of 1.03–1.07 at the item level,
    i.e. a 3–7% penalty, which is small but visible.
  - A benchmark clause is added (I1); see above. The abstract is now 260
    words (`[AUTHOR]`: the IJF limit could not be checked).
  - Unchanged and checked:
    - "five model families" (M5: five; electricity: five; NN5: four);
    - "helped every family when the stride shared no factor" (Table 9b,
      stride 5: all negative);
    - "concentrated in aggregates" (Table 11).
- **I3.** New paragraph "Implications for practice" at the end of §1. It
  summarises Table 15 and the two-step check of §6.
- **I4.** Moved to appendices, with a one-sentence pointer left at each place:
  - §6 "A formal test" through "Procedure" → Appendix "Formal test for stride
    aliasing" (`app:formaltest`). §6 keeps "The practical check".
  - §5.4 "Runs" paragraph → Appendix "Runs in the null-space surgery"
    (`app:surgeryruns`).
  - Table 12 (`tab:elec`) → Appendix "Electricity by issue hour"
    (`app:electable`). Figure 8 stays in §5.9, and its caption points to the
    appendix table.
- **I5.** §3.3: "All four of our model families use the same design" → "All
  five".
- **I6, declarations.**
  - Added "Software" paragraph after "Hardware" in §4. The text "from the chat"
    was not included in the brief, so it is an `[AUTHOR]` placeholder that
    lists what `uv.lock` pins.
  - Added "Declaration of generative AI and AI-assisted technologies in the
    manuscript preparation process" before the references. Its text was also
    not included, so it is a placeholder that quotes Elsevier's standard form.
  - Added placeholders for competing interest, funding and the CRediT
    statement. These three are dropped in the anonymised build.
  - Renamed "Code and data availability" to "Data and code availability" and
    added an `[AUTHOR]` check.
- **I7, elsarticle.**
  - Class options: `\documentclass[preprint,review,12pt,authoryear]{elsarticle}`
    with `\journal{International Journal of Forecasting}`.
  - `frontmatter` contains the title, author and affiliation, the abstract and
    a `keyword` block. The keywords are Window sampling, Seasonality, Calendar
    covariates, Identifiability, Deep learning and Hierarchical forecasting,
    with an `[AUTHOR]` check against the IJF preferred list.
  - Bibliography style is `elsarticle-harv`, with the `.bst` copied from CTAN
    into `paper/`. The class loads natbib with `round,authoryear`.
  - Fourteen textual citations converted to `\citet`, e.g. "Saleem et
    al.~\citep{}" → `\citet{}`, plus Hewamalage et al., Ben Taieb et al.,
    Zhang, and "in the sense of", "with" and "beyond" + citation.
  - `geometry` is kept at 2.5 cm margins. elsarticle's `preprint` layout would
    otherwise give a text width of about 13.7 cm.
  - Tables re-checked at 12 pt with
    `scripts/table_widths.py --class-pt 12`. Tables 4 and 8 now use
    `\tabcolsep` 3 pt, and Appendix Table C has shorter headers. All tables are
    estimated at ≤ 15.7 cm of 16 cm.
  - Build flags `\ifsubmission` and `\ifanonymous`. The submission build drops
    the red `[AUTHOR]` notes on the title page; the anonymised build also drops
    the author block and the identifying declarations.
  - All figures were already PDF.
- **I8.**
  - `scripts/make_anonymous.py` was rewritten for the new structure. It:
    - sets both flags;
    - replaces the repository URL with `[AUTHOR: anonymised link]`;
    - blanks the PDF metadata through `\hypersetup`;
    - checks the sources and figure PDFs for identifying strings.
  - There are no acknowledgements in the paper.
  - The compiled PDF text could not be searched, because no PDF was compiled.
- **I9.**
  - `scripts/make_supplement.py` writes
    `report/v5_attachments/supplement_anon.zip`, using `supplement/README.md`
    as the archive README (run order, environment, M5 download from Kaggle).
  - Included: the code, configs, tests, environment files, and the
    pre-specification and summary results. The git-ignored result CSVs are
    added explicitly, with absolute paths made relative.
  - Excluded: all data, the thesis, reports, notes, the secondary paper, the
    two packaging scripts, `scripts/cloud/`, and an old script with a
    home-directory path.
  - Checked for identifying strings.
- **Dependency.** `statsforecast` 2.0.1 was added with `uv add`, changing
  `pyproject.toml` and `uv.lock`.
- **Repository README** (user request after round 3). Top half rewritten as a
  reproduction guide:
  - setup, data download, and evaluation windows;
  - step-by-step commands for the main paper (synthetic study, training,
    benchmarks, tests and tables, theory checks, detection, figures and
    packaging);
  - the secondary paper (baselines, reconciliation study, analysis scripts);
  - repository layout.

  Commands and paths were checked against each script's arguments. The earlier
  work-package notes are kept below a "Project history" heading, marked
  superseded. The old "PGDip" title was replaced.

## Round 3b: review of revision 3 (20 Dec 2026)

### New numbers

Aligned stride-7 models against ETS, M5, 10 stores × O1/O2, seeds 42/1/7.
Sources: `simple_benchmarks.csv` and the run summaries.

| Family | Aligned, no cov.: mean / stores beating ETS | Aligned, cov.: mean / stores beating ETS |
|---|---|---|
| MLP | 0.721 / 8 of 10 | 0.709 / 5 of 10 |
| LSTM | 0.726 / 7 | 0.715 / 5 |
| S4D | 0.744 / 8 | 0.726 / 5 |
| PatchTST | 0.715 / 8 | 0.699 / 6 |
| Mamba (CA_1 only; ETS 0.590) | 0.587 / 1 of 1 | 0.555 / 1 of 1 |

- ETS mean is 0.779.
- CA_2 and TX_2 favour ETS in every case.

Sentences added:
- §5.7, new bullet "On-phase, the same models are competitive".
- §1 "Implications for practice": on-phase models beat ETS on average
  (0.70–0.74 against 0.78), in 7–8 of 10 stores without covariates and 5–6
  with them.
- §5.9, opening: electricity tests partial aliasing, not competitive accuracy.

### Formatting

- Run-in headings: removed the period inside all 38 `\paragraph{...}`.
  elsarticle adds its own.
- "Appendix Appendix C": removed the word before the five `\ref{app:...}`.
  elsarticle's `\ref` prints "Appendix".
- Tables: all 18 changed from `[h]`/`[t]` to `[htbp]`. Each was already next
  to its first mention in the source. With `[h]`, a table that did not fit was
  deferred, and all later tables queued behind it to the end of the document.
- Table 13 (`tab:libraries`):
  - now `tabularx` at `\textwidth`, with ragged-right columns;
  - `\code{SlidingWindow}\allowbreak\code{(stride=...)}` can break;
  - header "Grid anchored at" → "Grid anchor" (defined in the caption);
  - "Default" → "Default stride".
- Bibliography:
  - elsarticle-harv adds a blank after the journal for the volume, so an
    `@article` with no volume prints "Journal ." or a lone ".".
  - The nine such entries (Brigato, Chen, Das, Gao, Gu & Dao, Liang, Löning,
    Sikora, Wen) are now `@misc` with `howpublished`. The fix is in
    `thesis/refs.bib` (the master file), and `paper/refs.bib` was regenerated.
  - Brigato's note is now `{arXiv}:2502.14045`, which prints after a full stop.
- Title page:
  - The affiliation now has organization, city and country. elsarticle puts a
    comma after every field except country, which caused the stray comma.
  - The default build is now the submission build (`\submissiontrue`), so the
    red title note under the abstract is gone. `\submissionfalse` gives a
    draft that still shows it.
- Anonymised build:
  - the author block and the competing-interest, funding and CRediT sections
    are marked `% BEGIN IDENTIFYING` … `% END IDENTIFYING`;
  - `scripts/make_anonymous.py` now deletes these blocks, not only hides them,
    so names filled in later cannot reach the anonymised source.

### Text pasted in

- §4 "Software": the supplied text, with "Section 5.7" as
  `Section~\ref{sec:stores}`. It keeps `[AUTHOR: model and version; add any
  other tool used]`.
- "Declaration of generative AI …": the supplied text. It is kept in the
  anonymised build, since it names no author.
