# Round-2 revision: one-page summary (20 Dec 2026)

The full log, with every number's source file, is in `CHANGELOG_round2.md`.

## What changed

- **Tables (A1).**
  - Table 9 is split into 9a (WRMSSE and store counts) and 9b (covariate
    effect and seed SD).
  - Tables 2, 4 and 8 and the NN5 table are narrowed.
  - By the Computer-Modern width estimator (`scripts/table_widths.py`), every
    paper table now fits the 16 cm text width. This is not yet confirmed by a
    LaTeX log.
- **Framing (A2, B1, B2, B3).**
  - The abstract and contributions say what the held-out tests test: aliased
    worse than coprime (P1/P2), which replicates Saleem et al.
  - The surgery is a sensitivity analysis. Unchanged training forecasts are a
    by-construction check.
  - The scope of Proposition 1 is stated: exact for a linear shared covariate
    head, not for MQ-RNN's or TiDE's nonlinear shared heads.
  - The §3.2 argument is labelled heuristic.
- **Statistics (A4).** The stride-5 sign test now uses the seed as the unit:
  5/5, one-sided p = 0.031; pooled across five families 25/25, p = 3×10⁻⁸.
- **Consistency (C1–C5).**
  - New Appendix C table for the Mamba switch-off (38%).
  - Table 16 caption explains M5's second null direction (event indicator =
    sum of the event-type flags).
  - Time-MoE claim cited at a repository commit.
  - NN5 percentages and the PatchTST detection numbers corrected.
  - The "stride 1" comparison is limited to the three families that have a
    stride-1 run.
- **Packaging (A3, A5, A6).**
  - Added `[AUTHOR]` author list, a declaration of generative AI use, and the
    DOI placeholder.
  - Added `CITATION.cff`, `.zenodo.json`, a README run order, and
    `scripts/make_anonymous.py`, which produces
    `report/v5_attachments/paper_anon_overleaf.zip`.
  - Named zips rebuilt: `paper_overleaf.zip`, `thesis_overleaf.zip`.
- **Thesis.** The same fixes are mirrored in ch01, ch04 and ch05.

## Claims that are now weaker

1. The surgery no longer "verifies" or "confirms" the corollary. It is
   *consistent with* it, and it explains most of the seed dependence only for
   the MLP (84%, not 87%).
2. The held-out confirmations test the replicated penalty (P1/P2), not the
   paper's new predictions; P3–P6 are counts.
3. Proposition 1 is exact only for linear shared covariate heads.
4. The cross-window correlation (r ≈ 0.99) shows reproducibility, not
   generalisation to different data.
5. The stride-5 sign test on CA_1 Mamba alone is p = 0.031 (one-sided), not
   0.002.
6. The "aligned beats stride 1" claim covers three families, not five.

## Numbers that changed

| Where | Old → new |
|---|---|
| Surgery run count (contribution 1, §5.4) | 672 → 671 (one double-counted MLP run; one PatchTST run excluded) |
| MLP variance removed (tab:surgery, §5.4) | 87% → 84% |
| MLP r(change, effect) | −0.85 → −0.86 |
| §5.2 stride-5 sign test | p = 0.002 → p = 0.031 (seed unit), p = 3×10⁻⁸ (25 seeds pooled) |
| NN5 off-phase error rise (§5.5) | 55–90% → 56–91% |
| §6 detection | "0.6 against 1.1–1.2" → adds "0.93–0.94 for PatchTST" |
| `artifacts/stride_study/surgery.md` | regenerated after the de-duplication fix |

Checked and unchanged:
- "0.13–0.28" (recomputed 0.128–0.282);
- every abstract number;
- the 24 confirmatory p-values (Holm 0.0234).

## Open [AUTHOR] items

1. Author list (`\author`, `CITATION.cff`, `.zenodo.json`).
2. Title: consider "Do Not Reliably Repair" instead of "Cannot Repair".
3. Declaration of generative AI use: complete per the journal's guide for
   authors.
4. DOI: mint on Zenodo from a release tag, then insert it in the paper and
   `CITATION.cff`.
5. Licence: the repository has **no LICENSE file**. Zenodo and CFF need one.
6. Anonymised mirror link, for double-blind review.
7. Compile both PDFs on Overleaf. Check the log for "Overfull \hbox" and for
   undefined references; neither could be run here.
8. The abstract is now 312 words; check the journal's limit.
9. Thesis ch01 still has `\todo{Update with submission or preprint details.}`.

## Author identity found in the repository (not changed)

- **Working tree.** The author's name or user name appears in:
  - `README.md` (line 5, PGDip byline);
  - `thesis/main.tex` (`\author`);
  - `report/supervision_report*.tex` (4 files: name and e-mail);
  - `report/email_draft_v4.md` and `report/email_draft_v5.md` (first name);
  - the repository URL in `paper/main.tex`, `thesis/chapters/ch01_introduction.tex`
    and `REVIEW_RESPONSE.md`;
  - an absolute home-directory path in `scripts/audit_nbeats_grid.sh`.
- **Configs:** none found.
- **Git history:**
  - authors are "UdaraN98" (107 commits) and the full name (2 commits), both
    with a personal e-mail;
  - committers include "GitHub".
  - History was not rewritten. A double-blind mirror needs a fresh repository
    without this history.
