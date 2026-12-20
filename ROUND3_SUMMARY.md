# Round 3 summary: IJF conversion of the main paper (20 Dec 2026)

Full change log: `CHANGELOG_round3.md`. No deep model was retrained, and no
previously reported number changed. The thesis is not mirrored in this round.

## What changed

| Item | Done | Notes |
|---|---|---|
| I1 benchmarks | yes | M5 seasonal naive + ETS on 10 stores × O1/O2 (`scripts/simple_benchmarks.py`); rows in Table 9; sentences in the abstract, §1, §5.7; NN5 and electricity seasonal-naive reference rows (Table 6, appendix Table 12) and sentences; new limitation bullet |
| I2 abstract | yes | Supplied text, with four corrections from checking it against the tables (changelog); benchmark clause added. 260 words |
| I3 implications | yes | End of §1 |
| I4 appendices | yes | Formal test, surgery runs, Table 12 moved; Figure 8 stays; pointers left |
| I5 wording | yes | "All five"; MLP 87% → 84% and r −0.85 → −0.86 explained (one duplicated run) |
| I6 declarations | placeholders | The Software and GenAI texts "from the chat" were not in the brief |
| I7 elsarticle | yes | `preprint,review,12pt,authoryear`; `elsarticle-harv`; 6 keywords; figures already PDF; title-page notes hidden in the submission build |
| I8 anonymised | yes, from source | `scripts/make_anonymous.py`; no PDF compiled, so the PDF text was not searched |
| I9 supplement | yes | `report/v5_attachments/supplement_anon.zip`, 247 files, no data |
| D checks | partly | No TODO / `??` / placeholders; braces, environments, refs, labels, citations OK; all tables ≤ 15.7 cm of 16 cm at 12 pt (estimate). **Not compiled**: no TeX on this Mac |

Packages rebuilt in `report/v5_attachments/`:
- `paper_overleaf.zip` (named);
- `paper_anon_overleaf.zip`;
- `supplement_anon.zip`.

## Benchmark results (M5, WRMSSE, 10 stores × O1/O2)

| Method | Mean | Store means |
|---|---|---|
| Seasonal naive | 0.976 | 0.71–1.62 |
| ETS (AutoETS, season 7) | 0.779 | 0.59–1.39 |
| Deep, stride 7 (aliased) | 1.15–1.58 | — |
| Deep, stride 5, no covariates | 0.84–1.03 | — |
| Deep, stride 5, covariates | 0.71–0.75 | — |

- Both benchmarks beat the aliased model of every family in at least 9 of 10
  stores. Seasonal naive loses only in WI_2. Mamba: 3 of 3.
- ETS beats every coprime model without covariates in 9 of 10 stores.
- Coprime models with covariates beat ETS on average, but ETS wins in 5 of 10
  stores (S4D: 7).
- NN5: seasonal naive scores 0.671. It beats every aliased model
  (0.90–1.18) and loses to every coprime model with covariates (0.60–0.66).
- Electricity: seasonal naive scores 0.56–0.58. No coprime deep model beats it
  (the best is PatchTST at 0.59–0.61).

**What this weakens.** The stride comparisons are untouched. The deep models
are not competitive forecasters in absolute terms: they are roughly even with
ETS on M5 and worse than seasonal naive on electricity. The paper now says so
in §5.9 and in the limitations.

## Abstract claims checked against the tables

| Claim | Where it is checked |
|---|---|
| Aliased model ≈ correct model from the trained phase | P4 holds in 114/122 cases; on-phase bullet in §5.9 |
| Predictable shift on daily data | 93/93 M5 store-family-window cases; NN5 every run for MLP/LSTM/S4D, PatchTST 71–96% |
| Covariates worse on average in 4 of 5 families | Table 9b, stride-7 effects +0.36, +0.17, +0.07, −0.05, +0.14 |
| Covariates helped every family at a coprime stride | Table 9b, stride-5 column, all negative |
| Error concentrated in aggregates | Table 11: total-level ratio 1.51–3.33, item level 1.03–1.07 |
| Benchmarks beat aliased models in ≥ 9 of 10 stores | `simple_benchmarks.csv` against the deep store means (changelog) |

## Open [AUTHOR] items

1. Author list and affiliation (title page).
2. Title wording: "Cannot Repair" vs "Do Not Reliably Repair".
3. Software paragraph (§4): text is in; fill in the Claude model and version, and any other tool used.
4. GenAI declaration: done (supplied text).
5. Competing interests, funding, CRediT.
6. Zenodo DOI. Minting it under your name would de-anonymise the review copy,
   so it goes in the named version only.
7. Anonymised repository link (e.g. anonymous.4open.science).
8. Keywords against the IJF list.
9. Abstract word limit and other limits. The IJF guide could not be fetched;
   the abstract is 260 words.
10. Data and code availability wording against the IJF policy.
11. The repo has no LICENSE file.
12. Compile both builds, and search the anonymised PDF text for the author's
    name.

## Not done

- The thesis is not updated for round 3.
- No PDF was compiled.

## Round 3b (review of revision 3)

See the "Round 3b" section of `CHANGELOG_round3.md`.
- Formatting: run-in heading periods, "Appendix Appendix", table placement,
  Table 13, bibliography punctuation, and the title-page comma and note.
- Software and generative-AI texts pasted in.
- On-phase vs ETS sentences added, with store counts: 7–8 of 10 without
  covariates, 5–6 of 10 with them.
- Electricity framing added at the start of §5.9.
