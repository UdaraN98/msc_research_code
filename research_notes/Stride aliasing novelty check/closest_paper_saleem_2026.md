# Closest prior paper: Saleem, Raza, Anwer & Siddiqui (2026), "Forecast-Origin Phase Support in Periodic Time-Series Learning", MDPI Forecasting 8(6):124

Sources used throughout:
- **[PAPER]** = full published PDF, all 20 pages read (Abstract, Highlights, Sections 1–6, back matter, References 1–28), from https://doi.org/10.3390/forecast8060124 (PDF host: https://mdpi-res.com/d_attachment/forecasting/forecasting-08-00124/article_deploy/forecasting-08-00124.pdf). The MDPI HTML page returned HTTP 403 to automated fetches; the PDF was obtained through the mdpi-res.com attachment URL and its text extracted with macOS PDFKit.
- **[REPO]** = the paper's code repository (ref. [28] in the paper): https://github.com/adilalisaleem/forecast-origin-phase-support
- **[CROSSREF]** = https://api.crossref.org/works/10.3390/forecast8060124
- NOT read: the Supplementary Materials (Tables S1–S10, Figures S1–S2, Data S1) at https://www.mdpi.com/article/10.3390/forecast8060124/s1. Some of their numbers are in [REPO]'s `results/` CSVs.

---

## Q1. Bibliographic facts, access status, earlier versions

### Takeaway
I obtained and read the full text. The paper is a peer-reviewed MDPI *Forecasting* article (received 2 Nov 2026, published 3 Dec 2026). I found no arXiv, SSRN or Preprints.org version. However, the public code repo dates from **27 Sep 2026**. Its README names an earlier, electricity-only manuscript title, which suggests an earlier version submitted elsewhere.

### Cited Findings
- Title: "Forecast-Origin Phase Support in Periodic Time-Series Learning: Evaluation Bias Across Linear, Tree, and Neural Forecasters". *Forecasting* 2026, 8, 124; 20 pages; CC BY 4.0. — [PAPER](https://doi.org/10.3390/forecast8060124)
- Authors and affiliations: Adil Ali Saleem (corresponding), Muhammad Amjad Raza, Humaira Anwer and Hafeez ur Rehman Siddiqui. All four are at the Institute of Computer Science, Khwaja Fareed University of Engineering and IT, Rahim Yar Khan, Pakistan; Raza is also at the University of Lahore. — [CROSSREF](https://api.crossref.org/works/10.3390/forecast8060124)
- Dates: "Received: 2 November 2026; Revised: 30 November 2026; Accepted: 1 December 2026; Published: 3 December 2026". The review cycle took one month. — [PAPER](https://doi.org/10.3390/forecast8060124)
- Keywords: "time-series forecasting; seasonal sampling; forecast evaluation; machine learning; load forecasting; reproducibility". — [PAPER](https://doi.org/10.3390/forecast8060124)
- The repo was created 2026-09-27T12:30Z as a single commit ("Add files via upload"). Its README says it accompanies a manuscript titled "Forecast-origin phase support in electricity load forecasting: model ranking reversals and day-ahead operational consequences", and it contains a script named `run_applied_energy_extension.py`. The RNG seed in that script is `20260927`. — [REPO](https://github.com/adilalisaleem/forecast-origin-phase-support)
- Searches of Crossref, OpenAlex, arXiv and general web found no preprint or conference version. Crossref and OpenAlex list only the MDPI DOI. — [CROSSREF](https://api.crossref.org/works?query.bibliographic=forecast-origin+phase+support); [OpenAlex](https://api.openalex.org/works/doi:10.3390/forecast8060124)
- The paper discloses AI assistance: "Generative artificial intelligence (OpenAI ChatGPT) assisted with drafting and refining parts of the analysis code" (§3.7). The Acknowledgments name "OpenAI ChatGPT (GPT-5.6 Sol; OpenAI)" for language editing and code. — [PAPER](https://doi.org/10.3390/forecast8060124)

### Inferences
- **Earliest public priority date is 27 Sep 2026 (the GitHub repo).** The journal record dates from 2–3 Dec 2026. The repo README already states the core result ("For a seasonal period P and forecast-origin stride q, only P / gcd(q, P) issue-time phases are reachable").
- The different README title and the "applied_energy_extension" script name suggest an earlier electricity-only manuscript, possibly prepared for *Applied Energy*. This is inferred from file names only; I could not confirm a submission.

### Gaps
- I could not confirm whether an earlier manuscript was ever posted publicly. ResearchGate and Google Scholar were not directly queried; WebSearch found nothing.
- The Supplementary Materials were not read.

---

## Q2. Study design: datasets, models, strides, protocol, key numbers

### Takeaway
The study uses univariate, mostly electricity, data with direct multi-output forecasters: NLinear, a feature Ridge, an anchored residual, a seasonal anchor, LightGBM, and a one-hidden-layer MLP. The main contrast is q = P vs q = P+1, scored by sMAPE over every test origin ("all-phase"). Controls cover count-matching, all start phases, issue-time matching, within-zone fitting, and quasi-periodic boundaries.

### Cited Findings
**Datasets (§3.2)** — [PAPER](https://doi.org/10.3390/forecast8060124)
- **GEFCom2012:** 20 hourly load zones; the aggregate zone 21 is excluded "because it contains the held-out geographic zones by construction". This is the main benchmark.
- **Portugal (Monash Electricity Hourly / ElectricityLoadDiagrams20112014):** 12 of 92 zero-free clients (T105…T284).
- **UCI Tetouan:** 3 zones, resampled to 30 min, giving P = 48.
- **Mauna Loa weekly CO2:** 2,284 weeks, nominal P = 52, L = 104, H = 52.
- **Yearly sunspots 1700–2008:** nominal P = 11, L = 22, H = 11. Used as a quasi-periodic boundary case.
- **Simulations:** T = 12,000, L = 168, H = 24, with three scenarios: (A) fixed 24- and 168-step cycles; (B) a non-integer 24.5-step cycle; (C) a cycle drifting from 23.5 to 24.5.

**Models (§3.4)** — [PAPER](https://doi.org/10.3390/forecast8060124)
- **NLinear (Zeng et al.):** last-value normalised multi-output ridge, α = 1e-6 (α = 10 on Tetouan).
- **"Ridge-Norm":** a 77-dimensional feature vector of "sparse seven-day history samples, previous-day and previous-week motifs, and deterministic calendar descriptors", with α = 10.
- **Anchored residual:** s_t = 0.75·y_day + 0.25·y_week, plus a ridge residual shrunk by γ = 0.25.
- **Training-free 75/25 seasonal anchor.**
- **LightGBM:** 40 trees; uses the Ridge-Norm features; predicts the 24th lead only.
- **MLP:** 168→128 ReLU→24; AdamW; exactly 150 gradient updates per fit.
- **Not used:** no RNN, LSTM, SSM, Transformer, TCN or other deep sequence model.

**Strides (§3.3)** — [PAPER](https://doi.org/10.3390/forecast8060124)
- GEFCom and Portugal: q ∈ {1, 6, 8, 12, 24, 25, 168}.
- Tetouan: also q ∈ {48, 49}.
- Mauna Loa: q ∈ {1, 52, 53}.
- Sunspots: q ∈ {11, 12}, with all 11 start phases.
- LightGBM and MLP: q ∈ {1, 24, 25}.

**Protocol** — [PAPER](https://doi.org/10.3390/forecast8060124)
- Each series is split 70% fit / 10% unused buffer / 20% test. The test is scored "at every admissible origin", i.e. test stride 1 ("all-phase").
- Fitting is leave-one-domain-out across zones (Eq. 5, Algorithm 1). A within-zone control is also run (§4.8).
- GEFCom and Portugal use L = 168, H = 24 (direct). Tetouan uses L = 336, H = 48.
- The primary metric is sMAPE; MAE, RMSE, MAPE and WAPE are in the supplement.
- Uncertainty: paired-zone bootstrap (20,000 resamples) plus a 168 h circular moving-block bootstrap (10,000 resamples).
- The training origin starts at the first eligible timestamp. For GEFCom this is "8 January 2004 00:00, so its represented issue hour is midnight" (§4.6).

**Key numbers** — [PAPER](https://doi.org/10.3390/forecast8060124)

GEFCom NLinear 24 h macro sMAPE by stride (§4.1, Fig. 2):

| q | 1 | 6 | 8 | 12 | 24 | 25 |
|---|---|---|---|---|---|---|
| sMAPE (%) | 9.448 | 9.936 | 10.041 | 10.821 | 12.455 | 9.918 |

The seasonal anchor scores 10.694 at every stride. The q = 24 minus q = 1 paired 95% CI at 24 h is [2.588, 3.492].

Table 2, periodic vs coprime (NLinear):

| Dataset | Periodic q | Coprime q | Periodic sMAPE | Coprime sMAPE | Evidence |
|---|---|---|---|---|---|
| GEFCom | 24 | 25 | 12.455 | 9.918 | Δ = 2.537, CI [2.234, 2.863], 20/20 zones |
| Portugal | 24 | 25 | 7.570 | 6.070 | Δ = 1.500, CI [1.281, 1.716], 12/12 clients |
| Tetouan | 48 | 49 | 9.186 | 4.734 | 3/3 zones |
| Mauna Loa | 52 | 53 | 0.729 | 0.306 | Δ = 0.423, CI [0.377, 0.437], 28 vs 28 origins |

Origin counts on GEFCom are 1,122 at q = 24 vs 1,077 at q = 25, a 4.0% difference (§3.1).

Other results:
- **Simulations (Table 3):** Scenario A: q = 1 → 2.106, q = 24 → 9.563, q = 25 → 3.011. Scenario B: 2.102 / 2.887 / 3.000. Scenario C: 2.538 / 3.302 / 3.462. In B and C, q = 24 beats q = 25.
- **Sunspots (Table 4):** the mean q = 11 penalty is +6.816 at α = 0.1 but −0.890 at α = 10. Only 5/11 start phases are worse at α = 10 and 100.
- **Ranking reversal (Table 5):** anchored residual minus NLinear at 24 h is +0.697 under q = 1 but −2.082 under q = 24, with the anchored residual winning all 20 zones.
- **Ridge-Norm vs NLinear (§4.5):** at q = 24, 14.439 vs 12.455; at q = 25, 9.853 vs 9.918.
- **Issue-hour specialisation (§4.6):** a phase-specific q = 24 model beats balanced q = 1 on its matching hour for 23/24 hours at 6 h, 22/24 at 12 h and 21/24 at 24 h. The averaged difference at 24 h is −0.203, CI [−0.502, 0.258].
- **Day-ahead 10:00 issue (Table 6):**

| Training schedule | sMAPE (%) |
|---|---|
| q = 24 midnight (misaligned) | 14.007 |
| Seasonal anchor (no fit) | 13.815 |
| q = 25 | 12.721 |
| q = 1 | 12.049 |
| q = 24 aligned at 10:00 | 12.119 |

  Misaligned minus aligned is +1.888, CI [1.501, 2.230].
- **Within-zone (§4.8):** 24 h sMAPE is 17.701 → 10.240 (q = 24 → 25); with α = 10 it is 14.173 → 9.426.
- **LightGBM (§4.9):** 11.226 / 13.179 / 11.264 for q = 1/24/25.
- **MLP (§4.9):** 9.369 / 12.470 / 9.480 for q = 1/24/25. The q = 24 minus q = 25 difference is 2.990, CI [2.716, 3.276], 20/20 zones.

### Inferences
- The paper already shows that the phenomenon is real, large, not explained by training count, model-agnostic across linear, tree and MLP forecasters, and fixed by a coprime stride. **On those points the planned paper is anticipated.**
- Its GEFCom q-sweep confounds g with training count: q = 6 has 6× fewer windows than q = 1, and q = 12 has 2× more windows than q = 24. Only the q = 24 vs 25 contrast is near-count-matched.

### Gaps
- Exact per-horizon tables for every model and stride (Supplementary Table S2) were not read; the repo CSV `gefcom_stride_macro.csv` was read instead (see Q4).

---

## Q3. Point-by-point coverage of planned claims (a)–(h)

### Takeaway
**Fully covered:** (a).
**Partially covered:** (d) (P = 24 only, confounded with count) and (h) (a reporting/phase-count audit, but no detection diagnostic).
**Not covered:** (b), (c), (e), (f), (g), apart from incidental, uninterpreted evidence relevant to (e) and (c).

### Cited Findings

**(a) gcd(s, P) means contexts end on only P/g phases — FULLY COVERED.**
- §3.1, Eq. (3): N_phase = P / gcd(q, P). The paper adds: "The reachable set is the coset generated by repeatedly adding q in the cyclic group of residues modulo P … This cardinality does not depend on the starting phase t0: changing t0 changes which coset is visited but not its size. Thus, q = P covers one phase, whereas any q coprime with P eventually covers all phases."
- Also in §1: "If successive training origins are separated by q observations, the origin grid repeats after visiting P/gcd(q, P) seasonal phases."
- Fig. 2 annotates the GEFCom strides with "24/24 4/24 3/24 2/24 1/24 24/24 1/24" phases.
- Sources: [PAPER](https://doi.org/10.3390/forecast8060124); the same formula appears in the [REPO](https://github.com/adilalisaleem/forecast-origin-phase-support) README.
- Note: the paper defines phase by the **forecast origin** (the end of the input window), t_k mod P. This is the same quantity as "context end phase".

**(b) Direct multi-step model without calendar inputs encodes seasonality by output position — NOT COVERED.**
- The mechanism is only gestured at. Fig. 4 caption: "NLinear must learn direct mappings from represented phases". §5: "the direct lag map has to estimate the mapping from the phases present in its training sample"; "A model fitted only at midnight and scored at every clock hour must extrapolate across issue phases".
- There is no analysis of output-position encoding, learned weights, or why a direct map fails off-phase.
- Source: [PAPER](https://doi.org/10.3390/forecast8060124)

**(c) Off-phase contexts rotate the seasonal pattern by exactly (T − L) mod g, verified on real data — NOT COVERED.**
- The terms "rotate/rotation" are used only for coprime strides that "rotate through all clock hours" (§1, §6), not for forecast rotation. The paper has no notion of forecast phase shift, circular shift or offset arithmetic.
- The closest analogue is the 10:00 day-ahead experiment (§4.7, Table 6). A model trained only on midnight origins and issued at 10:00 is worse (+1.888 sMAPE) than one trained at 10:00. This is an aggregate error result with no rotation analysis.
- There is no Mamba or SSM, and no M5.
- Source: [PAPER](https://doi.org/10.3390/forecast8060124)

**(d) Monotone dose–response in g at P = 7, 12, 24 — PARTIAL (P = 24 only; not framed as dose–response in g; confounded with count).**
- §3.1: "The broader stride sweep q ∈ {1, 6, 8, 12, 24, 25, 168} is included because it tests progressively restricted daily phase support".
- §4.1 numbers rise monotonically with g: 9.448 (g = 1) → 9.936 (6) → 10.041 (8) → 10.821 (12) → 12.455 (24). Ridge-Norm and DLinear in the repo show the same ordering.
- Other periods (48, 52, 11) are tested only as P vs P+1. **There are no P = 7 or P = 12 experiments.**
- The paper does not separate g from window count in the sweep; it explicitly cautions only about q = 168.
- Sources: [PAPER](https://doi.org/10.3390/forecast8060124); [REPO results/gefcom_stride_macro.csv](https://github.com/adilalisaleem/forecast-origin-phase-support/blob/main/results/gefcom_stride_macro.csv)

**(e) Horizon-aligned known-future calendar covariates are inert at g = P, worse at 1 < g < P, and help only when coprime — NOT COVERED as a claim or experiment.**
- Calendar covariates are never a manipulated factor or discussed. They appear only inside Ridge-Norm ("deterministic calendar descriptors", §3.4) and therefore also in LightGBM.
- However, the repo shows that these are **horizon-aligned known-future calendar features**, and the paper's own numbers fit the planned claim's pattern (see Q4).
- Source: [PAPER](https://doi.org/10.3390/forecast8060124)

**(f) M5 stride × covariate interaction (+20% at stride 7, −31% at stride 5) — NOT COVERED.**
- M5 appears only as a citation about benchmark design: "The M4 and M5 competitions illustrate the sensitivity of rankings to task construction, aggregation, and scoring [13,14]" (§2).
- There is no retail data, no weekly P = 7 experiment, and no WRMSSE.
- Source: [PAPER](https://doi.org/10.3390/forecast8060124)

**(g) Deep sequence models (Mamba/S4 SSMs, LSTM) and hierarchical retail data — NOT COVERED; explicitly left as future work.**
- §5: "long short-term memory (LSTM), temporal convolutional network (TCN), and Transformer models would provide useful additional tests for window-based deep learners. Those extensions … are left for future work."
- SSMs are not mentioned at all.
- The data are not hierarchical. GEFCom's aggregate zone 21 is deliberately excluded, and only univariate leave-one-domain-out fitting is used.
- Source: [PAPER](https://doi.org/10.3390/forecast8060124)

**(h) Model-agnostic detection diagnostic (best circular shift) and expected-offset calculator — PARTIAL at most.**
- The paper's "audit" is a **reporting recommendation plus phase-count arithmetic**. Figure 1 is titled "High-level methodology of the phase-support audit". §6: "Origin stride, starting phase, number of training origins, and resulting phase support should therefore be reported"; also "For multiple, non-integer, or drifting seasonalities, empirical phase coverage should be audited rather than inferred from one nominal period."
- Eq. (3) is a phase-count calculator. There is no expected-offset calculator, i.e. which trained phase a given inference origin maps to and by how much.
- There is no post-hoc diagnostic on forecasts (circular shift or otherwise).
- Source: [PAPER](https://doi.org/10.3390/forecast8060124)

### Inferences
- The planned paper's novelty must rest on four things: (i) the **mechanism**, a positional shortcut plus exact phase rotation; (ii) the **covariate result**, inert, harmful or helpful depending on g; (iii) **deep sequence models (SSM/LSTM) on hierarchical retail M5**; and (iv) the **forecast-level detection diagnostic and offset calculator**.
- The planned paper should cite Saleem et al. for (a) and for its coprime-stride fix, count-matched controls and issue-time alignment result. It should not claim (a) or "the coprime fix" as new.
- The Saleem paper's §4.6–4.7 finding is a useful foil for (c): single-phase training is *good* when deployment is phase-matched. Exact rotation explains both the penalty off-phase and the gain on-phase.

### Gaps
- I cannot rule out that the unread supplement contains mechanism plots, but nothing in the main text refers to such content.

---

## Q4. Calendar / known-future covariates

### Takeaway
The paper never studies covariates. Its "Ridge-Norm" model (and the LightGBM built on it), however, uses horizon-aligned known-future calendar features. In its own repo results, Ridge-Norm's excess error over the calendar-free NLinear grows with g: about +0.7% at g = 1 (q = 1), rising to +16% at g = 24. At the coprime q = 25 it is −0.7%. This pattern is consistent with planned claim (e) but confounded and uninterpreted.

### Cited Findings
- Paper text (§3.4): "A 77-dimensional feature vector φt combines sparse seven-day history samples, previous-day and previous-week motifs, and deterministic calendar descriptors." LightGBM "uses the Ridge-Norm feature representation" (§3.4). The NLinear and MLP models use only the normalised history. — [PAPER](https://doi.org/10.3390/forecast8060124)
- Code, `scripts/run_stride_audit_v2.py`:
  - Calendar columns: `cal = [sin/cos(2π·hour/24), sin/cos(2π·dayofweek/7), weekend]`.
  - Features: `C = cal[t:t+H]` over the forecast-horizon timestamps, and `cf = [C[:,0,:], C[:,-1,:], C.mean(1)]`, i.e. the first, last and mean of the horizon calendar (15 features). These are concatenated with `Z[:,::12]` (14), `Z[:,-24:]` (24) and `Z[:,:24]` (24), giving 77 features.
  - There is no intercept column, and all strides use `tr_orig = np.arange(L, tr_end-H+1, q)`, the same start phase for every q.
  - Source: [REPO](https://github.com/adilalisaleem/forecast-origin-phase-support/blob/main/scripts/run_stride_audit_v2.py)
- Repo `results/gefcom_stride_macro.csv`, 24 h macro sMAPE, Ridge-Norm vs NLinear:

| q (g = gcd(q, 24)) | Ridge-Norm | NLinear | Ridge-Norm vs NLinear |
|---|---|---|---|
| q = 1 (g = 1) | 9.509 | 9.448 | +0.6% |
| q = 6 (g = 6) | 10.263 | 9.936 | +3.3% |
| q = 8 (g = 8) | 10.521 | 10.041 | +4.8% |
| q = 12 (g = 12) | 11.750 | 10.821 | +8.6% |
| q = 24 (g = 24) | 14.439 | 12.455 | +15.9% |
| q = 25 (g = 1) | 9.853 | 9.918 | −0.7% |
| q = 168 | 17.717 | 15.109 | +17.3% |

  DLinear, run in code but not reported in the paper, tracks NLinear closely (e.g. 12.477 at q = 24). — [REPO](https://github.com/adilalisaleem/forecast-origin-phase-support/blob/main/results/gefcom_stride_macro.csv)
- The paper's only interpretation of the Ridge-Norm vs NLinear difference (§4.5): "Ridge-Norm and NLinear also exchange their macro ordering between q = 24 and q = 25 … The latter gap is small and its paired-zone interval crosses zero". The paper does not attribute anything to the calendar features. — [PAPER](https://doi.org/10.3390/forecast8060124)

### Inferences
- **At q = 24 (g = P = 24):** every training horizon starts at the same clock hour, so the hour-of-day sin/cos first/last features are constant across training windows. The horizon mean of a full 24 h cycle is about constant at any stride. With no intercept these constants act as a bias term. At all-phase test time they take unseen values, which plausibly *adds* error rather than being merely inert. Day-of-week features still vary at q = 24.
- **For 1 < g < P:** the hour features take only P/g values.
- **At coprime q = 25:** Ridge-Norm becomes marginally best.

This is qualitatively the planned (e) pattern (no help at g = P, worse for partial aliasing, slight help only when coprime), observed on GEFCom (P = 24) in a published paper's own data. **It is not a clean ablation.** Ridge-Norm also differs from NLinear in its lag features, normalisation (scale-only vs last-value subtraction) and α (10 vs 1e-6), so the gap cannot be attributed to the calendar features. The planned paper could cite this as incidental, consistent external evidence, while noting the confound.
- LightGBM, which also uses these calendar features, still shows the full q = 24 penalty (13.179 vs 11.264 at q = 25). Calendar covariates did not rescue aliasing for a tree model either.

### Gaps
- I did not find a Ridge-Norm ablation without calendar features in the paper or repo, so the calendar contribution cannot be isolated from their data.

---

## Q5. Positional mechanism / phase rotation

### Takeaway
There is no positional mechanism or phase-rotation analysis. The paper's explanation is limited to "extrapolation across issue phases" and a learner needing "direct mappings from represented phases". It explains the anchored-residual robustness by saying the seasonal anchor "carries issue-time structure mechanically".

### Cited Findings
- Fig. 4 caption: "The anchored-residual family is robust to one-phase fitting because the seasonal anchor carries issue-time structure mechanically, whereas NLinear must learn direct mappings from represented phases." — [PAPER](https://doi.org/10.3390/forecast8060124)
- §5: "A model fitted only at midnight and scored at every clock hour must extrapolate across issue phases even when the split itself is perfectly leakage-free." — [PAPER](https://doi.org/10.3390/forecast8060124)
- §4.6: "A one-phase model is not defective or simply undertrained, and it can specialize successfully. Bias arises when that specialized fit is evaluated as though it supported all issue hours." — [PAPER](https://doi.org/10.3390/forecast8060124)
- §4.6 speculates about issue-hour effects without a mechanism: "the morning-gradient explanation is plausible rather than established". — [PAPER](https://doi.org/10.3390/forecast8060124)
- A grep of the full text finds no occurrences of "alias", "shift" (as forecast shift), "covariate", "exogenous", "LSTM" (except future work), "Mamba", "state space" or "hierarch" (except a reference title). — [PAPER](https://doi.org/10.3390/forecast8060124)

### Inferences
- The paper calls the phenomenon "phase support" or "evaluation bias", never "aliasing". The planned paper's "stride aliasing" framing and the exact-rotation result are distinct contributions. The planned paper should still map its terms to Saleem's ("phase support", "origin stride", "issue phase") so reviewers see the relationship.

### Gaps
- None for the main text.

---

## Q6. Stated limitations and future work

### Takeaway
The authors list as limitations: mostly electricity data, a single fixed outer split, single seeds for LightGBM and MLP, untested block-length sensitivity, only three Tetouan domains, and exactness only for fixed integer periods. They list as future work: LSTM, TCN, Transformer, XGBoost, repeated outer origins, probabilistic forecasts, and market-cost validation.

### Cited Findings
- §5: "Most replicated domains are still electricity series … The sunspot and simulation controls show that Equation (3) should not be transferred literally to non-integer or drifting cycles: the relevant phase support then evolves with time. The 70/10/20 outer split is fixed … LightGBM uses a fixed random state and the MLP uses one fixed seed, so multi-seed neural robustness remains to be established. The 168 h moving-block interval … block-length sensitivity was not exhaustively studied. Tetouan has only three domains … A formal cross-dataset significance test would also be difficult to interpret". — [PAPER](https://doi.org/10.3390/forecast8060124)
- §5: "The model set should likewise be read as a mechanism check, not as a benchmark of forecasting architectures. Classical ETS and SARIMA … imposing the present training stride on them would not be a like-for-like test … Extreme gradient boosting (XGBoost) would be close to the existing tree control, while long short-term memory (LSTM), temporal convolutional network (TCN), and Transformer models would provide useful additional tests for window-based deep learners. Those extensions, repeated outer-origin evaluation, probabilistic forecasts, and market-linked cost validation are left for future work." — [PAPER](https://doi.org/10.3390/forecast8060124)
- §3.6–4.7: operational metrics are "not presented as monetary market costs". — [PAPER](https://doi.org/10.3390/forecast8060124)
- §6 recommendation: "For deployment across all issue times, a phase-balanced schedule such as q = 1, a coprime rotating stride, or explicit stratified subsampling across phases is preferable to an unexamined period-aligned stride. When forecasts are always issued at one fixed time, a period-aligned stride can be appropriate provided its starting phase is explicitly aligned with that issue time". — [PAPER](https://doi.org/10.3390/forecast8060124)

### Inferences
- The planned paper's SSM/LSTM experiments fill the paper's own stated gap ("window-based deep learners") and can be framed that way.
- Multi-seed robustness for neural models is a named gap; the planned paper should report multiple seeds to differentiate itself.

### Gaps
- None.

---

## Q7. Reference-list entries relevant to stride, window sampling, phase or aliasing

### Takeaway
The 28-item reference list contains **no prior work on stride aliasing, phase coverage, or window-sampling theory**. The relevant entries are general forecast-evaluation papers and three 2026 applied papers cited as *examples* of stride-24 (period-aligned) window generation. The paper treats its own result as new and cites no predecessor for it, so the list reveals no further prior art on the mechanism.

### Cited Findings (full citations as printed in the paper — [PAPER](https://doi.org/10.3390/forecast8060124); DOIs via [CROSSREF](https://api.crossref.org/works/10.3390/forecast8060124))

**Evaluation and origin methodology (cited in §1–2 as "complementary" safeguards):**
- [4] Tashman, L.J. Out-of-sample tests of forecasting accuracy: An analysis and review. *Int. J. Forecast.* 2000, 16, 437–450. doi:10.1016/S0169-2070(00)00065-0
- [5] Bergmeir, C.; Hyndman, R.J.; Koo, B. A note on the validity of cross-validation for evaluating autoregressive time series prediction. *Comput. Stat. Data Anal.* 2018, 120, 70–83. doi:10.1016/j.csda.2017.11.003
- [6] Hewamalage, H.; Ackermann, K.; Bergmeir, C. Forecast evaluation for data scientists: Common pitfalls and best practices. *Data Min. Knowl. Discov.* 2023, 37, 788–832. doi:10.1007/s10618-022-00894-5
- [15] Petropoulos, F.; et al. Forecasting: Theory and practice. *Int. J. Forecast.* 2022, 38, 705–871. doi:10.1016/j.ijforecast.2021.11.001

**Examples of period-aligned (stride-24) window generation (Table 1; useful as "who does this in practice"):**
- [7] Nicola, A.; Ghione, G.; Randazzo, V.; Franzitta, V.; Badami, M.; Pasero, E.; Cirrincione, G. Interpretable short-term electric load forecasting. *Adv. Intell. Syst.* 2026, 8, e70473. doi:10.1002/aisy.70473. Table 1: "168-row input, 24-row label, stride 24".
- [8] Cheng, H.-Y.; Lin, H.-H.; Jiang, C.-L.; Yu, C.-C. Multi-granular embedding and hybrid encoder–decoder architecture with temporal linear regression bypass for sensor-based time series forecasting in smart infrastructure. *Sensors* 2026, 26, 5953. doi:10.3390/s26185953. Table 1: "training sequences sliced with stride 24 h … explicitly motivated by 24 h periodicity".
- [9] Yang, H.-H.; Kim, J.-U. Zero-shot prediction error from a pre-trained Transformer model as a building energy diagnostic: A hierarchical framework beyond annual EUI. *Buildings* 2026, 16, 2290. doi:10.3390/buildings16122290. Table 1: "168 h context, 24 h horizon, stride 24 h (Section 4.1.3 of the cited study)".

**Window-based learners (cited as making "the sampling question particularly concrete"):**
- [16] Zeng, A.; Chen, M.; Zhang, L.; Xu, Q. Are Transformers effective for time series forecasting? *Proc. AAAI* 2023, 37, 11121–11128.
- [17] Nie, Y.; Nguyen, N.H.; Sinthong, P.; Kalagnanam, J. A time series is worth 64 words: Long-term forecasting with Transformers. *ICLR* 2023. https://openreview.net/forum?id=Jbdc0vTOcol

**Sliding/strided-window deep load forecasting examples (§1):**
- [1] Dong, Z.; Tian, Z.; Lv, S. A short-term power load forecasting system based on data decomposition, deep learning and weighted linear error correction with feedback mechanism. *Appl. Soft Comput.* 2024, 162, 111863. doi:10.1016/j.asoc.2024.111863
- [2] Dai, Y.; Yu, W. Short-term power load forecasting based on Seq2Seq model integrating Bayesian optimization, temporal convolutional network and attention. *Appl. Soft Comput.* 2024, 166, 112248. doi:10.1016/j.asoc.2024.112248
- [3] Zhang, Y.; Tian, Y.; Zhang, Y. Leveraging temporal dependency in probabilistic electric load forecasting. *Appl. Soft Comput.* 2025, 169, 112611. doi:10.1016/j.asoc.2024.112611

**Global vs local models, seasonality and benchmarks:**
- [10] Montero-Manso, P.; Hyndman, R.J. Principles and algorithms for forecasting groups of time series: Locality and globality. *Int. J. Forecast.* 2021, 37, 1632–1653. doi:10.1016/j.ijforecast.2021.03.004
- [11] Dudek, G. Multilayer perceptron for short-term load forecasting: From global to local approach. *Neural Comput. Appl.* 2020, 32, 3695–3707. doi:10.1007/s00521-019-04130-y
- [12] Taylor, J.W. Short-term electricity demand forecasting using double seasonal exponential smoothing. *J. Oper. Res. Soc.* 2003, 54, 799–805. doi:10.1057/palgrave.jors.2601589
- [13] Makridakis, S.; Spiliotis, E.; Assimakopoulos, V. The M4 Competition: 100,000 time series and 61 forecasting methods. *Int. J. Forecast.* 2020, 36, 54–74. doi:10.1016/j.ijforecast.2019.04.014
- [14] Makridakis, S.; Spiliotis, E.; Assimakopoulos, V. M5 accuracy competition: Results, findings, and conclusions. *Int. J. Forecast.* 2022, 38, 1346–1364. doi:10.1016/j.ijforecast.2021.11.013

**Dependence-aware inference:**
- [27] Künsch, H.R. The jackknife and the bootstrap for general stationary observations. *Ann. Stat.* 1989, 17, 1217–1241. doi:10.1214/aos/1176347265

**Code:**
- [28] Saleem, A.A.; Raza, M.A.; Anwer, H.; Siddiqui, H.u.R. Forecast-Origin Phase-Support Audit Code, version 1.0.2 [Software]; GitHub, 2026. https://github.com/adilalisaleem/forecast-origin-phase-support

**Remaining references (data and methods, not relevant to stride):**
- [18] Hong, Pinson & Fan, GEFCom2012, *IJF* 2014
- [19] Nikasa1889 GEFCom workflow repository
- [20] Godahewa et al., Monash Electricity Hourly, Zenodo 2020
- [21] Salam & El Hibaoui, Tetouan, UCI 2018
- [22] Keeling & Whorf, CO2, 2004
- [23] statsmodels sunspots
- [24] Hoerl & Kennard 1970, ridge regression
- [25] Ke et al., LightGBM, NeurIPS 2017
- [26] Hyndman & Koehler 2006, forecast accuracy measures

### Inferences
- The paper does not cite any of the following: signal-processing aliasing, PhaseFormer or other phase-aware architectures, calendar/time-feature encodings (e.g. Informer/Autoformer time features), sampling-bias work in sliding-window training, or SSM forecasting literature. Its reference list therefore gives no further leads on stride-aliasing prior art.
- Refs [7]–[9] are useful to the planned paper as additional real-world examples of stride = period configurations, alongside library defaults.

### Gaps
- I did not verify the content of refs [7]–[9] myself; their stride details are as reported in Saleem et al.'s Table 1.
