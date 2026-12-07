# Structured state-space models (S4 / Mamba family) for time-series forecasting, with emphasis on retail (M5) and hierarchical forecasting: related-work notes

Scope note: compiled 2026-12-07 from web search plus direct reading of primary sources where they could be fetched. "Verified" means I read the primary source (abstract page, HTML full text, or extracted PDF text) this session. "From secondary source" means a search snippet, survey or citing paper. Anything from my background knowledge that I could not re-check this session is listed under **Inferences** or **Gaps**, never under Cited Findings.

---

## Q1. Which SSM / Mamba forecasting papers exist, and what do they evaluate on? (annotated list)

### Takeaway
The SSM forecasting literature (SpaceTime, S-Mamba, Bi-Mamba+, CMamba, TimeMachine, SiMBA, Chimera, Attraos, MambaTS, TimePro, Mamba4Cast, TSMamba and others) is evaluated almost entirely on the long-term forecasting (LTSF) benchmark suite (ETT, Electricity, Traffic, Weather, Solar, PEMS, Exchange) or, for zero-shot models, on the Chronos/GluonTS suite. None of the papers checked uses M5, hierarchical retail data, calendar/price covariates, or a LightGBM baseline. None of them states how training windows are strided.

### Cited Findings

**Annotated list (verified where marked):**

1. **SpaceTime: "Effectively Modeling Time Series with Simple Discrete State Spaces" (Zhang et al., ICLR 2023)**
   - **Model:** SSM layers parameterised by a companion matrix, so they can represent autoregressive processes. A "closed-loop" variant generates its own layer inputs for long-horizon multi-step forecasting. Forward-pass cost drops from Õ(dℓ) to Õ(d+ℓ). — [ICLR poster page](https://iclr.cc/virtual/2023/poster/10874); [arXiv 2303.09489](https://arxiv.org/abs/2303.09489v1); [code](https://github.com/hazyresearch/spacetime)
   - **Datasets and result:** Informer LTSF benchmarks; reports the best MSE on 14 of 16 Informer forecasting tasks (authors' claim, taken from search snippets). — [arXiv 2303.09489](https://arxiv.org/pdf/2303.09489)
   - **Not covered:** M5, retail data and LightGBM do not appear in the sources I saw.

2. **S-Mamba / Simple-Mamba: "Is Mamba Effective for Time Series Forecasting?" (Wang et al., arXiv 2403.11144; Neurocomputing 619, 2025, 129178)** (verified, HTML v3)
   - **Datasets:** 13 in total: Traffic, PEMS03/04/07/08, ETTm1/m2/h1/h2, Electricity, Exchange, Weather, Solar-Energy.
   - **Setup:** Lookback L=96. Horizons are {96, 192, 336, 720}, or {12, 24, 48, 96} for PEMS.
   - **Window sampling:** not stated.
   - **Calendar / time-stamp covariates:** not described. The tokenizer takes only series values.
   - **Baselines:** iTransformer, PatchTST, Crossformer, FEDformer, Autoformer, RLinear, TiDE, DLinear, TimesNet.
   - **Results:** average MSE on Traffic 0.414 vs iTransformer 0.428; Electricity 0.170 vs 0.178. No clear advantage on ETT or Exchange (Exchange 0.367 vs 0.360). Solar-Energy 0.240 is slightly behind iTransformer's 0.233.
   - **Not covered:** LightGBM, N-BEATS and M5 are absent.
   - Sources: [arXiv HTML](https://arxiv.org/html/2403.11144v3); journal venue from [search summary](https://arxiv.org/pdf/2403.11144).

3. **Bi-Mamba+: "Bidirectional Mamba for Time Series Forecasting" (Liang et al., arXiv 2404.15772)** (verified, HTML v3)
   - **Model:** adds a forget gate inside Mamba, runs the block forward and backward, and includes a Series-Relation-Aware decider.
   - **Datasets:** 8 in total: Weather, Traffic, Electricity, Solar, ETTh1/h2/m1/m2.
   - **Setup:** L=96; horizons {96, 192, 336, 720}.
   - **Window sampling:** training-window stride not stated. The only "stride" in the paper is the patching stride inside a window (S=P/2, P=L/4).
   - **Calendar covariates:** not stated.
   - **Baselines:** S-Mamba, PatchTST, iTransformer, Crossformer, Autoformer, DLinear, TimesNet, WITRAN, CrossGNN.
   - **Results:** about 4.72% lower MSE than iTransformer and about 3.76% lower than S-Mamba, on average.
   - Source: [arXiv HTML](https://arxiv.org/html/2404.15772v3)

4. **CMamba: "Channel Correlation Enhanced State Space Models for Multivariate Time Series Forecasting" (Zeng et al., arXiv 2406.05316)**
   - **Model:** modified Mamba block for temporal dependencies, a global data-dependent MLP across channels, and Channel Mixup.
   - **Results:** claims state of the art on 7 real-world datasets.
   - Source: [arXiv HTML](https://arxiv.org/html/2406.05316v3) (search snippet)

5. **TimeMachine: "A Time Series is Worth 4 Mambas for Long-term Forecasting" (ECAI 2024)**
   - **Model:** four Mamba modules covering channel-mixed and channel-independent contexts at multiple scales.
   - Venue and description come from secondary citations. — [Repetitive Contrastive Learning paper (citing)](https://arxiv.org/html/2504.09185v1); [TSFpaper reading list](https://github.com/ddz16/TSFpaper)

6. **SiMBA: "Simplified Mamba-Based Architecture for Vision and Multivariate Time Series" (2024)**
   - **Model:** Mamba sequence mixing combined with EinFFT channel mixing.
   - Source: secondary — [TSFpaper list / search summary](https://github.com/ddz16/TSFpaper)

7. **Chimera: "Effectively Modeling Multivariate Time Series with 2-Dimensional State Space Models" (Behrouz, Santacatterina, Zabih; arXiv 2406.04320, June 2024)** (verified, abstract)
   - **Model:** two input-dependent 2-D SSM heads with different discretisations, one for long-term progression and one for seasonality, plus a 2-D parallel selective scan.
   - **Tasks:** long- and short-term forecasting, classification, and anomaly detection.
   - The abstract page does not name the datasets. — [arXiv abs](https://arxiv.org/abs/2406.04320)

8. **Attraos: "Attractor Memory for Long-Term Time Series Forecasting: A Chaos Perspective" (arXiv, Feb 2024)**
   - **Model:** SSM-based, from a chaos and attractor perspective.
   - **Venue:** I could not confirm NeurIPS 2024 acceptance from a primary source. — [search summary](https://github.com/ddz16/TSFpaper)

9. **MambaTS: "Improved Selective State Space Models for Long-term Time Series Forecasting" (arXiv 2405.16440)**
   - **Results:** "competitive or state-of-the-art performance on most" of 8 public datasets.
   - Source: [arXiv abs](https://arxiv.org/abs/2405.16440)

10. **TimePro (arXiv 2505.20774, 2025)**
    - **Model:** Mamba-style hyper-state model for multivariate LTSF.
    - Source: [arXiv PDF](https://arxiv.org/pdf/2505.20774) (seen via search only)

11. **DMamba: "Decomposition-enhanced Mamba" (arXiv 2602.09081, 2026)**
    - **Model:** a recent 2026 Mamba forecaster for LTSF.
    - Source: [arXiv PDF](https://arxiv.org/pdf/2602.09081) (seen via search only; details not read)

12. **Mamba4Cast: "Efficient Zero-Shot Time Series Forecasting with State Space Models" (Bhethanabhotla et al., Freiburg; arXiv 2410.09385; NeurIPS 2024 workshop)** (verified, HTML v1)
    - **Model:** Mamba2 backbone in a PFN-style setup, trained only on synthetic data (70% Gaussian-process priors, 30% ForecastPFN priors).
    - **Calendar covariates:** yes. Sinusoidal time-stamp embeddings for minute, hour, day of week, day of month, day of year, month and year.
    - **Window sampling:** context length drawn uniformly from 30–512 and prediction length from 10–60 per batch. "No sample is seen twice"; it is a synthetic stream, not strided windows over a fixed series.
    - **Evaluation data:** 17 Chronos-benchmark datasets through GluonTS. M5 is not included; Car Parts is the only retail-like one.
    - **Baselines:** Chronos-Base/Small, ForecastPFN, DeepAR, AutoARIMA, Seasonal Naive.
    - **Results:** competitive with Chronos-Base overall but mixed per dataset (Car Parts MASE 1.061 vs Chronos-B 0.832; Traffic 1.120 vs 0.370). Main claimed advantage is inference speed.
    - Sources: [arXiv HTML](https://arxiv.org/html/2410.09385v1); [NeurIPS page](https://neurips.cc/virtual/2024/102938)

13. **TSMamba: "A Mamba Foundation Model for Time Series Forecasting" (arXiv 2411.02941)**
    - **Results:** zero-shot performance comparable to state-of-the-art time-series foundation models despite much less training data.
    - Source: [arXiv HTML](https://arxiv.org/html/2411.02941v1)

14. **TempoPFN (arXiv 2510.25502, 2025)**
    - **Model:** linear-RNN, synthetic-only pre-training.
    - It cites Mamba4Cast as an earlier synthetic-only model and says none of those earlier models reported state-of-the-art results on GIFT-Eval.
    - Source: [arXiv HTML](https://arxiv.org/html/2510.25502v1)

15. **Survey: "Mamba for Time Series Analysis: A Contemporary Survey" (Nguyen et al., preprint, May 2026, not peer reviewed)**
    - Organised by Model, Task, Data and Application.
    - Source: [Preprints.org](https://www.preprints.org/manuscript/202605.0995)

16. **Domain Mamba papers with hierarchy in the architectural (not aggregation-constraint) sense:**
    - HIGSTM, a stock forecasting model. — [arXiv 2503.11387](https://arxiv.org/html/2503.11387v1)
    - HiSTM, a cellular traffic model. — [arXiv 2508.09184](https://www.arxiv.org/pdf/2508.09184)
    - A multi-scale Mamba backbone for global supply-chain demand (Springer Discover AI, 2026). — [Springer](https://link.springer.com/article/10.1007/s44163-026-01053-1) (abstract-level only; datasets not checked)

### Inferences
- The SSM forecasting literature is essentially LTSF-benchmark literature, with small multivariate panels, MSE/MAE on z-normalised data, and no exogenous covariates. A Mamba model on M5 CA_1 with calendar covariates and WRMSSE scoring is therefore outside the evaluation regime of every SSM paper checked.
- **Window sampling (background knowledge, not verified this session):** most LTSF papers, including S-Mamba and Bi-Mamba+, build on the Time-Series-Library / Autoformer data loaders, which enumerate every start index, i.e. a stride-1 sliding window. That would explain why none of them states a stride: it is an inherited default. Neither paper I read mentions training-window stride at all, so no SSM paper I found analyses the effect of window stride.
- **Datasets of CMamba, TimeMachine, SiMBA, Chimera and Attraos (background knowledge, unverified):** they also use the ETT / Weather / Electricity / Traffic suite, and none uses M5.

### Gaps
- I did not read full texts for CMamba, TimeMachine, SiMBA, Chimera, Attraos, MambaTS, TimePro or DMamba. Their exact datasets, window sampling and covariate use are unverified.
- I could not confirm Attraos's NeurIPS 2024 venue or Chimera's NeurIPS 2024 venue from primary pages; the arXiv abstract gives no venue.
- I did not search for S4 / S4D forecasting papers specifically (for example S4-based probabilistic forecasters such as LSSL-style or "Deep state space" variants). The classic Deep State Space Models (Rangapuram et al., NeurIPS 2018) are Kalman-style rather than S4 and were not checked.

---

## Q2. Has any SSM / Mamba paper evaluated on M5 or hierarchical retail data, or compared against LightGBM?

### Takeaway
No. Across several targeted searches I found no peer-reviewed paper or preprint that trains a Mamba / S4-family model on M5 (or Favorita, or another hierarchical retail panel) or compares an SSM against LightGBM. The nearest items are a retail-flavoured fuzzy Mamba model on synthetic data and a 2026 retail benchmark whose state-based "world model" is not an S4 or Mamba SSM.

### Cited Findings
- **Targeted searches turned up no Mamba-on-M5 paper.** The queries were "Mamba state space model M5 Walmart", "Mamba retail sales demand forecasting M5 2025 2026", "Mamba Favorita store sales" and "hierarchical forecasting Mamba reconciliation". — [search: MambaTS etc.](https://arxiv.org/abs/2405.16440); [search: retail M5 papers](https://arxiv.org/pdf/2505.00356); [search: Favorita](https://arxiv.org/pdf/2606.26774)
- **The closest SSM-plus-retail item is FW-Mamba** ("Fuzzy selective state model for forecasting the dynamics of consumer preferences", Golovinski, Drobyshev, Shatalova; arXiv 2610.41879, 30 Oct 2026).
  - **Model:** a Mamba-style selective SSM whose hidden state is a triangular fuzzy number.
  - **Data:** a synthetic example only, with competitor promotions and customer switching. There is no M5 and no real retail data.
  - **Results:** mean absolute error (MAE) of the forecast centre is 0.154 vs 0.163 for a constant-inertia operator and 0.179 for naive. There is no LightGBM baseline.
  - Source: [arXiv abs](https://arxiv.org/abs/2610.41879)
- **Iyer & Dabbeeru, "Forecasting Retail Sales at Every Grain: Trees, Foundation Models, Transformers and World Models Compared on Four Public Data Sets" (arXiv 2610.25170, v3 17 Nov 2026)** compares LightGBM (one model per store) against a learned-state "world model" on M5.
  - **The world model:** keeps a per-item state carried forward under the price and promotion plan, with a baseline × lift readout. It is not described as S4 or Mamba.
  - **Other models:** TFT, TimesFM 2.5, Chronos-Bolt and seasonal naive (untuned). PatchTST and Mamba are not tested.
  - **Training:** 730 days of history; random item/store/date batches for the world model.
  - **Evaluation:** four rolling 28-day windows scored by WRMSSE across all 12 levels.
  - **M5 results (WM / LGB / average):** store and above 0.660 / 0.634 / 0.591; item levels 0.859 / 0.886 / 0.856; rolling mean over levels 0.709 / 0.697 / 0.658.
  - **Conflicting final-28-day figures:** the text says WM 0.643 / LGB 0.551 / Avg 0.565, but the held-out table shows 0.595 / 0.618 / 0.587.
  - **Conclusion:** the average is "the safe default", with the lowest error in 22 of 27 grain × dataset cases.
  - Source: [arXiv HTML](https://arxiv.org/html/2610.25170)
- **Walmart's own practitioner paper on the M5** ("Applicability of the M5 to Forecasting at Walmart", IJF) says internal item-store forecasting relies mainly on histogram-based XGBoost, with hierarchical and multivariate state space models also used. These are classical state-space models, not S4 or Mamba. This comes from the search snippet only. — [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0169207021001023)

### Inferences
- A Mamba SSM evaluated on M5 (even one store) against LightGBM appears to be **novel as of Dec 2026**, judging from the searches above. Absence of evidence from roughly 10 searches is not proof. Phrase the claim as "to our knowledge, no prior SSM/Mamba study reports results on M5 or compares to LightGBM".
- The 2026 world-model paper is the closest analogue: a recurrent latent-state neural model, conditioned on future-known price and promotion covariates, compared to per-store LightGBM on M5 with WRMSSE. It is worth citing as the nearest neighbour, with the caveat about its internal numeric inconsistency.

### Gaps
- Google Scholar and Papers-with-Code were not queried directly; non-English venues and theses were not searched.
- I could not open the full text of the Springer supply-chain Mamba paper to check whether it uses M5 or Favorita.

---

## Q3. Reference M5 results, and do deep models reach parity with LightGBM on M5 (especially with few features)?

### Takeaway
- **Reference numbers:** the M5 Accuracy winner (YJ_STU, LightGBM ensemble) scored WRMSSE 0.520, 22.4% better than the best benchmark (ES_bu, 0.671).
- **Deep parity has occurred:** 3rd place was a pure deep-learning ensemble (43 DeepAR-style LSTMs) at 0.536, essentially level with the LightGBM entries at 0.528–0.536. That entry used about 100 features, so it was not a "few features" model.
- **"Few features" evidence:** the runner-up's LightGBM used only calendar and price features with no lagged sales, plus N-BEATS adjustments.
- **Academic deep models without covariates trail far behind:** PatchTST on M5 with history only scored WRMSSE 0.976, against 0.640 for TSMixer-Ext with covariates.

### Cited Findings

**M5 Accuracy competition (Makridakis, Spiliotis, Assimakopoulos, IJF 38(4):1346–1364, 2022)**, verified from preprint text:
- **Data and split:** 42,840 hierarchical series (30,490 bottom level) across 12 aggregation levels. Training runs to day 1913, validation is days 1914–1941 and test is days 1942–1969 (28-day horizon). — [preprint PDF](https://statmodeling.stat.columbia.edu/wp-content/uploads/2021/10/M5_accuracy_competition.pdf); [RePEc record](https://econpapers.repec.org/RePEc:eee:intfor:v:38:y:2022:i:4:p:1346-1364)
- **Top 5 WRMSSE (improvement over ES_bu):**

  | Rank | Team | WRMSSE | Improvement |
  |---|---|---|---|
  | 1 | YJ_STU | 0.520 | 22.4% |
  | 2 | Matthias | 0.528 | 21.3% |
  | 3 | mf | 0.536 | 20.2% |
  | 4 | monsaraida | 0.536 | 20.1% |
  | 5 | Alan Lahoud | — | about 20% |

  All top-50 entries beat ES_bu by more than 14%. — [preprint](https://statmodeling.stat.columbia.edu/wp-content/uploads/2021/10/M5_accuracy_competition.pdf)
- **Benchmarks:** ES_bu = 0.671 (best benchmark), ESX = 0.679, ARIMAX = 0.691, ES_td = 0.720. Benchmark ML models were poor: MLP 0.977, RF 1.010. Only 415 teams (7.5%) beat ES_bu. — [preprint](https://statmodeling.stat.columbia.edu/wp-content/uploads/2021/10/M5_accuracy_competition.pdf)
- **Per-level scores for the winner:** level 1 (total) 0.199 … level 12 (product-store) 0.884.
  - The winner ranked only 13th, 12th and 11th of the top 50 on levels 10–12.
  - The runner-up was nearly last (48th–49th) on levels 10–12.
  - **Takeaway for evaluation:** WRMSSE rewards the top levels and high-revenue items. — [preprint](https://statmodeling.stat.columbia.edu/wp-content/uploads/2021/10/M5_accuracy_competition.pdf)
- **1st place (YJ_STU):** an equal-weighted combination of 6 LightGBM models (direct and recursive). Features were identifiers, calendar, special events, promotions, prices and unit sales. — [preprint](https://statmodeling.stat.columbia.edu/wp-content/uploads/2021/10/M5_accuracy_competition.pdf)
- **2nd place (Matthias Anderer):** LightGBM models trained per store, "using only some basic features about calendar effects and prices (past unit sales were not considered)". Forecasts were then adjusted by multipliers derived from N-BEATS (trained on sales history only) for the top 5 aggregation levels. CV used the last four 28-day windows. — [preprint](https://statmodeling.stat.columbia.edu/wp-content/uploads/2021/10/M5_accuracy_competition.pdf)
- **3rd place (mf; Yunho Jeon & Sihyeon Seong):** an equal-weighted combination of 43 deep NNs (DeepAR-style, multiple LSTM layers) forecasting product-store series recursively.
  - Training details: Tweedie-type loss, Adam with cosine annealing, CV over the last fourteen 28-day windows.
  - About 100 features: sales, calendar, prices, promotions, events, identifiers and zero-sales periods.
  - Source: [preprint](https://statmodeling.stat.columbia.edu/wp-content/uploads/2021/10/M5_accuracy_competition.pdf)
- **Organisers' findings:**
  - M5 is "the first competition where all top-performing methods were both 'pure' ML ones" and better than all statistical benchmarks.
  - "LightGBM proved that it can be used effectively to process numerous, correlated series and exogenous/explanatory variables."
  - "deep learning methods like DeepAR and N-BEATS ... have shown forecasting potential motivating further research."
  - All top-50 methods used cross-learning.
  - Source: [preprint](https://statmodeling.stat.columbia.edu/wp-content/uploads/2021/10/M5_accuracy_competition.pdf)
- **LightGBM dominance in the top 50:** almost all top-50 methods used LightGBM, and only the 3rd-place method was built solely on NNs (secondary characterisation). — [search summary of IJF / special issue](https://pmc.ncbi.nlm.nih.gov/articles/PMC9232271)

**TSMixer (Chen et al., TMLR 09/2023, arXiv 2303.06053), M5 experiment** (verified via ar5iv):
- **Setup:** lookback L=35, horizon T=28, negative-binomial likelihood.
- **History-only WRMSSE (test):** PatchTST 0.976, Linear 0.983, TMix-Only 0.960, Autoformer 0.742, FEDformer 0.804, TSMixer 0.737.
- **With static + future-known covariates (test):** DeepAR 0.789, TFT 0.670, TSMixer-Ext 0.640 (validation 0.568). The mapping of partial-feature rows is uncertain because the table was garbled: about 0.657 for static only and about 0.697 for future only.
- **Covariates:** static IDs and mean sales; future-known SNAP, event types, normalised price, day-of-week, day-of-month and day-of-year.
- **Window sampling:** not described.
- **LightGBM:** not compared.
- **Caveat:** its test protocol may differ from the official competition test.
- Source: [ar5iv TSMixer](https://ar5iv.labs.arxiv.org/html/2303.06053)

**Nasios & Vogklis, "Blending gradient boosted trees and neural networks for point and probabilistic forecasting of hierarchical time series" (IJF; arXiv 2310.13029)** (verified):
- **Setup:** about 80 features. Bottom-level forecasts are summed to the upper levels (bottom-up).
- **Component WRMSSE (mean over validation splits):** LightGBM per store 0.589; LightGBM global 0.602; FastAI tabular MLP (Tweedie) 0.667; Keras MLPs 0.679.
- **Blend:** 0.549 on validation and 0.552 as the final submission (gold range).
- **Conclusion:** LightGBM beat the individual NNs; diversity in the blend was key.
- Source: [arXiv HTML](https://arxiv.org/html/2310.13029v1)

**Other (non-peer-reviewed) M5 comparisons:**
- A GitHub benchmark of about 40 methods reports WRMSSE 0.590 from a LightGBM-heavy ensemble with a small N-BEATS weight. — [repo](https://github.com/Ananth170404/retail-demand-forecasting-benchmark)
- A grocery-subset project found LSTM and TFT at about 0.84, roughly 2.5% behind recursive LightGBM. — [repo](https://github.com/Malikmokhtar123/grocery-demand-forecasting)
- Both are personal projects whose methodology is unverified.

**Hierarchical retail deep-learning study (Sustainability 18(17):8746, MDPI, 2026; secondary snippet only, the page returned 403):**
- **Results:** reconciliation outcome depends on the level.
  - At Product–State, N-BEATS with bottom-up has the lowest sCRPS (0.638).
  - At Product level, PatchTST with MinTrace-WLS-struct is best (1.365).
- Source: [MDPI](https://www.mdpi.com/2071-1050/18/17/8746)

### Inferences
- **On "parity with few features":** the strongest evidence is indirect.
  - (a) A LightGBM with only calendar and price features (no lags) was the core of the 0.528 runner-up.
  - (b) A deep LSTM ensemble reached 0.536 but with about 100 features.
  - (c) Deep models without covariates (PatchTST 0.976, TSMixer history-only 0.737) are far from LightGBM.
  - **Implication:** known-future calendar and price covariates matter far more for M5 than architecture choice. A Mamba study should report both covariate-free and covariate-conditioned variants.
- **Comparability caveat:** a single-store (CA_1) study is not directly comparable to the M5 WRMSSE table, which is computed over 10 stores and 12 levels with revenue weights. Any comparison to 0.520 must be flagged as not like-for-like. Per-level scores for levels 9–12 (store-department, product, product-state, product-store) from the competition table give the nearest reference points.

### Gaps
- I found no peer-reviewed study showing a deep model with few features (only calendar and price) reaching LightGBM parity on M5 under the official protocol.
- I did not verify the In & Jung (winner) IJF write-up or the M5 special-issue papers on N-BEATS or DeepAR variants.

---

## Q4. Prior work on SSMs with differentiable hierarchical reconciliation, and deep hierarchical forecasting generally

### Takeaway
Deep end-to-end hierarchical forecasting is well established: HierE2E (Rangapuram et al., ICML 2021), SHARQ (Han et al., AISTATS 2021, which uses M5), HINT (Olivares et al.), Deep Poisson Mixtures, and 2026 work such as e2eTD on M5 and Favorita. None of it uses an S4 or Mamba backbone; I found no paper combining SSMs with differentiable reconciliation.

### Cited Findings
- **HierE2E: "End-to-End Learning of Coherent Probabilistic Forecasts for Hierarchical Time Series" (Rangapuram, Werner, Benidis, Mercado, Gasthaus, Januschowski; ICML 2021, PMLR 139:8832–8843)**
  - **Method:** puts reconciliation inside one trainable model, using the reparameterisation trick and a closed-form optimisation (projection) step. It supports grouped and temporal hierarchies and learns from all series jointly. — [PMLR](https://proceedings.mlr.press/v139/rangapuram21a.html)
  - **Datasets:** include Labour (57-series hierarchy) and Traffic (207-series, aggregated to daily), available in GluonTS (from a citing paper). — [citing paper arXiv 2307.09797](https://arxiv.org/pdf/2307.09797v1.pdf)
  - A 2022 paper describes the mechanism as "coherence by a closed-form projection". — [arXiv 2204.10414](https://ar5iv.labs.arxiv.org/html/2204.10414)
- **SHARQ: "Simultaneously Reconciled Quantile Forecasting of Hierarchically Related Time Series" (Han, Dasgupta, Ghosh; AISTATS 2021, PMLR 130:190–198)**
  - **Method:** quantile loss plus regularisers enforcing cross-level consistency; works with any model that has a differentiable loss.
  - **Datasets:** Australian Labour, FTSE, M5 and Wikipedia. It reports gains over reconciliation baselines on MAPE and CRPS, especially at higher levels (from search summary of full text).
  - Sources: [PMLR](https://proceedings.mlr.press/v130/han21a.html); [arXiv](https://arxiv.org/pdf/2102.12612)
- **HINT: "Hierarchically Coherent Multivariate Mixture Networks" (Olivares et al., CMU Auton Lab / Nixtla; arXiv 2305.07089)**
  - **Method:** multivariate mixture output trained with a composite likelihood, with coherence via bootstrap reconciliation. Scale normalisation is applied inside the network.
  - **Results:** reports 13.2% average accuracy improvement over state of the art on most datasets.
  - **Code:** implemented in Nixtla `neuralforecast`.
  - Sources: [arXiv](https://arxiv.org/abs/2305.07089); [DeepAI listing](https://deepai.org/publication/hint-hierarchical-mixture-networks-for-coherent-probabilistic-forecasting)
- **Deep Poisson Mixture Networks** for probabilistic hierarchical forecasting (Olivares et al.; arXiv 2110.13179) — earlier work by the same group. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2110.13179)
- **e2eTD: "End-to-end probabilistic hierarchical forecasting of large hierarchies via probabilistic top-down" (Zambon, Azzimonti, Corani; arXiv 2606.26774, June/July 2026)**
  - **Method:** forecasts about 0.3% of the hierarchy (the smooth aggregates), then samples down with a probabilistic top-down disaggregation that preserves cross-series dependence.
  - **Datasets:** M5 (about 40k series) and Favorita (about 300k).
  - **Results:** lowest weighted scaled pinball loss among competitors. It would have ranked 11th of 892 in the M5 Uncertainty competition. Runs in about 5 minutes on M5 on a laptop.
  - **Base forecaster:** not named on the abstract page; no SSM is mentioned.
  - Source: [arXiv abs](https://arxiv.org/abs/2606.26774)
- **Other reconciliation lines (statistical or ML, no SSM):**
  - Robust MinT-style reconciliation (arXiv 2510.20383). — [arXiv](https://arxiv.org/html/2510.20383v1)
  - FlowRec network-flow reconciliation (arXiv 2505.03955). — [arXiv](https://arxiv.org/pdf/2505.03955)
  - ML reconciliation (arXiv 2006.02043). — [arXiv](https://arxiv.org/pdf/2006.02043)
  - Forecast-combination reconciliation (arXiv 2608.13886). — [arXiv](https://arxiv.org/pdf/2608.13886)
- **No SSM-plus-reconciliation paper found:** the search "hierarchical forecasting Mamba reconciliation" returned only Mamba models with architectural hierarchy (HIGSTM for stocks, HiSTM for cellular traffic), not aggregation-coherent forecasting. — [HIGSTM](https://arxiv.org/html/2503.11387v1); [HiSTM](https://www.arxiv.org/pdf/2508.09184)

### Inferences
- Combining a Mamba backbone with a differentiable reconciliation layer (a HierE2E-style projection, a SHARQ-style regulariser, or a HINT-style coherent output) appears unexplored as of Dec 2026. A single-store (CA_1) hierarchy covers only levels 1-style total, category, department and item within one store; that is a small but legitimate grouped hierarchy.
- **Background knowledge, not verified this session:**
  - Nixtla's `hierarchicalforecast` library (Olivares et al.) provides BottomUp, TopDown, MinTrace and ERM reconcilers and is the de facto tool for post-hoc reconciliation baselines.
  - PROFHiT (Kamarthi et al., 2023) is another neural coherent probabilistic method worth citing.

### Gaps
- I did not verify the full dataset list of HierE2E (believed to include Labour, Traffic, Tourism, Tourism-L and Wiki), nor whether HierE2E or HINT evaluate on M5.
- I did not check `hierarchicalforecast` documentation, PROFHiT, or the "DeepHGNN" GNN hierarchical study ([arXiv 2405.18693](https://arxiv.org/pdf/2405.18693)) in detail.
- **No source found on training-window stride for M5 deep models.** The exceptions are M5 3rd place (CV over fourteen 28-day windows), Mamba4Cast (random synthetic contexts) and the 2026 world-model paper (random item/store/date batches). Window-stride effects on SSM or deep retail forecasters appear undocumented in this literature.
