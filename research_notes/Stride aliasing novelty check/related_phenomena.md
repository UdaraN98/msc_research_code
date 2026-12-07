# Related-work map for "stride aliasing in windowed training of deep forecasters"

Provenance tags used on every finding:
- **[V]** = verified this session from the linked source (search abstract/snippet or fetched page).
- **[K]** = from the researcher's prior knowledge of a well-known paper; the URL is the canonical one but the page was NOT re-fetched this session. Check bibliographic details and any quoted claim before citing.
- Search budget was ~15 calls, so several canonical items are [K]. None of the [K] items are obscure; all are standard references in the field.

Paper claims being positioned (for reference): (1) a training-window stride s with gcd(s, P) > 1 for seasonal period P makes deep forecasters learn seasonality by output position (a shortcut), giving phase-rotated forecasts at inference when the forecast origin's phase differs; (2) horizon-aligned known-future calendar covariates are inert under full aliasing (gcd = P, covariate is constant per output slot), harmful under partial aliasing, helpful only when gcd(s, P) = 1.

---

## Q1. Shortcut learning: canonical references and time-series-specific work

### Takeaway
Geirhos et al. (2020) is the canonical framing, and the stride-aliasing mechanism fits its definition exactly: a cue (output position) that is perfectly predictive on the training distribution (aliased origins) but fails under a shift (any other origin phase). Shortcut work in time series is thin and almost all about *classification* or data artefacts; no source found describes a shortcut *created by the window-sampling procedure itself*.

### Cited Findings
- **Geirhos, Jacobsen, Michaelis, Zemel, Brendel, Bethge & Wichmann (2020), "Shortcut learning in deep neural networks", *Nature Machine Intelligence* 2(11):665–673, DOI 10.1038/s42256-020-00257-z.** A perspective piece arguing that many deep-learning failures are symptoms of one problem, shortcut learning: decision rules that do well on standard benchmarks but fail to transfer to harder test conditions. It also gives recommendations for interpretation and benchmarking. **Relevance/difference:** this is the framing the paper should adopt. The paper adds a concrete, closed-form shortcut whose cause is a training-pipeline hyperparameter (stride) rather than dataset bias, and whose failure is predictable from gcd(s, P). — [V] [Springer](https://link.springer.com/article/10.1038/s42256-020-00257-z); [arXiv 2004.07780](https://arxiv.org/abs/2004.07780v3)
- **Kierdorf/Schramowski-style "Right on Time" (RioT), arXiv 2402.12921.** States that shortcuts also occur in time-series *forecasting*, e.g. transmission glitches (packet loss or duplication) a forecaster latches onto. It notes that shortcuts can live in the frequency domain (a constant noise frequency), and proposes constraining explanations in the time and frequency domains. **Difference:** in RioT the shortcut is a property of the data; in the stride paper it comes from how windows are drawn, so it appears even on clean data and is fixed by changing the stride, with no explanation constraints needed. — [V] [arXiv 2402.12921](https://arxiv.org/html/2402.12921v5) (author list not verified this session)
- **Gradient-based Model Shortcut Detection for Time Series Classification, arXiv 2510.10075.** States that shortcut learning in time series is underexplored compared with vision and NLP, and that most existing time-series work is about fairness, not shortcuts. **Use:** supports a "gap" claim, but it covers classification only. — [V] [arXiv 2510.10075](https://arxiv.org/pdf/2510.10075)
- **Frontiers in AI (2025), clinical time series.** Gives time-series examples where models use patient location or time-of-day as predictors, and device ID or sampling rate as shortcuts in human activity recognition (HAR). **Relevance:** "time-of-day as a shortcut" is the nearest published analogue of calendar position acting as a shortcut, but it is framed as dataset confounding, not a window-sampling artefact. — [V] [Frontiers](https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2025.1692454/full)
- **Shortcut Learning in Feature-Based Algorithm Selection, arXiv 2611.20440.** Formally defines a spurious feature as one that carries target information in training but not in deployment. **Use:** this definition fits output-slot index under aliasing exactly. Slot index predicts season phase in training and does not at deployment origins. — [V] [arXiv 2611.20440](https://arxiv.org/pdf/2611.20440)
- **Deconfounded time-series forecasting, arXiv 2410.21328.** Latent confounders create spurious predictor–outcome links that break under regime shift. **Difference:** a causal and confounder view; stride aliasing involves no latent confounder, only a deterministic sampling lattice. — [V] [arXiv 2410.21328](https://arxiv.org/pdf/2410.21328)
- **Negative check:** a search hit, "Predict Backbone, Graft Dynamics" (arXiv 2611.31970, submitted 24 Nov 2026), was described in a search summary as finding an overlapping-window lookup shortcut. On fetching, **its abstract does not mention overlapping windows or shortcuts**, so do not cite it for that claim unless the full text confirms it. — [V] [arXiv 2611.31970](https://arxiv.org/abs/2611.31970)

### Inferences
- The paper can claim to be (as far as this search shows) the first to identify a shortcut whose source is the training-window stride, and to predict exactly when it occurs (gcd(s, P) > 1).
- Geirhos et al.'s point that "shortcuts are what the training distribution makes optimal" lines up with the paper's result that calendar covariates are inert under full aliasing. When output position already determines phase, the covariate carries no extra information, so ignoring it is optimal.

### Gaps
- No paper found on shortcut learning arising from the *sampling of training instances* in forecasting. Absence is not proof; an extended search on "phase", "seasonal shortcut" or "position shortcut" in forecasting could be repeated.
- The RioT author list was not verified.

---

## Q2. Pitfalls, leakage, evaluation flaws, and benchmark critiques in (deep) forecasting

### Takeaway
There is a mature "pitfalls" literature on evaluation (data partitioning, metrics, leakage, test-batch truncation, benchmark fragility), but it is about *how forecasts are evaluated*. Stride aliasing is a *training-time* pitfall that would also corrupt evaluation if rolling-origin test origins share the training phase. That makes it a new entry for these pitfall lists.

### Cited Findings
- **Hewamalage, Ackermann & Bergmeir (2023), "Forecast evaluation for data scientists: common pitfalls and best practices", *Data Mining and Knowledge Discovery*, DOI 10.1007/s10618-022-00894-5.** Written for ML practitioners who lack a forecasting background. It covers data partitioning (fixed origin, rolling origin, other CV), error-measure choice, statistical testing, and non-stationarity, and concludes there is no universal standard for forecast evaluation. **Difference:** its pitfalls concern evaluation design. Stride aliasing is a training-sampling pitfall, but it ties in directly: a rolling-origin evaluation whose origins step by a multiple of P would *hide* the phase-rotation failure. Cite this to argue that evaluation origins must cover all phases. — [V] [Springer](https://link.springer.com/article/10.1007/s10618-022-00894-5); [arXiv 2203.10716](https://arxiv.org/abs/2203.10716)
- **Zeng, Chen, Zhang & Xu (2023), "Are Transformers Effective for Time Series Forecasting?", AAAI 2023, arXiv 2205.13504.** Shows that one-layer linear models (DLinear/NLinear) match or beat contemporary long-horizon Transformers. It also runs ablations on positional and timestamp embeddings and on look-back length. **Relevance:** the model that exposed fragility in LTSF claims. Its embedding ablations are the nearest published look at whether timestamp features matter, but they are run at stride 1, so aliasing never arises. — [K] [arXiv 2205.13504](https://arxiv.org/abs/2205.13504)
- **Brigato et al. (2025; rev. Jan 2026), "Position: There are no Champions in Long-Term Time Series Forecasting", arXiv 2502.14045.** Trained more than 3,500 networks over 14 datasets and found that slight changes to experimental setups or metrics drastically shift which model looks best. Calls for reproducible hyperparameters and statistical testing. **Relevance:** supports the view that pipeline choices (like stride) can change conclusions. The stride paper names one such choice and gives its mechanism. — [V] [arXiv 2502.14045](https://arxiv.org/abs/2502.14045v1)
- **ICML 2026 position paper, "Current Benchmarking Hinders Real Progress in Deep Learning for Time Series Forecasting".** Argues that benchmarking fails to identify which factors cause performance differences, and proposes a forecasting model card. **Use:** stride and its gcd with the dominant period are natural items for such a card. — [V] [ICML 2026 poster page](https://icml.cc/virtual/2026/poster/67106) (authors not verified)
- **The `drop_last` test-batch bug (TFB; SparseTSF; 2026 code audit).** Inherited from the Informer codebase, it discards the last incomplete test batch, so results depend on batch size (notably ETTh1/ETTh2). TFB gives counts: for ETTh2 at batch 32/64/128, 17/49/113 test samples are dropped. A 2026 audit (arXiv 2611.30685) finds FreTS, Amplifier, PITS, TimeKAN and xPatch still drop the last test batch by default. **Relevance:** the best-known example of a silent data-loader hyperparameter corrupting deep-forecasting results. Stride aliasing is a training-loader counterpart. — [V] [arXiv 2611.30685](https://arxiv.org/html/2611.30685); [TFB GitHub](https://github.com/decisionintelligence/TFB); [SparseTSF arXiv 2405.00946](https://arxiv.org/pdf/2405.00946)
- **Qiu et al. (2024), "TFB: Towards Comprehensive and Fair Benchmarking of Time Series Forecasting Methods", PVLDB 2024 (best-paper nomination).** A unified benchmark that removes evaluation inconsistencies such as drop-last. — [V] [TFB GitHub](https://github.com/decisionintelligence/TFB) (first-author name is [K])
- **"Are We Winning the Wrong Game?" (arXiv 2603.08156, March 2026).** Argues that benchmark-driven competition rewards marginal gains in aggregated pointwise errors. — [V] [arXiv 2603.08156](https://arxiv.org/html/2603.08156v1)
- **Bergmeir & Benítez (2012) / Bergmeir, Hyndman & Koo (2018) on cross-validation for time series; Tashman (2000) on out-of-sample evaluation.** Standard references for rolling-origin evaluation design. — [K] (e.g. Bergmeir, Hyndman & Koo, *Computational Statistics & Data Analysis* 120:70–83, 2018)

### Inferences
- A useful framing is that stride aliasing interacts with evaluation design. If test origins share phase with the training lattice, the shortcut is never penalised, which explains how it could go unnoticed in published benchmarks. This links the paper to Hewamalage et al. and Brigato et al.
- `drop_last` is the closest precedent for "an innocuous loader argument changes results". It makes a good rhetorical comparison in the introduction.

### Gaps
- No reproducibility study found that reports *training stride* as a source of variance. Most LTSF codebases (Informer lineage) use stride 1, so the issue appears mainly in custom or efficiency-motivated pipelines (stride > 1 to cut compute), and in M5-style daily retail setups.
- Zeng et al.'s exact embedding-ablation numbers were not re-fetched.

---

## Q3. Known-future covariates and calendar features in deep forecasters

### Takeaway
All the major deep forecasters treat calendar or time features as known-future inputs aligned to each horizon step (DeepAR, TFT, MQ-RNN, TiDE, N-BEATSx), while Chronos-style foundation models drop them. Empirical work ablates calendar features at the *feature level*. **No source found discusses what happens when a known-future covariate has no variation within an output slot across training samples**, which is the paper's "inert under full aliasing" result.

### Cited Findings
- **DeepAR (Salinas, Flunkert, Gasthaus & Januschowski, *IJF* 2020; arXiv 1704.04110).** Covariates include an "age" feature (time since the series' first observation) plus day-of-week and hour-of-day (hourly data), week-of-year (weekly) and month-of-year (monthly), all standardised. SageMaker docs: DeepAR "draws several training examples at random" from each series, each a pair of adjacent context and prediction windows of fixed length, and derives day-of-week, day-of-month and day-of-year for daily data. **Relevance:** random window origins make DeepAR's default sampling effectively stride-agnostic (every phase appears), which is the coprime regime. The stride paper explains *why* this default matters. — [V] [arXiv 1704.04110](https://arxiv.org/pdf/1704.04110); [AWS SageMaker DeepAR](https://docs.aws.amazon.com/sagemaker/latest/dg/deepar_how-it-works.html)
- **MQ-RNN/MQ-CNN (Wen, Torkkola, Narayanaswamy & Madeka, NeurIPS 2017 workshop; arXiv 1711.11053).** Introduces "forking sequences": training on every time point where a forecast would be made. Known-future covariates feed horizon-specific contexts c_{t+1..t+K} plus a horizon-agnostic context (the horizon-specific detail comes from a secondary source, arXiv 2311.04034). **Relevance:** forking sequences amount to stride 1 by construction, and horizon-specific contexts are exactly the per-output-slot channel that aliasing makes inert. MQTransformer (arXiv 2009.14799) extends the family. — [V] [arXiv 1711.11053](https://arxiv.org/abs/1711.11053v2); [V, secondary] [arXiv 2311.04034](https://arxiv.org/pdf/2311.04034)
- **TiDE (Das et al., TMLR 2023; arXiv 2304.08424).** MLP encoder-decoder that encodes past values and covariates. The decoder combines the latent code with *known future covariates per horizon step* to emit H outputs. With no future covariates, the decoder uses the latent code alone. **Relevance:** a direct MIMO decoder with horizon-aligned covariates, the setup the paper's covariate claim targets. — [V] [arXiv 2304.08424](https://arxiv.org/abs/2304.08424); [Google Research](https://research.google/pubs/long-horizon-forecasting-with-tide-time-series-dense-encoder/)
- **Temporal Fusion Transformer (Lim, Arık, Loeff & Pfister, *IJF* 2021; arXiv 1912.09363).** Splits inputs into static, past-observed and known-future (e.g. calendar) inputs, with variable-selection networks that can down-weight uninformative inputs. **Relevance:** variable selection would be expected to learn ~zero weight for a calendar covariate that is constant per output slot (full aliasing). That gives a testable prediction and an interpretability hook. — [K] [arXiv 1912.09363](https://arxiv.org/abs/1912.09363)
- **N-BEATSx (Olivares, Challu, Marcjasz, Weron & Dubrawski, *IJF* 2023; arXiv 2104.05522).** Adds exogenous variables (including calendar and known-future) to N-BEATS through exogenous basis blocks. N-BEATS/N-BEATSx are pure MIMO models with a fixed output slot per horizon step. — [K] [arXiv 2104.05522](https://arxiv.org/abs/2104.05522)
- **DeepState (Rangapuram et al., NeurIPS 2018)** uses calendar features to drive state-space parameters. **Chronos (Ansari et al., 2024; arXiv 2403.07815)** tokenises values only and deliberately omits time and frequency features. **Relevance:** Chronos-style models cannot use calendar covariates at all, so for them only the positional half of the stride-aliasing claim applies. — [K] [arXiv 2403.07815](https://arxiv.org/abs/2403.07815)
- **Calendar-feature ablations (feature-level, not variation-level).** An energy study found removing calendar features raised 7-day RMSE from 0.110 to 0.125 ([V] [arXiv 2512.03656](https://arxiv.org/html/2512.03656)). A Chronos-2 grid-load study found calendar variables help during fine-tuning, with cyclical encoding best ([V] [arXiv 2609.06656](https://arxiv.org/html/2609.06656)). CITRAS ablates access to future known covariates ([V] [arXiv 2503.24007](https://arxiv.org/html/2503.24007)). DeepTime builds month, day-of-week and hour features chosen by frequency ([V] [arXiv 2207.06046](https://arxiv.org/pdf/2207.06046)). **Difference:** all of these ask *whether* calendar features help. None asks whether they *can* help given how training windows are drawn. The paper's three-regime result (inert, harmful, helpful) is a conditional answer that may explain mixed findings.

### Inferences
- The "inert under full aliasing" result is a direct consequence of identifiability: with gcd(s, P) = P, the covariate value at output slot h is a deterministic function of h, so it is collinear with slot identity and no learner can separate them. "Harmful under partial aliasing" likely arises because the covariate takes only P/gcd distinct values per slot, so the model fits slot × covariate interactions that do not extrapolate to unseen combinations. These are the paper's own claims, not findings from the literature.
- TFT's variable-selection weights, and TiDE's/N-BEATSx's covariate paths, are natural diagnostics for showing inertness empirically.

### Gaps
- **No source found that discusses covariates lacking variation during training in deep forecasters.** This appears to be the paper's clearest novelty point on covariates.
- TFT, N-BEATSx, DeepState and Chronos details are [K]; verify before citing specifics.

---

## Q4. Aliasing and sampling in signal processing: citable textbook analogue

### Takeaway
The analogue is sampling a periodic signal at a rate commensurate with its period (the stroboscopic or wagon-wheel effect): with stride s and period P, the sampled phases form a subgroup of Z_P of size P/gcd(s, P). For citation, use Oppenheim & Schafer (discrete-time) or Oppenheim & Willsky (the sampling chapter, with stroboscopic examples).

### Cited Findings
- **Oppenheim (MIT RES.6-007 "Signals and Systems", Lecture 16 "Sampling").** Introduces aliasing with sinusoids and demonstrates it with a strobe (oscillating spring, rotating fan and disk, water drops). States that higher frequencies fold down to lower ones when the sampling condition is violated. **Use:** a citable, Oppenheim-authored teaching source for the stroboscopic framing. — [V] [MIT OCW lecture 16 notes](https://ocw.mit.edu/courses/res-6-007-signals-and-systems-spring-2011/bee6d28bf21c34b6d2329dc62321cbf9_MITRES_6_007S11_lec16.pdf)
- **Oppenheim, Willsky & Nawab, *Signals and Systems*, 2nd ed., Prentice Hall, 1997, Ch. 7 (Sampling).** A MATLAB teaching page citing this book describes sampling a rotating spot: at some rates it appears to rotate backward (wagon-wheel), and at a commensurate rate it appears frozen (0 Hz). **Use:** "frozen at a commensurate rate" corresponds to full aliasing (every training window sees the same phase), and "apparent backward rotation" to the phase-rotated forecast. — [V, secondary] [Doing Physics with Matlab: aliasing](https://d-arora.github.io/Doing-Physics-With-Matlab/mpDocs/oscAliasing.htm). The exact chapter and figure numbers in the textbook were not verified.
- **Oppenheim & Schafer, *Discrete-Time Signal Processing*, 3rd ed., Pearson, 2010.** Standard reference for the sampling theorem, aliasing, and *downsampling/decimation* (Ch. 4). Downsampling by M is the closest formal analogue to stride-s window sampling. — [K]
- **Shannon (1949), "Communication in the presence of noise", *Proc. IRE* 37(1):10–21; Nyquist (1928).** Original sampling-theorem references. — [K]
- **ASEE (2021) classroom example:** a six-spoke wheel at 4 rev/s looks identical in every frame at 24 fps. This is a clean illustration of commensurate sampling. — [V] [ASEE PEER 36659](https://peer.asee.org/36659)

### Inferences
- The analogy is precise only partly. Classical aliasing concerns *frequency folding* of a band-limited signal. Stride aliasing concerns *which phases of a known period appear in the training set*. That is closer to decimation by s acting on the phase index (the orbit of s in Z_P). The paper should say it borrows the stroboscopic intuition and the commensurability condition, not the Nyquist rate. The coprimality condition gcd(s, P) = 1 is the number-theoretic counterpart: s generates Z_P additively.

### Gaps
- Not verified: the exact section in Oppenheim & Schafer 3rd ed. covering downsampling and aliasing (believed to be §4.6), and whether Oppenheim & Willsky's printed text uses the word "stroboscopic" (the MIT lecture does use a strobe demo).

---

## Q5. Training-sample selection, window sampling and data augmentation for global models

### Takeaway
Window sampling is mostly treated as an *efficiency* or *balance* lever (how many windows, overlap, per-series balance), not as a correctness issue. One industrial platform, Google Vertex AI Forecasting, explicitly offers a stride option and *recommends stride 7 to restrict to one weekday*, which is the aliasing regime presented as a feature. This is a strong motivating example.

### Cited Findings
- **Google Cloud Vertex AI / Gemini Enterprise Agent Platform Forecasting, "rolling window strategies".** Three options. Count (default, at most 100,000,000 windows, randomly sampled when there are more rows); Stride ("uses one out of every X input rows to generate a window… useful for seasonal or periodic inferences. For example, you can limit forecasting to a single day of the week by setting the stride length value to 7"; range 1–1000); and Column (a Boolean column marks window origins). **Relevance:** a production AutoML system that documents a stride equal to the weekly period, with the side effect that the model only ever sees one forecast-origin phase. The stride paper describes what this does to a model asked to forecast from other origins, and why calendar covariates cannot compensate. — [V] [Vertex AI forecasting parameters](https://docs.cloud.google.com/vertex-ai/docs/tabular-data/forecasting-parameters)
- **Hewamalage, Bergmeir & Bandara (2021), "Recurrent neural networks for time series forecasting: current status and future directions", *IJF* 37(1), DOI 10.1016/j.ijforecast.2020.06.008.** A large empirical RNN study using the moving-window input scheme (fixed input window sliding over series). Standard reference for window construction in global RNN forecasting. — [V, bibliographic] [arXiv 1909.00590](https://arxiv.org/abs/1909.00590v3). Their stride choice and its treatment were *not* verified.
- **BLAST (arXiv 2505.17871), balanced sampling for universal forecasting corpora.** Defines the candidate window set as windows every S steps, giving ⌊(T − |W|)/S⌋ + 1 per series. **Relevance:** formalises stride as a corpus-construction parameter for foundation models, with no discussion of seasonal commensurability found in the snippet. — [V] [arXiv 2505.17871](https://arxiv.org/pdf/2505.17871)
- **Stride used to control dataset size in practice.** A PatchTST ensemble study used stride 25 on 50-sample windows (0.45M to 0.88M windows) ([V] [arXiv 2510.21282](https://arxiv.org/html/2510.21282)). The 2026 lightweight-LTSF audit reports training strides of 2 (hourly), 4 (15/10-min) and 1 (daily) ([V] [arXiv 2611.30685](https://arxiv.org/html/2611.30685)). **Note:** stride 2 on hourly data with P = 24 gives gcd 2, which is partial aliasing by the paper's definition, and stride 4 on 15-min data with P = 96 gives gcd 4. The paper could point out that the efficiency strides in common use are not coprime with the dominant period.
- **GPU-utilisation global-model study (MDPI *Electronics* 2026).** Notes that series with more valid windows have proportionally greater influence on optimisation, so pooling needs balance. — [V] [MDPI Electronics 15(17):3798](https://www.mdpi.com/2079-9292/15/17/3798)
- **"Better Batch for Deep Probabilistic Time Series Forecasting" (arXiv 2305.17028).** Studies how mini-batches of training windows are constructed. Shows batch and window composition affects deep probabilistic forecasters. — [V, title only] [arXiv 2305.17028](https://arxiv.org/pdf/2305.17028)
- **Bandara, Hewamalage, Liu, Kang & Bergmeir (2021), "Improving the accuracy of global forecasting models using time series data augmentation", *Pattern Recognition* (arXiv 2008.02663); Montero-Manso & Hyndman (2021), "Principles and algorithms for forecasting groups of time series: locality and globality", *IJF* (arXiv 2008.00444).** Core references for global-model training data (augmentation; how much and what data a global model needs). — [K]
- **GluonTS instance samplers (e.g. `ExpectedNumInstanceSampler`, uniform random origins)** are the library default behind DeepAR-family training. — [K]

### Inferences
- The literature treats stride as a compute and overlap knob. The paper's contribution is to show it is also a *coverage-of-phase* knob, with a closed-form criterion (gcd). Random-origin samplers (DeepAR/GluonTS default) and stride 1 (Informer/LTSF lineage, forking sequences) are safe. Fixed strides > 1 chosen for efficiency or to "align with the season" (Vertex stride 7) are not.

### Gaps
- No study found that compares fixed-stride vs random-origin window sampling with respect to seasonal phase coverage.
- Whether Vertex AI's stride-7 mode is meant for models that are *only ever* served from the same weekday (where aliasing is harmless) is not stated. The doc says it "limit[s] forecasting to a single day of the week", which suggests yes. The paper should note that aliasing is harmless when deployment origins share the training phase.

---

## Q6. Positional / horizon-index effects in direct multi-step (MIMO) forecasting

### Takeaway
Ben Taieb et al. established the strategy taxonomy (recursive, direct, DirRec, MIMO, DIRMO) and found multi-output strategies and deseasonalisation help. The stride-aliasing shortcut is specific to MIMO and direct strategies: each output slot is a separate, position-indexed predictor that can memorise a fixed seasonal phase. No source found analyses horizon-index *shortcuts*.

### Cited Findings
- **Ben Taieb, Bontempi, Atiya & Sorjamaa (2012), "A review and comparison of strategies for multi-step ahead time series forecasting based on the NN5 forecasting competition", *Expert Systems with Applications* 39(8) (arXiv 1108.3259).** Five strategies split into single-output and multiple-output. Tested on 111 NN5 series (daily ATM withdrawals with strong weekly seasonality). Multiple-output strategies did best, deseasonalisation improved accuracy, and input selection worked better combined with deseasonalisation. **Relevance/difference:** the paper extends this taxonomy with a failure mode unique to fixed-slot (MIMO/direct) outputs under phase-restricted training. The NN5 finding that deseasonalisation helps fits the aliasing mechanism: removing the seasonal component removes what the shortcut memorises. — [V] [arXiv 1108.3259](https://www.arxiv.org/abs/1108.3259); [Monash record](https://research.monash.edu/en/publications/a-review-and-comparison-of-strategies-for-multi-step-ahead-time-s/)
- **Ben Taieb & Atiya (2016), bias-variance analysis of multi-step strategies, *IEEE TNNLS*.** Gives the conditions under which each strategy is preferable. — [V] [UMONS PDF](https://orbi.umons.ac.be/bitstream/20.500.12907/43363/1/2016_ieeetnnls_biasvar.pdf)
- **Multi-output ensembles for multi-step forecasting (arXiv 2306.14563).** Recent MIMO-strategy follow-up. — [V, title only] [arXiv 2306.14563](https://arxiv.org/pdf/2306.14563)
- **MQ-RNN horizon-specific contexts** (see Q3): an explicit per-horizon-slot conditioning channel. — [V] [arXiv 1711.11053](https://arxiv.org/abs/1711.11053v2)
- **Timestamp and positional embeddings in LTSF Transformers** (Informer, Zhou et al., AAAI 2021, "global time stamp" embeddings; Zeng et al. 2023 embedding ablations). — [K]

### Inferences
- Recursive (autoregressive) one-step models such as DeepAR at inference should be *less* exposed to the positional shortcut, because one shared output head is reused across horizons. They could still learn phase from the "age" feature or from lags if the training lattice is aliased. The paper could test MIMO against autoregressive heads as a mechanism check. This is a hypothesis, not a finding.

### Gaps
- No literature found that explicitly names the output-slot index as a learnable seasonal-phase cue in MIMO forecasters. Informer timestamp-embedding details are [K].
