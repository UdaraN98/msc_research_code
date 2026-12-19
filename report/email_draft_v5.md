**Subject:** Thesis and paper drafts, with a summary of the work and main findings

**Attachments:** thesis_draft.pdf, paper_draft.pdf

---

Dear [Supervisor],

I have attached full first drafts of my thesis and of a paper based on its core chapter. The experiments are finished. The focus has shifted since my September report: the thesis now centres on why the models first failed, because that turned out to be the more important result.

**How the work developed**

- **June:** I compared state space models (Mamba and S4D) with LightGBM, exponential smoothing, an LSTM and N-BEATS on one Walmart store from the M5 data. Mamba did badly, with a WRMSSE of 1.28 against 0.50 for LightGBM.
- **August to September:** I traced this to how the training data were cut. Taking one training window every seven days meant every window ended on the same weekday, and the forecasts came out exactly two days out of step with the week. Changing the window spacing and adding calendar inputs brought Mamba to 0.49.
- **December:** I studied the failure in its own right, which I call stride aliasing. This covered the theory, four model families (Mamba, S4D, LSTM, MLP), synthetic data and three real datasets: M5, NN5 cash withdrawals and hourly electricity load.

**Main findings**

1. **The failure depends on when the forecast is issued.** The models learn the weekly pattern from the position of each output, not from the data. They are accurate from the weekday they were trained on and wrong from the others. The same trained Mamba models score 0.51–0.58 from the trained weekday and 1.34–1.58 from two days later. The pattern holds in every model family and dataset I tested.
2. **Calendar inputs do not repair it.** I show mathematically that, under this kind of sampling, the training data cannot determine the calendar effects. In the M5 experiments, adding them made some random seeds better and others worse, in all four families.
3. **The fix is simple.** Either use a spacing that shares no factor with the season (five days instead of seven), or keep seven and give each series a random starting offset. The random offset worked as well as the five-day spacing in the three families I tried it on.
4. **It is easy to run into.** None of the six forecasting libraries I checked does this by default, but one library's automatic tuner can select it, Google's Vertex AI documentation suggests a seven-day stride, and I found published code that uses such spacings.
5. **Mamba matches LightGBM but does not beat it.** The scores are 0.491 and 0.495 on the original test window. On two earlier windows each model wins one, and only LightGBM's win is statistically significant.
6. **Reconciliation does not help on this store.** No method improved on simply summing the item forecasts. The 30% gain I reported earlier came from the sampling problem.

**What is new, and what is not**

Saleem et al. published a closely related paper on 3 December. They showed that window spacing limits which seasonal phases a model sees, and that a spacing with no common factor fixes it, so I credit both to them. They do not explain why the models fail, test calendar inputs or state space models, or offer a way to detect the problem from forecasts. Those are my contributions.

**Corrections to my September report**

- Three baselines were faulty. Corrected, exponential smoothing with MinTrace goes from 2.59 to 0.58 and N-BEATS from 1.60 to 0.79. The LSTM's 0.76 was scored on the wrong dates and should be disregarded; on the two earlier windows it scores 0.82 and 0.76.
- The validation curves I used to justify 10 training epochs were not properly held out. I kept 10 epochs as a fixed budget, but those curves are not evidence for it.

**Main limitations**

The M5 results cover one store. There is also no untouched final test window: I added some of the experiments after seeing results on the same two windows used for evaluation. In the drafts themselves, I still have to check some of the references against the published versions.

**Where I need your input**

1. Who should be listed as authors on the paper, and in what order?
2. Are you happy with the *International Journal of Forecasting* as the target? Its Q1 ranking is in business and economics categories, so I need to know whether that meets the programme's requirement.
3. May I post a preprint soon? Saleem et al. name LSTMs and Transformers as their next step, so timing matters.

If time is short, Chapter 5 of the thesis is the part I would most value your comments on.

Best regards,
Udara
