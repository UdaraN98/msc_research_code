# Training-window stride defaults in open-source forecasting libraries, and whether they warn about stride/seasonality interactions

Method and versions: the latest PyPI wheels as of 2026-12-07 were downloaded and their source was read directly: **neuralforecast 3.4.0, darts 0.48.1, gluonts 0.17.0, pytorch-forecasting 1.8.0, tsai 1.0.1, sktime 1.3.0** (all confirmed as the current PyPI version via `pypi.org/pypi/<pkg>/json`). "Verified" means read in that installed source or in the official docs/issues linked. The GitHub links below point to the branch head of each file. The claims were checked against the wheel versions listed, so line numbers may differ slightly on the current branch. "Inferred" items are my reasoning from the verified code, not something a library states.

## Q0. Cross-library summary table

### Takeaway
None of the six open-source libraries uses a seasonal-period-sized training stride **by default**. Their defaults are stride 1 (every window), or random sampling in GluonTS. None of their docs warns about stride vs seasonal period. The realistic triggers are opt-in settings: neuralforecast's **Auto\* models search `step_size ∈ {1, h}` by default** (so h=7 daily / h=24 hourly is sampled automatically), Darts `fit(stride=output_chunk_length)`, tsai `SlidingWindow(stride=None)` (stride = window_len), and PTF-v2 `window_stride`. One commercial product (Google Vertex AI Forecasting, not open-source) explicitly *recommends* stride 7 for weekly behaviour.

### Cited Findings

| Library (version read) | Parameter(s) controlling training-window sampling | Default | Sampling scheme | Calendar / known-future features by default? | Doc warning about stride/seasonality | Doc / source link |
|---|---|---|---|---|---|---|
| **Nixtla neuralforecast 3.4.0** | `step_size`, `windows_batch_size`, `start_padding_enabled`, `input_size`, `training_data_availability_threshold` | `step_size=1` (all models); `windows_batch_size=1024` (MLP/NHITS/NBEATS/TFT/PatchTST/TiDE/DeepAR etc.), `128` (RNN/LSTM/GRU/TCN/xLSTM/DilatedRNN), `32` (multivariate: TSMixer, iTransformer, SOFTS, TimeMixer, StemGNN, TimeXer…), `64` (TimesNet); `start_padding_enabled=False`; `input_size` required for most models, `-1` (=3·h) for recurrent ones. **Auto\* models: `step_size ~ choice([1, h])`** | Fixed-stride grid built with `torch.unfold(step=step_size)` anchored at series start (index 0 of padded series), then a **random subset** of `windows_batch_size` windows drawn per training step (`randperm`, or `randint` with replacement if fewer windows exist) | No. `futr_exog_list=None`. Helper `augment_calendar_df` and `time_features_from_frequency_str` exist in `neuralforecast.utils` but are opt-in | None found. Docstring only: "step size between each window of temporal data" | [_base_model.py](https://github.com/Nixtla/neuralforecast/blob/main/neuralforecast/common/_base_model.py), [auto.py](https://github.com/Nixtla/neuralforecast/blob/main/neuralforecast/auto.py), [NHITS docs](https://nixtlaverse.nixtla.io/neuralforecast/models.nhits.html) |
| **Darts 0.48.1** (TorchForecastingModel and SKLearnModel) | `fit(stride=..., max_samples_per_ts=..., sample_weight=...)` | `stride=1`, `max_samples_per_ts=None` (no cap; if set, keeps the most recent samples), `sample_weight=None` | Every window (stride 1), **anchored at the end of each series**; deterministic index set, shuffled by DataLoader | No. `add_encoders=None` (calendar encoders are opt-in). TFTModel *raises* without future covariates unless `add_relative_index=True` (default False) | Generic: "This should be used with caution as it might introduce bias in the forecasts." Seasonality is not mentioned | [TorchForecastingModel API](https://unit8co.github.io/darts/generated_api/darts.models.forecasting.torch_forecasting_model.html), [training_dataset.py](https://github.com/unit8co/darts/blob/master/darts/utils/data/torch_datasets/training_dataset.py) |
| **GluonTS 0.17.0** (torch models) | `train_sampler: InstanceSampler` | `ExpectedNumInstanceSampler(num_instances=1.0, min_future=prediction_length)` in DeepAR, TFT, SimpleFeedForward, PatchTST, DLinear, LagTST | **Random**: each eligible time point is chosen independently with prob `p = num_instances / avg_length`. No fixed stride. `UniformSplitSampler(p)` is also Bernoulli; `ValidationSplitSampler`/`TestSplitSampler` take only the last point | **Yes for DeepAR and TFT**: `time_features_from_frequency_str(freq)` (daily → day_of_week, day_of_month, day_of_year; hourly → + hour_of_day). DeepAR also takes frequency-derived lags (`get_lags_for_frequency`). SimpleFeedForward/PatchTST/DLinear/LagTST estimators don't use time features | None found | [sampler.py](https://github.com/awslabs/gluonts/blob/dev/src/gluonts/transform/sampler.py), [time_feature/_base.py](https://github.com/awslabs/gluonts/blob/dev/src/gluonts/time_feature/_base.py), [DeepAR estimator](https://github.com/awslabs/gluonts/blob/dev/src/gluonts/torch/model/deepar/estimator.py) |
| **PyTorch Forecasting 1.8.0**, v1 `TimeSeriesDataSet` | `predict_mode`, `min_prediction_idx`, `min/max_encoder_length`, `min/max_prediction_length`, `randomize_length`, `allow_missing_timesteps` | `predict_mode=False`, `min_prediction_idx`=first time_idx, `max_encoder_length=30`, `min_encoder_length=max_encoder_length`, `max_prediction_length=1`, `randomize_length=False`, `allow_missing_timesteps=False` | **Every possible window** (a sequence starting at every time step; no stride parameter exists in v1). Shuffled when `to_dataloader(train=True)` | No. Known-future features must be listed by the user (`time_varying_known_*`). `add_relative_time_idx=False` by default | None found | [_timeseries.py](https://github.com/sktime/pytorch-forecasting/blob/main/pytorch_forecasting/data/timeseries/_timeseries.py), [API docs](https://pytorch-forecasting.readthedocs.io/en/stable/api/pytorch_forecasting.data.timeseries.TimeSeriesDataSet.html) |
| PyTorch Forecasting 1.8.0, v2 `TslibDataModule` | `window_stride` | `1` | Fixed-stride `range(0, …, window_stride)` anchored at series start | No | None. Doc: "The stride for the sliding window." | [_tslib_data_module.py](https://github.com/sktime/pytorch-forecasting/blob/main/pytorch_forecasting/data/data_module/_tslib_data_module.py) |
| **tsai 1.0.1** | `SlidingWindow(window_len, stride=1, start=0, padding="post", horizon=1, …)`; `get_forecasting_splits(..., stride=1)` | `stride=1`; **`stride=None` → `stride=window_len` (non-overlapping)** | Fixed stride. `SlidingWindow` with `padding="post"` anchors from the series start. `get_usable_idxs` anchors from the end (`usable_idxs[::-stride][::-1]`) | No | None found. Doc: "n datapoints the window is moved ahead along the sequence. Default: 1. If None, stride=window_len (no overlap)" | [preparation.py](https://github.com/timeseriesAI/tsai/blob/main/tsai/data/preparation.py), [validation.py](https://github.com/timeseriesAI/tsai/blob/main/tsai/data/validation.py), [docs](https://timeseriesai.github.io/tsai/data.preparation.html) |
| **sktime 1.3.0** reduction (`make_reduction`) | `window_length`, `windows_identical` | `window_length=10`, `windows_identical=True`, `strategy="recursive"` | **Every time point** (lag-embedding matrix, stride 1). No stride parameter | No (calendar features are an opt-in transformer; *inferred*, not checked) | None found | [_reduce.py](https://github.com/sktime/sktime/blob/main/sktime/forecasting/compose/_reduce.py) |
| sktime 1.3.0 splitters (evaluation/CV only, **not** training windows) | `step_length` | `SlidingWindowSplitter(fh=1, window_length=10, step_length=1)`; `ExpandingWindowSplitter(fh=1, initial_window=10, step_length=1)` | Fixed step between CV cutoffs | n/a | None found | [slidingwindow.py](https://github.com/sktime/sktime/blob/main/sktime/split/slidingwindow.py), [expandingwindow.py](https://github.com/sktime/sktime/blob/main/sktime/split/expandingwindow.py) |
| *Google Vertex AI Forecasting (commercial, for contrast)* | Rolling-window strategy: Count / Stride / Column | Count (max 100,000,000 windows; random sampling of rows if exceeded) | Stride option: "uses one out of every X input rows to generate a window" (1–1000) | Holiday features only if regions are given | **Recommends** seasonal stride: "This option is useful for seasonal or periodic inferences. For example, you can limit forecasting to a single day of the week by setting the stride length value to 7." | [Vertex AI forecasting parameters](https://docs.cloud.google.com/vertex-ai/docs/tabular-data/forecasting-parameters) |

### Inferences
- Under default settings, none of the six open-source libraries produces phase-restricted training contexts. Each one samples every offset (stride 1) or uniform random points. The aliasing risk comes from user-chosen or tuner-chosen strides.
- GluonTS is doubly protected: random origins *and* default calendar features (for DeepAR/TFT). Calendar features alone would let a model recover phase even with a strided sampler.

### Gaps
- I did not check MLForecast/StatsForecast (not window-sampled neural training), Chronos/TimesFM fine-tuning scripts, Merlion, Kats or PyPOTS.

## Q1. Nixtla neuralforecast: `step_size`, `windows_batch_size`, `start_padding_enabled`, `input_size`, and how training windows are sampled

### Takeaway
`step_size` defaults to 1 for every model. Windows sit on a fixed `step_size` grid anchored at the (padded) series start, and each training step draws a random subset of `windows_batch_size` windows from that grid. **The default Auto\* hyperparameter search space draws `step_size` from `{1, h}`**. So for horizon h=7 on daily data, or h=24 on hourly data, half the tuner's trials train on stride = seasonal period, and no calendar features are added unless the user supplies `futr_exog_list`. This is the most direct library-default trigger of the claimed failure mode that I found.

### Cited Findings
- Base-class signature: `windows_batch_size: int`, `start_padding_enabled: bool`, `training_data_availability_threshold=0.0`, `step_size: int = 1` (`_base_model.py` lines ~380–388, v3.4.0) — [source](https://github.com/Nixtla/neuralforecast/blob/main/neuralforecast/common/_base_model.py)
- Per-model defaults (v3.4.0, every model file has `step_size: int = 1`, `start_padding_enabled=False`):
  - `windows_batch_size=1024`: MLP, NBEATS, NBEATSx, NHITS, TFT, PatchTST, TiDE, DLinear, NLinear, DeepAR, DeepNPTS, BiTCN, KAN, Informer, Autoformer, FEDformer, VanillaTransformer, TimeLLM.
  - `128`: RNN, LSTM, GRU, TCN, DilatedRNN, xLSTM.
  - `64`: TimesNet.
  - `32`: TSMixer, TSMixerx, iTransformer, MLPMultivariate, SOFTS, StemGNN, TimeMixer, TimeXer, RMoK, XLinear.
  - Source: model files under [neuralforecast/models](https://github.com/Nixtla/neuralforecast/tree/main/neuralforecast/models)
- `input_size` has no default for most models (required). Recurrent models default to `input_size=-1`, documented as "Default -1 uses 3 * horizon" (lstm.py) — [source](https://github.com/Nixtla/neuralforecast/blob/main/neuralforecast/models/lstm.py)
- The docstrings conflict with the code. NHITS's docstring says "windows_batch_size (int): number of windows to sample in each training batch, default uses all", but the signature default is 1024. The "use all" branch runs only when `windows_batch_size=None` — [nhits.py](https://github.com/Nixtla/neuralforecast/blob/main/neuralforecast/models/nhits.py), [_base_model.py](https://github.com/Nixtla/neuralforecast/blob/main/neuralforecast/common/_base_model.py)
- Window construction in `_create_windows(step="train")` (v3.4.0):
  1. The series is padded on the right by `h` zeros, and on the left by `input_size-1` zeros only if `start_padding_enabled`.
  2. `windows = temporal.unfold(dimension=-1, size=input_size+h, step=self.step_size)`, so window starts are 0, s, 2s, … from the start of the padded series.
  3. Windows are filtered by `available_mask` (default threshold 0.0 means at least 1 available point in-sample and out-of-sample).
  - [source](https://github.com/Nixtla/neuralforecast/blob/main/neuralforecast/common/_base_model.py)
- `training_step`: if `n_windows < windows_batch_size`, it draws `torch.randint` with replacement. Otherwise it takes `torch.randperm(n_windows)[:windows_batch_size]`. If `windows_batch_size is None`, it takes all windows (`torch.arange`) — [source](https://github.com/Nixtla/neuralforecast/blob/main/neuralforecast/common/_base_model.py)
- Auto models: `get_default_config` sets `config["step_size"] = tune.choice([1, h])` in 30 of 36 Auto classes. Those are AutoDeepAR, AutoBiTCN, AutoxLSTM, AutoMLP, AutoNBEATS, AutoNBEATSx, AutoNHITS, AutoDLinear, AutoNLinear, AutoTiDE, AutoDeepNPTS, AutoKAN, AutoTFT, AutoVanillaTransformer, AutoInformer, AutoAutoformer, AutoFEDformer, AutoPatchTST, AutoiTransformer, AutoTimeXer, AutoTimesNet, AutoStemGNN, AutoTSMixer, AutoTSMixerx, AutoMLPMultivariate, AutoSOFTS, AutoSOFTSSharp, AutoTimeMixer, AutoRMoK and AutoXLinear. In-code comment: "Rolling windows with step_size=1 or step_size=h". AutoNHITS's `input_size_multiplier` is `[1,2,3,4,5]` (input_size = h·k) — [auto.py](https://github.com/Nixtla/neuralforecast/blob/main/neuralforecast/auto.py)
- Calendar features: models take `futr_exog_list` (default None). `neuralforecast.utils` provides opt-in `augment_calendar_df(df, freq)` and `time_features_from_frequency_str` — [utils.py](https://github.com/Nixtla/neuralforecast/blob/main/neuralforecast/utils.py)
- `cross_validation`/`predict` have a separate `step_size=1` (stored as `predict_step_size`) that controls spacing between evaluation windows, not training — [_base_model.py](https://github.com/Nixtla/neuralforecast/blob/main/neuralforecast/common/_base_model.py); docs describe CV `step_size` as "distance between each window", with step_size=h giving non-overlapping windows — [CV tutorial](https://nixtlaverse.nixtla.io/neuralforecast/docs/tutorials/cross_validation.html)
- A maintainer explained random window subsampling in 2022 (older WindowsDataset API): "first it samples a series, then it creates rolling windows and then samples the windows from it… We don't use all the windows during optimization because that breaks the gradient correlations." — [issue #256](https://github.com/Nixtla/neuralforecast/issues/256)
- No neuralforecast doc, docstring or issue that I found relates `step_size` to seasonal period. Searches returned only CV-related step_size material — [CV docs](https://nixtlaverse.nixtla.io/neuralforecast/docs/capabilities/cross_validation.html)

### Inferences
- Because the grid is anchored at the start of each (padded) series, training forecast origins sit at `input_size - 1 + k·s` (relative to the unpadded start when `start_padding_enabled=False`). The inference origin (last observation, index T-1) shares their phase mod gcd(s, P) only if `(T - input_size) ≡ 0 (mod gcd(s, P))`. So with s=7 on daily data, the inference origin matches the training phase in only about 1 in 7 cases of (T, input_size) chosen at random. Otherwise every training context is phase-shifted relative to inference.
- In a panel whose series share a common start date (e.g. M5 / CA_1), all series give the *same* phase set. Panels with staggered start dates would partly cover other phases across series.
- Random `randperm` subsampling does not help. It samples *from the strided grid*, so it cannot reach phases that are off the grid.
- Auto\* defaults make the trigger reachable without the user ever setting `step_size`. The tuner may even prefer `step_size=h` if the validation window's origin happens to share phase with the training grid.

### Gaps
- I couldn't confirm when `step_size ∈ {1,h}` entered the Auto search space, or whether Nixtla gave a rationale beyond the code comment.
- No GitHub issue was found reporting phase-shifted forecasts from `step_size`.

## Q2. Darts: how torch models build training samples; stride / sample-weight / `max_samples_per_ts`

### Takeaway
Darts trains on every window by default (`stride=1`), indexed **from the end of each series**. An opt-in `fit(stride=...)` was added in v0.36.0 (June 2025) for both torch and sklearn models. Its docstring gives only a generic warning: it "might introduce bias". A maintainer warned specifically against setting stride = inference cadence. Calendar encoders are opt-in.

### Cited Findings
- `TorchForecastingModel.fit(..., max_samples_per_ts=None, sample_weight=None, val_sample_weight=None, stride=1, ...)`. The docstring says: "stride: The number of time steps between consecutive samples, applied starting from the end of the series. The same stride will be applied to both the training and evaluation set (if supplied). This should be used with caution as it might introduce bias in the forecasts." (v0.48.1) — [API docs](https://unit8co.github.io/darts/generated_api/darts.models.forecasting.torch_forecasting_model.html)
- `max_samples_per_ts` doc: "This parameter upper-bounds the number of training samples per time series (taking only the most recent samples in each series). Leaving to None does not apply any upper bound." — same source
- `sample_weight` supports per-observation weights, or `"linear"`/`"exponential"` time decay; default None — same source
- `SKLearnModel.fit` has the same `stride=1` and the same caution text — [sklearn_model.py](https://github.com/unit8co/darts/blob/master/darts/models/forecasting/sklearn_model.py)
- Dataset indexing (`TorchTrainingDataset._get_end_of_output_idx`): `n_samples = ceil((len(series) - size_of_both_chunks + 1) / stride)`; `end_of_output_idx = len(series) - (i mod n_samples)·stride`. The windows are therefore anchored at the series end — [training_dataset.py](https://github.com/unit8co/darts/blob/master/darts/utils/data/torch_datasets/training_dataset.py)
- Release history: v0.36.0 (2025-06-29) "Added parameter `stride` to `*TorchTrainingDatset` to apply a stride between two consecutive training samples" and "Added support for training any `SKLearnModel` (`RegressionModel`) and `TorchForecastingModel` with stridden training samples by passing parameter `stride` to `fit()`", both via PR #2624 — [release notes](https://unit8co.github.io/darts/release_notes/RELEASE_NOTES.html)
- Issue #2621 (Dec 2024): a user wanted stride = `output_chunk_length` to mimic once-a-day inference. Maintainer madtoinou replied that the default stride is 1 because users want as many samples as possible. He warned "there are considerable risk of introducing undesired bias in the model" and said "Even if you train the model once a day, at a given hour, you ideally want to use all the historical data." Seasonality was not mentioned. The issue was closed via PR #2624 — [issue #2621](https://github.com/unit8co/darts/issues/2621)
- Calendar features: `add_encoders=None` by default in TorchForecastingModel and SKLearnModel. TFTModel has `add_relative_index=False` and raises "TFTModel requires future covariates…" if none are given (v0.48.1 tft_model.py) — [tft_model.py](https://github.com/unit8co/darts/blob/master/darts/models/forecasting/tft_model.py)

### Inferences
- Because Darts anchors at the series end, training origins are at `len - ocl - k·stride` (ocl = `output_chunk_length`). With the issue-#2621 setting `stride = ocl`, the training origins share phase with a `predict()` issued right after the training end. So the phase-shift failure would *not* show in that immediate forecast. It would show in `historical_forecasts`/backtests from other origins, or when predicting from a series longer than the training series by a non-multiple of gcd(stride, P). The bias is therefore easy to miss in Darts.
- If stride is not a multiple of ocl, e.g. ocl=1 and stride=7, the training origins sit at `len - 1 - 7k`. That is one step off the inference origin `len`, so even the immediate forecast is phase-shifted.

### Gaps
- No Darts doc or issue discusses stride relative to seasonal period specifically.

## Q3. GluonTS: InstanceSampler types, defaults, and default time features

### Takeaway
GluonTS samples training origins **randomly** (independent Bernoulli per time point) by default, so there is no fixed stride. DeepAR and TFT also add frequency-derived calendar features by default. Under defaults GluonTS is structurally immune to stride aliasing. It is exposed only if a user writes a custom strided sampler.

### Cited Findings
- `InstanceSampler` base: draws indices in `[min_past, len - min_future]`, with defaults `axis=-1, min_past=0, min_future=0` — [sampler.py](https://github.com/awslabs/gluonts/blob/dev/src/gluonts/transform/sampler.py)
- The sampler classes behave as follows — all in [sampler.py](https://github.com/awslabs/gluonts/blob/dev/src/gluonts/transform/sampler.py):
  - `NumInstanceSampler(N)` draws `np.random.randint(a, b+1, size=N)`.
  - `UniformSplitSampler(p)` keeps each point with fixed probability `p`.
  - `ExpectedNumInstanceSampler(num_instances, min_instances=0)` keeps each point with `p = num_instances / avg_length`, where avg_length is a running average over series seen so far.
  - `BucketInstanceSampler` samples with probability inversely proportional to the scale-histogram count.
  - `PredictionSplitSampler` (used by `ValidationSplitSampler` and `TestSplitSampler`) "Always selects the last time point".
- Default `train_sampler = ExpectedNumInstanceSampler(num_instances=1.0, min_future=prediction_length)` in the torch DeepAR, TFT, SimpleFeedForward, PatchTST, DLinear and LagTST estimators (v0.17.0). DeepAR's `num_batches_per_epoch` defaults to 50 — [DeepAR estimator](https://github.com/awslabs/gluonts/blob/dev/src/gluonts/torch/model/deepar/estimator.py)
- DeepAR: `time_features` defaults to `time_features_from_frequency_str(self.freq)`, and `lags_seq` defaults to `get_lags_for_frequency(freq)`. TFT estimator: `time_features_from_frequency_str(self.freq)` if None — [DeepAR estimator](https://github.com/awslabs/gluonts/blob/dev/src/gluonts/torch/model/deepar/estimator.py), [DeepAR module](https://github.com/awslabs/gluonts/blob/dev/src/gluonts/torch/model/deepar/module.py), [TFT estimator](https://github.com/awslabs/gluonts/blob/dev/src/gluonts/torch/model/tft/estimator.py)
- `time_features_from_frequency_str` mapping: Day/BusinessDay → `[day_of_week, day_of_month, day_of_year]`; Hour → `[hour_of_day, day_of_week, day_of_month, day_of_year]`; Week → `[day_of_month, week_of_year]`; Month → `[month_of_year]` — [time_feature/_base.py](https://github.com/awslabs/gluonts/blob/dev/src/gluonts/time_feature/_base.py)
- The SimpleFeedForward, PatchTST, DLinear and LagTST estimators contain no `time_feat` references. They are context-only models without calendar inputs (verified by search of v0.17.0 source).

### Inferences
- Random origins give all phases in expectation, so PatchTST/DLinear in GluonTS (no calendar inputs) are protected by the sampler rather than by features.

### Gaps
- I found no GluonTS doc discussing samplers with respect to seasonality.

## Q4. PyTorch Forecasting: TimeSeriesDataSet sampling and TFT calendar features

### Takeaway
v1 `TimeSeriesDataSet` builds **every possible subsequence** (one per start time step) and has no stride option. `predict_mode=True` keeps only the last window per series. The newer v2 `TslibDataModule` has `window_stride=1`. TFT does not add calendar features automatically. Users must declare them as known covariates.

### Cited Findings
- Defaults (v1.8.0): `max_encoder_length=30`, `min_encoder_length=max_encoder_length`, `min_prediction_idx` = first `time_idx` in the data, `max_prediction_length=1`, `allow_missing_timesteps=False`, `add_relative_time_idx=False`, `randomize_length=False` (True → Beta(0.2, 0.05)), `predict_mode=False` — [_timeseries.py](https://github.com/sktime/pytorch-forecasting/blob/main/pytorch_forecasting/data/timeseries/_timeseries.py), [API docs](https://pytorch-forecasting.readthedocs.io/en/stable/api/pytorch_forecasting.data.timeseries.TimeSeriesDataSet.html)
- `predict_mode` doc: "If True, the TimeSeriesDataSet will only create one sequence per time series (i.e. only from the latest provided samples)… If False, the TimeSeriesDataSet will create subsequences by sliding a window over the data samples. For training use cases, it's preferable to set predict_mode=False to get all subseries." — same source
- `_construct_index` comment: "we start a sequence on every time step… ensure that there is a sequence that finishes on every timestep". It then filters by min length and `min_prediction_idx` — same source
- `min_prediction_idx` doc: "minimum `time_idx` from where to start predictions. This parameter can be useful to create a validation or test set." — same source
- No `stride`/`step` parameter in the v1 dataset (search of v1.8.0 source). The v2 `TslibDataModule` has `window_stride: int = 1`, documented as "The stride for the sliding window", and it builds windows via `range(0, max_prediction_idx - context_length, stride)` — [_tslib_data_module.py](https://github.com/sktime/pytorch-forecasting/blob/main/pytorch_forecasting/data/data_module/_tslib_data_module.py)
- `to_dataloader(train=True)` "Will shuffle and drop last batch if True" — [_timeseries.py](https://github.com/sktime/pytorch-forecasting/blob/main/pytorch_forecasting/data/timeseries/_timeseries.py)

### Inferences
- With v1 defaults, every phase is represented, so aliasing would require users to subsample the dataset themselves (e.g. via a custom sampler or by filtering `index`). v2's `window_stride` is the only built-in knob.
- TFT's known-future inputs are whatever the user lists, so a TFT given no calendar columns is in the "no calendar inputs" regime.

### Gaps
- I did not verify whether TFT `from_dataset` injects any time index feature beyond the optional `add_relative_time_idx`.

## Q5. tsai SlidingWindow and sktime windowing

### Takeaway
tsai's `stride` defaults to 1, but its documented `stride=None` shortcut gives non-overlapping windows (stride = window_len). With seasonal-multiple lookbacks such as 168 h or 28 d, this is a common way to land on a seasonal-multiple stride. sktime's reduction forecasters use every time point. Its `step_length` (default 1) belongs to evaluation splitters, not training-window sampling.

### Cited Findings
- tsai `SlidingWindow(window_len, stride=1, start=0, pad_remainder=False, padding="post", …, horizon=1, seq_first=True, …)`. Doc: "stride: n datapoints the window is moved ahead along the sequence. Default: 1. If None, stride=window_len (no overlap)". With `pad_remainder=False`, padding "indicates the starting point to create the sequence ('pre' from the end, and 'post' from the beginning)" (v1.0.1) — [preparation.py](https://github.com/timeseriesAI/tsai/blob/main/tsai/data/preparation.py), [docs](https://timeseriesai.github.io/tsai/data.preparation.html)
- `SlidingWindowPanel(window_len, unique_id_cols, stride=1, start=0, …)` has the same stride semantics — same source
- tsai `get_forecasting_splits(..., stride=1)`. `get_usable_idxs` applies `usable_idxs[::-stride][::-1]`, which anchors from the series end — [validation.py](https://github.com/timeseriesAI/tsai/blob/main/tsai/data/validation.py)
- sktime `make_reduction(estimator, strategy="recursive", window_length=10, scitype="infer", transformers=None, pooling="local", windows_identical=True)`. `_sliding_window_transform_local` builds a lag matrix over all time points (stride 1) with no stride option (v1.3.0) — [_reduce.py](https://github.com/sktime/sktime/blob/main/sktime/forecasting/compose/_reduce.py)
- sktime splitters: `SlidingWindowSplitter(fh=1, window_length=10, step_length=1)`, `ExpandingWindowSplitter(fh=1, initial_window=10, step_length=1)`. These generate CV folds, and the docs' examples use `step_length=12` with `initial_window=24` — [expandingwindow.py](https://github.com/sktime/sktime/blob/main/sktime/split/expandingwindow.py), [sameloc.py](https://github.com/sktime/sktime/blob/main/sktime/split/sameloc.py)
- sktime's neuralforecast adapters (`NeuralForecastRNN`, `NeuralForecastLSTM`) pass through `futr_exog_list=None` by default and don't expose `step_size` in the parts I checked — [neuralforecast.py](https://github.com/sktime/sktime/blob/main/sktime/forecasting/neuralforecast.py)

### Inferences
- tsai's `stride=None` is the most "innocent-looking" trigger. With window_len a multiple of the season, as is common (168 for hourly, 28 or 364 for daily), stride = window_len aliases to a single phase. tsai models (InceptionTime, PatchTST, etc.) get no calendar features unless the user adds them.

### Gaps
- I didn't check whether sktime's `DateTimeFeatures` transformer is ever applied by default in any pipeline (assumed opt-in).

## Q6. Explicit discussion of stride relative to seasonal period

### Takeaway
I found **no** open-source library doc, tutorial or GitHub issue that warns that a seasonal-multiple training stride causes phase-restricted contexts or phase-shifted forecasts. The closest items are Darts' generic "might introduce bias" caveat (plus a maintainer comment against stride = inference cadence), and Google Vertex AI's docs, which take the *opposite* stance and recommend stride 7 for weekly targeting.

### Cited Findings
- Darts docstring: "This should be used with caution as it might introduce bias in the forecasts." — [Darts API](https://unit8co.github.io/darts/generated_api/darts.models.forecasting.torch_forecasting_model.html)
- Darts maintainer: "there are considerable risk of introducing undesired bias in the model" when the stride mimics the inference schedule. Seasonality is not mentioned — [issue #2621](https://github.com/unit8co/darts/issues/2621)
- Vertex AI: "Agent Platform uses one out of every X input rows to generate a window… This option is useful for seasonal or periodic inferences. For example, you can limit forecasting to a single day of the week by setting the stride length value to 7." Default strategy is Count — [Vertex AI docs](https://docs.cloud.google.com/vertex-ai/docs/tabular-data/forecasting-parameters)
- neuralforecast: no seasonality wording around `step_size`. Its own Auto search space uses `{1, h}` — [auto.py](https://github.com/Nixtla/neuralforecast/blob/main/neuralforecast/auto.py)

### Inferences
- Vertex AI's framing implies that seasonal strides are intended *to align training origins with a known inference phase*. That works only if inference always happens at that phase, which is the same alignment condition that, when violated, produces the phase-shift failure. It is the explicit, documented version of the risk the claim describes.
- This gap supports a "not documented in library ecosystems" novelty statement, with the caveat that the search covered docs and issues reachable by web search and source grep, not exhaustive issue-tracker trawls.

### Gaps
- I didn't exhaustively search GitHub issue trackers (only web search plus targeted fetches). A full-text GitHub search for "step_size" + "season" or "stride" + "weekly" in Nixtla/neuralforecast, unit8co/darts and timeseriesAI/tsai could still turn up an unreported discussion.
- I found no academic paper or blog that names "stride aliasing" for forecasting training windows. The searches returned only unrelated windowing/lookback papers.
