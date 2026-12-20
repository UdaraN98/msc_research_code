# Supplement: code for "Calendar Covariates Cannot Repair Stride Aliasing"

This archive holds the code, configurations, tests, the pre-specification of
the confirmatory tests and the summary results behind every table of the paper.
It does not include any data: the three datasets are public and are downloaded
as described below. Trained models and per-run forecasts (several GB) are not
included; every analysis script can regenerate them by retraining.

## Environment

- Python 3.13, with dependencies pinned in `uv.lock` (PyTorch, NumPy, pandas,
  SciPy, statsforecast, matplotlib, and others).
- Install [uv](https://docs.astral.sh/uv/) and run `uv sync` in this directory.
  Every command below runs as `uv run python ...`.
- Training ran on Apple MPS and NVIDIA CUDA GPUs. Set `M5_DEVICE=cpu|mps|cuda`.
  CPU works but is slow for Mamba. The simple benchmarks and all analysis
  scripts need only a CPU.

## Data

- **M5 (Kaggle, "M5 Forecasting - Accuracy").** Accept the competition rules
  on Kaggle and put an API token in `~/.kaggle/kaggle.json`. Then either run
  `uv run python scripts/run_pipeline.py`, which downloads to `data/raw/` with
  `m5_baselines/data/download.py` and builds `data/processed/` for CA_1, or
  download by hand:

      kaggle competitions download -c m5-forecasting-accuracy -p data/raw
      unzip data/raw/m5-forecasting-accuracy.zip -d data/raw

  The files used are `sales_train_evaluation.csv`, `calendar.csv` and
  `sell_prices.csv`. Build the other nine stores with
  `uv run python scripts/prepare_store.py CA_2 CA_3 CA_4 TX_1 TX_2 TX_3 WI_1 WI_2 WI_3`.
- **NN5** (Zenodo record 4656117) and **electricity** (UCI
  ElectricityLoadDiagrams20112014) are downloaded on first use by
  `m5_baselines/data/nn5.py` and `m5_baselines/data/electricity.py`.

## Run order

1. **Synthetic study** (CPU): `scripts/synthetic_phase_lock.py`.
2. **Training.** Each run uses its own interpreter. The configs are
   `configs/stride_*.yaml`, `configs/nn5_stride_*.yaml` and
   `configs/elec_stride_*.yaml`.
   - M5 CA_1: `scripts/run_stride_study.sh`. Its header documents `MODEL`,
     `CELLS`, `ORIGINS` and `SEEDS`.
   - NN5 and electricity: `DATASET=nn5 scripts/run_stride_study.sh`, or
     `scripts/train_nn5.py` and `scripts/train_electricity.py` for one run.
   - Pre-specified runs (nine other stores, held-out windows, PatchTST, ten
     seeds): `scripts/fleet.py init`, then `scripts/fleet.py work --host <name>`.
     The pre-specification is
     `artifacts/stride_study/PRESPEC_REVIEW_EXPERIMENTS.md`.
   - Series-embedding ablation: `scripts/run_embedding_ablation.sh`.
3. **Simple benchmarks** (CPU, about 25 minutes): `scripts/simple_benchmarks.py`,
   which writes `artifacts/stride_study/simple_benchmarks.{csv,md}`.
4. **Confirmatory tests and tables:**
   - `scripts/confirmatory_check.py --root artifacts/review_runs/runs --root artifacts/stride --root artifacts/stride_cuda`
   - `scripts/aggregate_stride_study.py`
   - `scripts/aggregate_electricity_stride.py [--dataset nn5]`
   - `scripts/dispersion_tests.py`
   - `scripts/covariate_dispersion.py`
   - `scripts/aligned_control.py`
   - `scripts/level_table.py`
   - `scripts/embedding_summary.py`
5. **Theory checks on trained models:**
   - `scripts/identifiability_check.py`
   - `scripts/nullspace_surgery.py --discover --out <csv>`, then
     `scripts/surgery_summary.py`
   - `scripts/analyse_covariate_mechanism.py`
   - Detection: `scripts/phase_test_calibration.py`,
     `scripts/phase_test_apply.py` and `scripts/audit_phase.py`
6. **Figures:** `scripts/make_figures.py`. It checks every plotted value
   against the paper's tables.

The tests are run with `uv run pytest tests/ -q`.

The saved summaries under `artifacts/` are the outputs of steps 3–5 for the
runs reported in the paper.
