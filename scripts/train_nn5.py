"""
Stride study, third dataset: one Stage-1 run on NN5 daily ATM withdrawals (P = 7).

The NN5 counterpart of scripts/train_electricity.py: same model families,
same SSMGlobalBase training loop, same output files, and the same run
(scripts/issue_study.py), so scripts/run_stride_study.sh (DATASET=nn5)
drives it.

Data: m5_baselines/data/nn5.py (Monash / Zenodo 4656117, 111 UK ATMs, daily,
1996-03-18..1998-05-17).  Origins O1/O2 (dev) and O3 (sealed) are the test
weeks starting Mon 1997-11-03 / 1998-01-19 / 1998-02-23, H = 28 days.

Issue-day evaluation
--------------------
The model is trained ONCE per run.  It then issues a 28-day-ahead forecast
from every day d = 0..6 of the test week (SSMGlobalBase.predict_at): the
context for d ends at test_start + d and includes the test-week actuals
already observed by then; the target is [test_start + d, test_start + d + 28).
The seven issue days are the seven weekday phases, so a stride with
g = gcd(s, 7) = 7 (s7, s14) is evaluated on its one trained phase and on six
untrained ones, each rotated by expected_offset; coprime strides (s5, s8)
train all seven.  Seasonal naive (lag 7) is scored on the same issue days and
targets.

Covariates: configs with future_covariates on use the 'daily' builder
(day-of-week one-hot + month sin/cos, from the dates alone).

Usage
-----
  M5_DEVICE=cpu .venv/bin/python scripts/train_nn5.py --model lstm_global \
      --config configs/nn5_stride_s7_cov.yaml --origin O1 --seed 42 \
      --artifacts-dir /tmp/nn5_smoke --epochs 1

Outputs (in --artifacts-dir):
  <model>_weights.pt, <model>_forecasts.csv (series_id, issue_time, date,
  step, point_forecast; + manifests), issue_days.csv (the per-issue-day
  table), and stage1_summary.json, written LAST — its presence marks the run
  complete.

Metrics (m5_baselines/evaluation/flat_metrics.py): mean RMSSE over ATMs
(scaled by the in-sample one-step naive error on train) and pooled MAE
relative to seasonal naive, both pooled over all 7 issue days.  Per issue day
(issue_days.csv, and `issue_day_table` in the summary): those two,
expected_offset(stride, 7, 56, issue_end), whether the issue phase is
trained, and the phase fingerprint (best_shift, period 7) of the all-ATM
total.  Aggregates: error on trained vs untrained issue phases and the
fraction of issue days whose best_shift matches the predicted offset.  The
top-level best_shift / corr_* / expected_offset are issue day 0 (Monday).
"""
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from m5_baselines.data.nn5 import (
    DEFAULT_N_SERIES, HORIZON, PERIOD, SERIES_SEED, ZENODO_RECORD, load_nn5, split_nn5,
)
import issue_study as IS

logging.basicConfig(level=logging.INFO, format='%(asctime)s  %(levelname)s  %(message)s')
log = logging.getLogger(__name__)

DAY = pd.Timedelta(days=1)


def issue_day_eval(train_df: pd.DataFrame, actuals: pd.DataFrame, preds: pd.DataFrame,
                   stride: int, test_start_t: int, period: int = PERIOD):
    """issue_study.issue_time_eval with a daily step (one row per issue day)."""
    return IS.issue_time_eval(train_df, actuals, preds, stride, test_start_t, period,
                              DAY, 'day')


def _split_fields(sp) -> dict:
    return {'series_seed': SERIES_SEED, 'zenodo_record': ZENODO_RECORD,
            'test_week': [str(sp.test_week[0].date()), str(sp.test_week[1].date())],
            'test_days': [str(sp.test[0].date()), str(sp.test[1].date())]}


def _describe(sp) -> str:
    return (f'Origin {sp.origin}: train ..{sp.train_end.date()} | val {sp.val[0].date()}..'
            f'{sp.val[1].date()} | issue days {sp.test_week[0].date()}..'
            f'{sp.test_week[1].date()} | target actuals {sp.test[0].date()}..{sp.test[1].date()}')


DATASET = IS.FlatDataset(
    name='nn5', period=PERIOD, horizon=HORIZON, unit='day', step=DAY,
    # A lambda, so the module-level name is looked up at call time (tests
    # monkeypatch train_nn5.load_nn5).
    load=lambda n: load_nn5(n_series=n),
    split=split_nn5, summary_fields=_split_fields, describe_split=_describe,
    default_n=DEFAULT_N_SERIES,
    n_help='ATMs to draw with a fixed data seed (default 0 = all 111)',
    config_hint='nn5_stride_*',
)


def main(argv=None):
    return IS.run(DATASET, argv)


if __name__ == '__main__':
    main()
