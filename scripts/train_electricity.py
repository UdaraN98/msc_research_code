"""
Stride study, second dataset: one Stage-1 run on hourly electricity (P = 24).

The electricity counterpart of scripts/train_stage1.py: same model families,
same SSMGlobalBase training loop, same output files, so
scripts/run_stride_study.sh (DATASET=electricity) drives both.  The run
itself is scripts/issue_study.py's run(), shared with scripts/train_nn5.py;
this file supplies the electricity data, origins and summary fields.

Data: m5_baselines/data/electricity.py (UCI ElectricityLoadDiagrams20112014,
hourly sums, 2012-2014, N clients drawn with a fixed data seed).  Origins
O1/O2 (dev) and O3 (sealed) are the test days Tue 2014-11-18 / 11-25 / 12-02,
H = 24 h.

Issue-hour evaluation
---------------------
The model is trained ONCE per run.  It then issues a 24-hour-ahead forecast
from every hour h = 0..23 of the test day (SSMGlobalBase.predict_at): the
context for h ends at test_start + h and includes the test-day actuals
already observed by then; the target is [test_start + h, test_start + h + 24).
Scoring every issue hour (as Saleem et al. 2026 do) is what shows partial
aliasing: a stride with g = gcd(s, 24) trains 24/g phases, and only issue
hours on untrained phases are rotated (by expected_offset).  Seasonal naive is
scored on the same issue hours and targets (the 24 h before each issue time).

Usage
-----
  .venv/bin/python scripts/train_electricity.py --model lstm_global \
      --config configs/elec_stride_s24_cov.yaml --origin O1 --seed 42 \
      --artifacts-dir /tmp/elec_smoke --n-series 5 --epochs 1

Outputs (in --artifacts-dir):
  <model>_weights.pt, <model>_forecasts.csv (series_id, issue_time, date,
  step, point_forecast; + manifests), issue_hours.csv (the per-issue-hour
  table), and stage1_summary.json, written LAST — its presence marks the run
  complete.

Metrics (m5_baselines/evaluation/flat_metrics.py): mean RMSSE over clients
(scaled by the in-sample one-step naive error on train) and pooled MAE
relative to seasonal naive, both pooled over all 24 issue hours.  Per issue
hour (issue_hours.csv, and `issue_hour_table` in the summary): those two,
expected_offset(stride, 24, 56, issue_end), whether the issue phase is
trained, and the phase fingerprint (best_shift) of the all-client total.
Aggregates: error on trained vs untrained issue phases and the fraction of
issue hours whose best_shift matches the predicted offset.  The top-level
best_shift / corr_* / expected_offset are issue hour 0 (midnight), the single
forecast earlier summaries carried.
"""
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from m5_baselines.data.electricity import (
    CLIENT_SEED, DEFAULT_N_CLIENTS, PERIOD, load_electricity, split_electricity,
)
import issue_study as IS

logging.basicConfig(level=logging.INFO, format='%(asctime)s  %(levelname)s  %(message)s')
log = logging.getLogger(__name__)

_r = IS._r
HOUR = pd.Timedelta(hours=1)


def phase_check(test: pd.DataFrame, preds: pd.DataFrame, period: int = PERIOD) -> dict:
    """phase_fingerprint of the all-client hourly total, forecast vs actual."""
    return IS.phase_check(test, preds, period)


def issue_hour_eval(train_df: pd.DataFrame, actuals: pd.DataFrame, preds: pd.DataFrame,
                    stride: int, test_start_t: int, period: int = PERIOD):
    """Score predict_at output per issue hour and pooled over issue hours.

    issue_study.issue_time_eval with an hourly step: see it for the arguments.
    Returns (table: one row per issue hour, aggregates: dict).
    """
    return IS.issue_time_eval(train_df, actuals, preds, stride, test_start_t, period,
                              HOUR, 'hour')


def _split_fields(sp) -> dict:
    return {'client_seed': CLIENT_SEED,
            'test_day': [str(sp.test_day[0]), str(sp.test_day[1])],
            'test_hours': [str(sp.test[0]), str(sp.test[1])]}


def _describe(sp) -> str:
    return (f'Origin {sp.origin}: train ..{sp.train_end} | val {sp.val[0]}..{sp.val[1]} '
            f'| issue hours {sp.test_day[0]}..{sp.test_day[1]} '
            f'| target actuals {sp.test[0]}..{sp.test[1]}  (client draw seed {CLIENT_SEED})')


DATASET = IS.FlatDataset(
    name='electricity', period=PERIOD, horizon=PERIOD, unit='hour', step=HOUR,
    # A lambda, so the module-level name is looked up at call time (tests
    # monkeypatch train_electricity.load_electricity).
    load=lambda n: load_electricity(n_clients=n),
    split=split_electricity, summary_fields=_split_fields, describe_split=_describe,
    default_n=DEFAULT_N_CLIENTS,
    n_help=f'clients to draw (default {DEFAULT_N_CLIENTS}; 0 = all kept)',
    config_hint='elec_stride_*',
)


def main(argv=None):
    return IS.run(DATASET, argv)


if __name__ == '__main__':
    main()
