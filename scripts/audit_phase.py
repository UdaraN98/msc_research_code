"""
Audit a forecast for seasonal phase rotation (stride aliasing / phase locking).

Sums the forecast and the actuals over the series and dates they share, finds
the circular shift that best aligns the two totals (phase_fingerprint), and,
given the training stride and window geometry, the offset stride aliasing
predicts (m5_baselines/phase_lock.py).  Model-agnostic: it needs only the
forecast file, the actuals, and how the training windows were laid out.

Usage
  # this repo's Mamba (start-anchored windows, context 56); history end is
  # inferred as the number of actual days before the first forecast date
  python scripts/audit_phase.py artifacts/stride/O1/s7_nocov/seed_42/mamba_global_forecasts.csv \
      --actuals data/processed/features.parquet --period 7 --stride 7 --context-len 56

  # a Darts model (windows counted back from the series end), trained on a
  # series of length 1857 with output_chunk_length 28, predicting off its end
  python scripts/audit_phase.py fc.csv --actuals actuals.csv --period 7 --stride 7 \
      --context-len 56 --anchor end --history-end 1857 --output-len 28

Forecast CSV: series_id, date, point_forecast.  Actuals: the features parquet
or a CSV, either with columns id, date, sales.
"""
from __future__ import annotations

import argparse
import sys
from math import gcd
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from m5_baselines.phase_lock import (ANCHORS, aggregate_totals, expected_offset,
                                     phase_fingerprint, shift_matches_offset,
                                     trained_phases)


def load_actuals(path: str | Path, ids=None) -> pd.DataFrame:
    path = Path(path)
    if path.suffix == '.parquet':
        df = pd.read_parquet(path, columns=['id', 'date', 'sales'])
    else:
        df = pd.read_csv(path, usecols=['id', 'date', 'sales'])
    df['date'] = pd.to_datetime(df['date'])
    if ids is not None:
        df = df[df['id'].isin(set(ids))]
    return df


def history_lengths(actuals: pd.DataFrame, first_forecast_date) -> pd.Series:
    """Actual rows per series strictly before the first forecast date."""
    h = actuals[actuals['date'] < pd.Timestamp(first_forecast_date)]
    return h.groupby('id').size()


def audit(forecast: pd.DataFrame, actuals: pd.DataFrame, period: int,
          stride: int | None = None, context_len: int | None = None,
          anchor: str = 'start', history_end: int | None = None,
          series_end: int | None = None, output_len: int = 0, start: int = 0,
          max_shift: int | None = None, min_gain: float = 0.05) -> dict:
    """Fingerprint + (optionally) the stride-aliasing prediction + a verdict."""
    forecast = forecast.copy()
    forecast['date'] = pd.to_datetime(forecast['date'])
    dates, a, f = aggregate_totals(forecast, actuals)
    fp = phase_fingerprint(a, f, period, max_shift=max_shift)
    out = {'n_days': len(dates), 'first_date': dates[0], 'last_date': dates[-1], **fp,
           'expected_offset': None, 'offset_share': None, 'history_end': history_end,
           'history_end_source': 'given' if history_end is not None else None}

    if stride is not None and (context_len is not None or anchor == 'end'):
        L = context_len or 0
        if history_end is not None:
            ends = pd.Series([history_end])
        else:
            ends = history_lengths(actuals, forecast['date'].min())
            out['history_end'] = int(ends.mode().iloc[0]) if len(ends) else None
            out['history_end_source'] = 'inferred per series from actuals'

        def _off(n):
            # end anchor: by default the model predicts straight off the end of
            # the series it was trained on (series_end = the inference end).
            se = series_end if series_end is not None else n
            return expected_offset(stride, period, L, int(n), start, anchor=anchor,
                                   series_end=se, horizon=output_len)

        offs = ends.map(_off).value_counts()
        out['expected_offset'] = int(offs.index[0])
        out['offset_share'] = float(offs.iloc[0] / offs.sum())
        se0 = series_end if series_end is not None else out['history_end']
        out['trained_phases'] = trained_phases(stride, period, L, start, anchor=anchor,
                                               series_end=se0, horizon=output_len)
        out['gcd'] = gcd(stride, period)
    out['verdict'] = verdict(out, period, stride, min_gain)
    return out


def verdict(r: dict, period: int, stride: int | None, min_gain: float) -> str:
    k, gain = r['best_shift'], r['corr_best'] - r['corr_shift0']
    off = r.get('expected_offset')
    rotated = k != 0 and gain >= min_gain
    if not rotated:
        msg = 'ALIGNED: best shift 0' if k == 0 else (
            f'ALIGNED (weak): best shift {k:+d} gains only {gain:.3f} corr '
            f'(< {min_gain}); no clear rotation')
        if off:
            msg += (f'. Stride aliasing predicts offset {off}, so the model is not '
                    'reading phase from window position alone (e.g. it uses calendar input)')
        return msg + '.'
    base = (f'ROTATED: forecast is {abs(k)} day(s) out of phase (best shift {k:+d}, '
            f'corr {r["corr_shift0"]:+.3f} -> {r["corr_best"]:+.3f})')
    if off is None:
        return base + '. Pass --stride/--context-len to test the stride-aliasing explanation.'
    if shift_matches_offset(k, off, period):
        return (base + f'. PHASE-LOCKED: matches the stride-aliasing offset {off} '
                f'(stride {stride} shares factor {r["gcd"]} with period {period}); '
                'use a stride coprime with the period.')
    return (base + f'. NOT explained by stride aliasing (expected offset {off}); '
            'look for another cause (date misalignment, partial phase dependence).')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('forecast', help='CSV with series_id, date, point_forecast')
    ap.add_argument('--actuals', required=True,
                    help='features parquet or CSV with id, date, sales')
    ap.add_argument('--period', type=int, required=True, help='seasonal period, e.g. 7')
    ap.add_argument('--stride', type=int, default=None, help='training window stride')
    ap.add_argument('--context-len', type=int, default=None, help='window context length')
    ap.add_argument('--anchor', choices=ANCHORS, default='start',
                    help="'start': windows at start + k*stride (this repo); "
                         "'end': counted back from the series end (Darts)")
    ap.add_argument('--history-end', type=int, default=None,
                    help='index where the inference context ends (length of the '
                         'history the model saw); default: inferred per series as '
                         'the actual rows before the first forecast date')
    ap.add_argument('--series-end', type=int, default=None,
                    help="anchor=end: length of the TRAINING series (default: history end)")
    ap.add_argument('--output-len', type=int, default=0,
                    help="anchor=end: target length per window (Darts output_chunk_length "
                         "+ output_chunk_shift); 0 if --series-end is the last origin")
    ap.add_argument('--start', type=int, default=0, help='anchor=start: first window start')
    ap.add_argument('--max-shift', type=int, default=None)
    ap.add_argument('--min-gain', type=float, default=0.05,
                    help='corr gain over shift 0 needed to call a rotation')
    ap.add_argument('--strict', action='store_true', help='exit 1 if rotated')
    args = ap.parse_args(argv)

    fc = pd.read_csv(args.forecast, usecols=['series_id', 'date', 'point_forecast'])
    act = load_actuals(args.actuals, ids=fc['series_id'].unique())
    r = audit(fc, act, args.period, stride=args.stride, context_len=args.context_len,
              anchor=args.anchor, history_end=args.history_end,
              series_end=args.series_end, output_len=args.output_len, start=args.start,
              max_shift=args.max_shift, min_gain=args.min_gain)

    print(f'forecast      {args.forecast}')
    print(f'window        {r["first_date"].date()} .. {r["last_date"].date()} '
          f'({r["n_days"]} days), period {args.period}')
    print(f'fingerprint   corr@0 = {r["corr_shift0"]:+.4f}   best shift = '
          f'{r["best_shift"]:+d}   corr@best = {r["corr_best"]:+.4f}')
    if r['expected_offset'] is not None:
        share = '' if r['offset_share'] == 1 else f' ({100*r["offset_share"]:.0f}% of series)'
        print(f'aliasing      stride {args.stride}, gcd {r["gcd"]}, anchor {args.anchor}, '
              f'history end {r["history_end"]} ({r["history_end_source"]}); trained '
              f'phases {r["trained_phases"]}; expected offset {r["expected_offset"]}{share}')
    else:
        print('aliasing      (no --stride/--context-len given: not evaluated)')
    print(f'verdict       {r["verdict"]}')
    return 1 if args.strict and r['verdict'].startswith('ROTATED') else 0


if __name__ == '__main__':
    sys.exit(main())
