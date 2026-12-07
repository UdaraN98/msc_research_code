"""
Aggregate the electricity stride study (hourly UCI load, P = 24).

Reads per-run outputs (READ-ONLY) of scripts/train_electricity.py from

    <root>/<model>/<origin>/<cell>/seed_<seed>/
        stage1_summary.json      written last: its presence marks a run complete
        issue_hours.csv          one row per issue hour h = 0..23
        <model>_forecasts.csv    series_id, issue_time, date, step, point_forecast

cells s{24,12,8,25,23}_{nocov,cov}, and writes to --out (markdown tracked,
CSVs git-ignored):

  runs.csv            (a) every completed run
  cells.csv           (b) mean +- std over seeds per (model, origin, cell)
  dose_response.csv   (c) error vs g = gcd(stride, 24) per model, with and
                          without covariates, pooled over (origin, seed)
  trained_untrained.csv (d) error on trained vs untrained issue phases per cell
  shift_match.csv     (e) fraction of issue hours whose fingerprint shift is the
                          one the aliasing offset predicts, per cell
  paired_effects.csv  (f) paired contrasts within (model, origin, seed):
                          s24 - s25 and s24 - s23 (phase-locked vs coprime) at
                          each covariate setting, and cov - nocov at each stride
  pooled_effects.csv  (f) each contrast pooled over (origin, seed)
  electricity_stride.md  all of the above

Error metric: mean_rmsse, the headline of train_electricity.py (mean over
clients of RMSSE pooled over all 24 issue hours x 24 steps; scale = in-sample
one-step naive error on train).  MAE relative to seasonal naive is reported
alongside.  Lower is better throughout; delta < 0 means the first-named cell
is better.

Uncertainty for (f): paired CLUSTER bootstrap over clients
------------------------------------------------------------
Because mean_rmsse is a mean over clients of per-client RMSSE, the paired
difference of two runs on the same clients is exactly

    delta = mean_i [ RMSSE_A(i) - RMSSE_B(i) ],

so resampling clients (with replacement, the same draw for both runs) gives a
bootstrap of the reported metric difference itself, and each client keeps all
of its 24 issue hours x 24 steps together.  Issue hours are NOT resampled:
consecutive issue hours forecast 23 of the same 24 target hours, so they are
far from independent and an issue-hour bootstrap would overstate the
information in one test day.  The per-client RMSSEs are recomputed from the
forecast CSVs and the electricity data (same split and scale as the run) and
must reproduce the summary's mean_rmsse to --tol.  Like the M5 aggregator's
day bootstrap, this captures sampling noise for fixed trained models;
training-seed variance enters through the pooled table (paired_delta_summary
over origin x seed).  As a descriptive check that needs no data,
n_hours_first_better counts the issue hours (of 24, from issue_hours.csv)
at which the first-named cell has the lower per-issue-hour mean_rmsse.
Without the data (--no-data, or the data cannot be loaded) the deltas are
still reported, without CIs.

Partial batches are fine: a run counts once its stage1_summary.json exists;
contrasts need both cells in the same (model, origin, seed).

Usage:
  python scripts/aggregate_electricity_stride.py           # main checkout's runs
  python scripts/aggregate_electricity_stride.py --n-boot 500 --no-data
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from m5_baselines.data import electricity as E  # noqa: E402
from m5_baselines.evaluation.metrics import _rmsse_single  # noqa: E402
from m5_baselines.evaluation.significance import paired_delta_summary  # noqa: E402
from m5_baselines.evaluation.study_io import REPO_ROOT, main_checkout_root  # noqa: E402

log = logging.getLogger('aggregate_electricity_stride')

PERIOD = E.PERIOD                  # 24
STRIDES = (24, 12, 8, 25, 23)      # the cell design (configs/elec_stride_*.yaml)
ORIGIN_RE = re.compile(r'^O\d+$')
CELL_RE = re.compile(r'^s(\d+)_(nocov|cov)$')
SEED_RE = re.compile(r'^seed_(-?\d+)$')


def _effects():
    """(name, label, cell_a, cell_b): delta = metric(cell_a) - metric(cell_b)."""
    out = []
    for cov in ('nocov', 'cov'):
        for s in (25, 23):
            out.append((f'locked_vs_s{s}_{cov}',
                        f'phase-locked vs coprime, {cov}: s24_{cov} - s{s}_{cov}',
                        f's24_{cov}', f's{s}_{cov}'))
    for s in STRIDES:
        out.append((f'cov_at_s{s}', f'covariate effect at stride {s}: s{s}_cov - s{s}_nocov',
                    f's{s}_cov', f's{s}_nocov'))
    return out


EFFECTS = _effects()

RUN_COLS = ['model', 'origin', 'cell', 'stride', 'cov', 'g', 'seed', 'mean_rmsse',
            'mae_rel_snaive', 'snaive_mean_rmsse', 'mean_rmsse_trained',
            'mean_rmsse_untrained', 'mae_rel_snaive_trained', 'mae_rel_snaive_untrained',
            'n_trained_issue_hours', 'n_issue_hours', 'shift_match_frac',
            'shift_match_frac_trained', 'shift_match_frac_untrained', 'best_epoch',
            'epochs_run', 'n_series', 'git_sha', 'train_minutes', 'run_dir',
            'forecast_csv', 'issue_hours_csv']


# ── discovery ────────────────────────────────────────────────────────────────

def _parse_run_dir(rel_parts):
    """(model, origin, cell, seed) from a run dir relative to root, or None."""
    parts = list(rel_parts)
    if len(parts) != 4 or any(p.startswith(('_', '.')) for p in parts):
        return None
    model, origin, cell, seed = parts
    ms = SEED_RE.match(seed)
    if not (ORIGIN_RE.match(origin) and CELL_RE.match(cell) and ms):
        return None
    return model, origin, cell, int(ms.group(1))


def _num(v):
    return np.nan if v is None else v


def discover_runs(root: Path) -> pd.DataFrame:
    """One row per completed run (a stage1_summary.json that parses)."""
    rows = []
    root = Path(root)
    for summ in sorted(root.rglob('stage1_summary.json')) if root.is_dir() else []:
        key = _parse_run_dir(summ.parent.relative_to(root).parts)
        if key is None:
            log.warning(f'skipping unrecognised layout: {summ}')
            continue
        model, origin, cell, seed = key
        try:
            s = json.loads(summ.read_text())
        except (json.JSONDecodeError, OSError) as e:
            log.warning(f'skipping unreadable summary {summ}: {e}')
            continue
        mc = CELL_RE.match(cell)
        stride, cov = int(mc.group(1)), mc.group(2) == 'cov'
        # A directory label that disagrees with what the run recorded would put
        # the run in the wrong cell: fail loudly.
        recorded = {'model': s.get('model', model), 'stride': s.get('stride', stride),
                    'future_covariates': s.get('future_covariates', cov),
                    'origin': s.get('origin', origin), 'seed': s.get('seed', seed)}
        expected = {'model': model, 'stride': stride, 'future_covariates': cov,
                    'origin': origin, 'seed': seed}
        if recorded != expected:
            raise ValueError(f'{summ}: path says {expected}, summary says {recorded}')
        if s.get('dataset', 'electricity') != 'electricity':
            raise ValueError(f'{summ}: dataset is {s.get("dataset")!r}, not electricity')
        fc = summ.parent / f'{model}_forecasts.csv'
        ih = summ.parent / 'issue_hours.csv'
        rows.append({
            'model': model, 'origin': origin, 'cell': cell, 'stride': stride, 'cov': cov,
            'g': gcd(stride, PERIOD), 'seed': seed,
            **{k: _num(s.get(k)) for k in (
                'mean_rmsse', 'mae_rel_snaive', 'snaive_mean_rmsse', 'mean_rmsse_trained',
                'mean_rmsse_untrained', 'mae_rel_snaive_trained', 'mae_rel_snaive_untrained',
                'n_trained_issue_hours', 'n_issue_hours', 'shift_match_frac',
                'shift_match_frac_trained', 'shift_match_frac_untrained', 'best_epoch',
                'epochs_run', 'n_series', 'train_minutes')},
            'git_sha': (s.get('git_sha') or '')[:12],
            'run_dir': str(summ.parent),
            'forecast_csv': str(fc) if fc.exists() else None,
            'issue_hours_csv': str(ih) if ih.exists() else None,
            '_clients': tuple(s.get('clients') or ()),
        })
    df = pd.DataFrame(rows, columns=RUN_COLS + ['_clients'])
    return df.sort_values(['model', 'origin', 'cell', 'seed']).reset_index(drop=True)


# ── tables (a)-(e) ───────────────────────────────────────────────────────────

def _sd(x):
    return x.std(ddof=1) if len(x) > 1 else np.nan


def cell_table(runs: pd.DataFrame) -> pd.DataFrame:
    """(b) mean +- std over seeds per (model, origin, cell)."""
    if runs.empty:
        return pd.DataFrame(columns=['model', 'origin', 'cell'])
    g = runs.groupby(['model', 'origin', 'cell'], sort=True)
    out = g.agg(stride=('stride', 'first'), cov=('cov', 'first'), g=('g', 'first'),
                n_seeds=('seed', 'nunique'),
                seeds=('seed', lambda s: ','.join(map(str, sorted(s)))),
                mean_rmsse_mean=('mean_rmsse', 'mean'), mean_rmsse_std=('mean_rmsse', _sd),
                mae_rel_snaive_mean=('mae_rel_snaive', 'mean'),
                mae_rel_snaive_std=('mae_rel_snaive', _sd))
    return out.reset_index()


def dose_response(runs: pd.DataFrame) -> pd.DataFrame:
    """(c) error vs g = gcd(stride, 24) per (model, cov), over (origin, seed).

    phase_coverage = 1/g of the 24 hour-of-day phases end a training context.
    rel_to_coprime = mean_rmsse / the mean over this (model, cov)'s g = 1 runs.
    """
    if runs.empty:
        return pd.DataFrame(columns=['model', 'cov', 'g', 'stride'])
    out = (runs.groupby(['model', 'cov', 'g', 'stride'], sort=True)
           .agg(n_runs=('seed', 'size'),
                mean_rmsse=('mean_rmsse', 'mean'), mean_rmsse_std=('mean_rmsse', _sd),
                mae_rel_snaive=('mae_rel_snaive', 'mean'),
                mae_rel_snaive_std=('mae_rel_snaive', _sd))
           .reset_index())
    out.insert(4, 'phase_coverage', 1.0 / out['g'])
    co = (runs[runs['g'] == 1].groupby(['model', 'cov'])['mean_rmsse'].mean()
          .rename('_co'))
    out = out.merge(co, on=['model', 'cov'], how='left')
    out['rel_to_coprime'] = out['mean_rmsse'] / out['_co']
    out = out.drop(columns='_co')
    return (out.sort_values(['model', 'cov', 'g', 'stride'], ascending=[True, True, False, True])
            .reset_index(drop=True))


def trained_untrained(runs: pd.DataFrame) -> pd.DataFrame:
    """(d) error on trained vs untrained issue phases per (model, cell).

    Means over (origin, seed); a cell whose stride trains every phase (g = 1)
    has no untrained issue hours (nan).  gap = untrained - trained.
    """
    if runs.empty:
        return pd.DataFrame(columns=['model', 'cell'])
    out = (runs.groupby(['model', 'cell'], sort=True)
           .agg(stride=('stride', 'first'), cov=('cov', 'first'), g=('g', 'first'),
                n_runs=('seed', 'size'),
                n_trained_issue_hours=('n_trained_issue_hours', 'mean'),
                rmsse_trained=('mean_rmsse_trained', 'mean'),
                rmsse_untrained=('mean_rmsse_untrained', 'mean'),
                mae_rel_trained=('mae_rel_snaive_trained', 'mean'),
                mae_rel_untrained=('mae_rel_snaive_untrained', 'mean'))
           .reset_index())
    out['rmsse_gap'] = out['rmsse_untrained'] - out['rmsse_trained']
    out['mae_rel_gap'] = out['mae_rel_untrained'] - out['mae_rel_trained']
    return out


def shift_match(runs: pd.DataFrame) -> pd.DataFrame:
    """(e) fraction of issue hours whose best_shift matches the predicted offset."""
    if runs.empty:
        return pd.DataFrame(columns=['model', 'cell'])
    return (runs.groupby(['model', 'cell'], sort=True)
            .agg(stride=('stride', 'first'), cov=('cov', 'first'), g=('g', 'first'),
                 n_runs=('seed', 'size'),
                 match_all=('shift_match_frac', 'mean'),
                 match_trained=('shift_match_frac_trained', 'mean'),
                 match_untrained=('shift_match_frac_untrained', 'mean'),
                 min_run=('shift_match_frac', 'min'), max_run=('shift_match_frac', 'max'))
            .reset_index())


# ── per-client errors and the paired bootstrap ──────────────────────────────

class DataCache:
    """Per origin: client -> train history (RMSSE scale) and the test actuals."""

    def __init__(self, raw_dir, processed_dir, n_clients: int):
        self.raw_dir, self.processed_dir, self.n_clients = raw_dir, processed_dir, n_clients
        self._long = None
        self._c: dict[str, dict] = {}

    def get(self, origin: str) -> dict:
        if origin not in self._c:
            if self._long is None:
                self._long = E.load_electricity(n_clients=self.n_clients,
                                                raw_dir=self.raw_dir,
                                                processed_dir=self.processed_dir)
            tr, _, te, _ = E.split_electricity(self._long, origin, E.HORIZON)
            train = {k: g.sort_values('date')['sales'].to_numpy(float)
                     for k, g in tr.groupby('id')}
            self._c[origin] = {'train': train,
                               'test': te[['id', 'date', 'sales']].assign(
                                   date=lambda d: pd.to_datetime(d['date']))}
        return self._c[origin]


def per_client_rmsse(forecast_csv: str, data: dict) -> pd.Series:
    """RMSSE per client pooled over all its (issue time, step) rows.

    Same quantity train_electricity.py averages into mean_rmsse
    (flat_metrics.scores_from_rows): per-client RMSE over every forecast row,
    scaled by the in-sample one-step naive error on train.
    """
    p = pd.read_csv(forecast_csv, usecols=['series_id', 'date', 'point_forecast'],
                    parse_dates=['date']).rename(columns={'series_id': 'id'})
    m = p.merge(data['test'], on=['id', 'date'], how='left')
    if m['sales'].isna().any():
        raise ValueError(f'{forecast_csv}: {int(m["sales"].isna().sum())} forecast targets '
                         'have no actual')
    out = {uid: _rmsse_single(data['train'][uid], g['sales'].to_numpy(float),
                              g['point_forecast'].to_numpy(float))
           for uid, g in m.groupby('id')}
    return pd.Series(out, dtype=float).sort_index()


def score_runs(runs: pd.DataFrame, cache: DataCache | None, tol: float = 1e-6):
    """Per-client RMSSE per run, checked against the summary's mean_rmsse.

    Returns (runs + mean_rmsse_recomputed / abs_diff, {run index: Series}).
    """
    runs = runs.copy()
    runs['mean_rmsse_recomputed'] = np.nan
    runs['abs_diff'] = np.nan
    per_client = {}
    if cache is None:
        return runs, per_client
    for i, r in runs.iterrows():
        if not r['forecast_csv']:
            log.warning(f'no forecast CSV in {r["run_dir"]}: no bootstrap for this run')
            continue
        pc = per_client_rmsse(r['forecast_csv'], cache.get(r['origin']))
        if r['_clients'] and tuple(sorted(r['_clients'])) != tuple(pc.index):
            raise ValueError(f'{r["run_dir"]}: forecast clients differ from the summary')
        m = float(pc.mean())
        runs.at[i, 'mean_rmsse_recomputed'] = m
        if not pd.isna(r['mean_rmsse']):
            d = abs(m - float(r['mean_rmsse']))
            runs.at[i, 'abs_diff'] = d
            if d > tol:
                raise AssertionError(f'{r["run_dir"]}: recomputed mean_rmsse {m:.8f} != '
                                     f'summary {r["mean_rmsse"]} (|diff| {d:.2e} > {tol})')
        per_client[i] = pc
    return runs, per_client


def paired_bootstrap(a: pd.Series, b: pd.Series, n_boot: int = 2000, seed: int = 0,
                     alpha: float = 0.05) -> dict:
    """Paired cluster bootstrap over clients of mean_i(a_i - b_i).

    a, b: per-client errors of two runs (same clients).  Same p-value
    convention as significance.wrmsse_delta_test.
    """
    if not a.index.equals(b.index):
        raise ValueError('paired runs must cover the same clients')
    d = (a - b).to_numpy(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    p = 2 * min((boots <= 0).sum() + 1, (boots >= 0).sum() + 1) / (n_boot + 1)
    return {'delta': float(d.mean()), 'ci_low': float(lo), 'ci_high': float(hi),
            'p_value': float(min(p, 1.0)), 'n_clients': len(d)}


def _hours_first_better(ih_a, ih_b):
    """Issue hours (of those both tables have) where run A's mean_rmsse < run B's."""
    if not (ih_a and ih_b):
        return np.nan, np.nan
    a = pd.read_csv(ih_a, usecols=['issue_hour', 'mean_rmsse']).set_index('issue_hour')
    b = pd.read_csv(ih_b, usecols=['issue_hour', 'mean_rmsse']).set_index('issue_hour')
    j = a.join(b, lsuffix='_a', rsuffix='_b', how='inner')
    return int((j['mean_rmsse_a'] < j['mean_rmsse_b']).sum()), len(j)


def paired_effects(runs: pd.DataFrame, per_client: dict, n_boot: int = 2000,
                   boot_seed: int = 0) -> pd.DataFrame:
    """(f) every EFFECTS contrast available within each (model, origin, seed)."""
    rows = []
    for (model, origin, seed), grp in runs.groupby(['model', 'origin', 'seed'], sort=True):
        by_cell = {r['cell']: i for i, r in grp.iterrows()}
        for name, label, ca, cb in EFFECTS:
            if ca not in by_cell or cb not in by_cell:
                continue
            ia, ib = by_cell[ca], by_cell[cb]
            ra, rb = runs.loc[ia], runs.loc[ib]
            nb, nh = _hours_first_better(ra['issue_hours_csv'], rb['issue_hours_csv'])
            row = {'model': model, 'origin': origin, 'seed': seed, 'effect': name,
                   'contrast': label,
                   'delta_summary': float(ra['mean_rmsse'] - rb['mean_rmsse']),
                   'delta_mae_rel': float(ra['mae_rel_snaive'] - rb['mae_rel_snaive']),
                   'n_hours_first_better': nb, 'n_hours': nh}
            if ia in per_client and ib in per_client and \
                    per_client[ia].index.equals(per_client[ib].index):
                t = paired_bootstrap(per_client[ia], per_client[ib], n_boot, boot_seed)
                row.update(delta=t['delta'], ci_low=t['ci_low'], ci_high=t['ci_high'],
                           p_value=t['p_value'], n_clients=t['n_clients'])
            else:
                row.update(delta=row['delta_summary'], ci_low=np.nan, ci_high=np.nan,
                           p_value=np.nan, n_clients=np.nan)
            rows.append(row)
    cols = ['model', 'origin', 'seed', 'effect', 'contrast', 'delta', 'ci_low', 'ci_high',
            'p_value', 'n_clients', 'delta_summary', 'delta_mae_rel',
            'n_hours_first_better', 'n_hours']
    return pd.DataFrame(rows, columns=cols)


def pooled_effects(eff: pd.DataFrame) -> pd.DataFrame:
    rows = []
    order = {e[0]: k for k, e in enumerate(EFFECTS)}
    for (model, effect), g in eff.groupby(['model', 'effect']):
        s = paired_delta_summary(g['delta'].tolist())
        sig = g['p_value'] < 0.05
        rows.append({'model': model, 'effect': effect, 'contrast': g['contrast'].iloc[0],
                     'n_pairs': s['n'],
                     'pairs': ' '.join(f'{o}/{sd}' for o, sd in zip(g['origin'], g['seed'])),
                     'mean_delta': s['mean_delta'],
                     'min_delta': float(g['delta'].min()), 'max_delta': float(g['delta'].max()),
                     'n_negative': s['n_model1_better'],
                     'n_sig_pos': int((sig & (g['delta'] > 0)).sum()),
                     'n_sig_neg': int((sig & (g['delta'] < 0)).sum()),
                     'sign_p': s['sign_p'], 'wilcoxon_p': s['wilcoxon_p'],
                     '_o': order[effect]})
    if not rows:
        return pd.DataFrame(columns=['model', 'effect', 'contrast', 'n_pairs'])
    return (pd.DataFrame(rows).sort_values(['model', '_o']).drop(columns='_o')
            .reset_index(drop=True))


# ── markdown ─────────────────────────────────────────────────────────────────

def _md(df: pd.DataFrame, floatfmt='.4f') -> str:
    if df is None or df.empty:
        return '_(none yet)_\n'
    return df.to_markdown(index=False, floatfmt=floatfmt) + '\n'


def write_markdown(path: Path, runs, cells, dose, tu, sm, eff, pooled, meta: dict):
    shas = sorted(set(runs['git_sha'])) if not runs.empty else []
    boot = meta['bootstrap']
    L = ['# Electricity stride study: aggregated results', '',
         f'Source: `{meta["root"]}` ({len(runs)} completed runs; code SHA(s) '
         f'{", ".join(f"`{s}`" for s in shas) or "n/a"}).',
         f'Regenerate: `python scripts/aggregate_electricity_stride.py --n-boot '
         f'{meta["n_boot"]}`.', '',
         'Hourly UCI electricity, P = 24, 24-hour-ahead forecasts issued from every '
         'hour of the test day (scripts/train_electricity.py). mean_rmsse = mean over '
         'clients of RMSSE pooled over all 24 issue hours; mae_rel_snaive = pooled MAE '
         '/ seasonal-naive MAE (< 1 beats seasonal naive). Lower is better.', '']
    if boot:
        L += [f'Per-client RMSSEs were recomputed from every forecast CSV and match the '
              f'run summaries to max |diff| = {meta["max_abs_diff"]:.1e} (tolerance '
              f'{meta["tol"]:.0e}).', '']
    else:
        L += [f'**No bootstrap**: {meta.get("no_boot_reason", "data not loaded")}. '
              'Deltas below are from the run summaries, without CIs.', '']
    L += ['## (a) Runs', '',
          _md(runs[['model', 'origin', 'cell', 'g', 'seed', 'mean_rmsse', 'mae_rel_snaive',
                    'mean_rmsse_trained', 'mean_rmsse_untrained', 'n_trained_issue_hours',
                    'shift_match_frac', 'best_epoch', 'epochs_run', 'git_sha']]),
          '## (b) Mean ± std over seeds', '',
          'Per (model, origin, cell); std is the sample std (ddof 1), nan with one seed.', '',
          _md(cells),
          '## (c) Dose-response: error vs g = gcd(stride, 24)', '',
          'Pooled over (origin, seed) per model and covariate setting. A stride with '
          'g = gcd(s, 24) ends training contexts on 24/g of the 24 hour-of-day phases '
          '(phase_coverage = 1/g): s24 (g 24) trains one phase, s12 two, s8 three, the '
          'coprime s25 / s23 (g 1) all 24. rel_to_coprime = mean_rmsse / the g = 1 '
          'mean for the same model and covariate setting.', '',
          _md(dose),
          '## (d) Trained vs untrained issue phases', '',
          'Per (model, cell), means over (origin, seed). An issue hour is trained when '
          'its context ends on a phase some training context ended on; rmsse_gap = '
          'untrained - trained. g = 1 cells train every phase (no untrained hours).', '',
          _md(tu),
          '## (e) Fingerprint shift matches the predicted offset', '',
          'Fraction of the 24 issue hours whose all-client phase fingerprint '
          '(best_shift) equals -expected_offset (mod 24), the rotation a purely '
          'positional model would show; means over (origin, seed). On trained hours the '
          'prediction is shift 0.', '',
          _md(sm),
          '## (f) Paired effects', '',
          'Within each (model, origin, seed). delta = mean_rmsse(first) - '
          'mean_rmsse(second); < 0: the first-named cell is better. '
          + ('CI and p: paired cluster bootstrap over clients '
             f'({meta["n_boot"]} resamples; each client keeps all 24 issue hours; issue '
             'hours are not resampled because consecutive ones share 23 of 24 target '
             'hours). It captures client sampling noise for fixed trained models; seed '
             'variance enters through the pooled table. '
             if boot else 'No CIs (no data). ')
          + 'n_hours_first_better: issue hours (of n_hours) where the first cell has the '
          'lower per-issue-hour mean_rmsse (descriptive). delta_mae_rel: the same '
          'contrast on mae_rel_snaive.', '',
          _md(eff[['model', 'origin', 'seed', 'effect', 'delta', 'ci_low', 'ci_high',
                   'p_value', 'delta_mae_rel', 'n_hours_first_better', 'n_hours']]),
          '### Pooled across (origin, seed)', '',
          'paired_delta_summary: n_negative = pairs with delta < 0; exact two-sided '
          'sign test; Wilcoxon only for n >= 6. n_sig_pos / n_sig_neg = pairs whose '
          'bootstrap p < 0.05 in each direction.', '',
          _md(pooled.drop(columns=[c for c in ('contrast',) if c in pooled.columns])),
          'Contrasts: ' + '; '.join(f'`{n}` = {lab}' for n, lab, _, _ in EFFECTS) + '.', '']
    path.write_text('\n'.join(L))


# ── main ─────────────────────────────────────────────────────────────────────

def _default_raw_dir() -> Path:
    local = REPO_ROOT / E.RAW_DIR
    return local if local.exists() else main_checkout_root() / E.RAW_DIR


def _rel_label(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(main_checkout_root()))
    except ValueError:
        return str(path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--root',
                    default=str(main_checkout_root() / 'artifacts' / 'stride' / 'electricity'))
    ap.add_argument('--out', default=str(REPO_ROOT / 'artifacts' / 'stride_study' / 'electricity'))
    ap.add_argument('--n-boot', type=int, default=2000)
    ap.add_argument('--boot-seed', type=int, default=0)
    ap.add_argument('--raw-dir', default=None,
                    help='UCI download (default: this tree\'s data/raw/electricity, else '
                         'the main checkout\'s)')
    ap.add_argument('--processed-dir', default=str(REPO_ROOT / E.PROCESSED_DIR),
                    help='where the hourly parquet cache lives / is built')
    ap.add_argument('--no-data', action='store_true',
                    help='skip the per-client recomputation and bootstrap CIs')
    ap.add_argument('--tol', type=float, default=1e-6)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s  %(levelname)s  %(message)s')

    root, out = Path(args.root), Path(args.out)
    runs = discover_runs(root)
    log.info(f'{len(runs)} completed runs under {root}')
    if runs.empty:
        log.warning('nothing to aggregate')
        return 1

    cache, reason = None, None
    if args.no_data:
        reason = '--no-data'
    else:
        n = int(np.nanmax(runs['n_series'])) if runs['n_series'].notna().any() else 0
        cache = DataCache(args.raw_dir or _default_raw_dir(), args.processed_dir, n)
        try:
            cache.get(runs['origin'].iloc[0])
        except (FileNotFoundError, ValueError) as e:
            log.warning(f'electricity data unavailable ({e}); no bootstrap CIs')
            cache, reason = None, f'electricity data unavailable ({type(e).__name__})'
    runs, per_client = score_runs(runs, cache, tol=args.tol)
    max_diff = float(runs['abs_diff'].max()) if runs['abs_diff'].notna().any() else float('nan')

    cells = cell_table(runs)
    dose = dose_response(runs)
    tu = trained_untrained(runs)
    sm = shift_match(runs)
    eff = paired_effects(runs, per_client, n_boot=args.n_boot, boot_seed=args.boot_seed)
    pooled = pooled_effects(eff)

    out.mkdir(parents=True, exist_ok=True)
    runs.drop(columns=['run_dir', 'forecast_csv', 'issue_hours_csv', '_clients']).to_csv(
        out / 'runs.csv', index=False)
    for name, df in (('cells', cells), ('dose_response', dose), ('trained_untrained', tu),
                     ('shift_match', sm), ('paired_effects', eff),
                     ('pooled_effects', pooled)):
        df.to_csv(out / f'{name}.csv', index=False)
    write_markdown(out / 'electricity_stride.md', runs, cells, dose, tu, sm, eff, pooled,
                   {'root': _rel_label(root), 'n_boot': args.n_boot,
                    'bootstrap': cache is not None, 'no_boot_reason': reason,
                    'max_abs_diff': max_diff, 'tol': args.tol})
    log.info(f'wrote {out}/electricity_stride.md (+ CSVs)')
    with pd.option_context('display.width', 200, 'display.max_columns', 20):
        print(dose.to_string(index=False))
        if not pooled.empty:
            print(pooled.drop(columns=['contrast', 'pairs']).to_string(index=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
