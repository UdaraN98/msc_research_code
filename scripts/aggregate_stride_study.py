"""
Aggregate the stride study (paper batch A): stride {7, 5} x future covariates
{off, on}, over rolling origins x seeds.

Reads per-run outputs (READ-ONLY) from

    <root>/<origin>/<cell>/seed_<seed>/stage1_summary.json          (Mamba)
    <root>/<model>/<origin>/<cell>/seed_<seed>/stage1_summary.json  (other models)
    <baselines-root>/<model>/<origin>/seed_<seed>/summary.json      (batch C
        baselines: lightgbm, clustered_lstm, ets_mint, nbeats; cell "baseline")

and writes, to --out:
  runs.csv / (a)     every completed run
  cells.csv / (b)    mean +- std over seeds per (model, origin, cell)
  paired_effects.csv (c) 2x2 contrasts within each (model, origin, seed), each
                     with an exact-metric WRMSSE block-bootstrap CI and p
  pooled_effects.csv (c) each contrast pooled over (origin, seed)
  phase.csv / (d)    fingerprint shift per run vs the stride-aliasing prediction
  vs_baselines.csv / (e)  Mamba (--mamba-cell, default s5_cov) minus each
                     baseline, paired per (origin, seed), exact-metric
                     bootstrap CI and p (wrmsse_delta_test)
  vs_baselines_pooled.csv (e) each comparison pooled over (origin, seed)
                     (paired_delta_summary)
  stride_study.md    all of the above as markdown

Baselines with one deterministic run per origin (ETS+MinT, summary
"deterministic": true) pair with EVERY Mamba seed at that origin; seeded
baselines pair seed by seed.

All WRMSSE numbers are recomputed from the forecast CSVs on the full 3,049-series
bottom level (S matrix columns), with the same train/test split the run was
scored with (scripts/train_stage1.py), and checked against each summary.

Partial batches are fine: a run counts once its stage1_summary.json exists
(train_stage1.py writes it last), and contrasts are computed for whichever
cells are complete.

Usage:
  python scripts/aggregate_stride_study.py                 # main checkout's artifacts/stride
  python scripts/aggregate_stride_study.py --n-boot 500 --include-archive
  python scripts/aggregate_stride_study.py --baselines-root ''   # no baselines
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from m5_baselines.evaluation.metrics import (scaled_sq_errors, wrmsse_from_parts,
                                             wrmsse_parts)
from m5_baselines.evaluation.significance import (paired_delta_summary,
                                                  wrmsse_contrast_test,
                                                  wrmsse_delta_test)
from m5_baselines.evaluation.study_io import (REPO_ROOT, load_features, load_hierarchy,
                                              main_checkout_root, origin_frames,
                                              resolve_features)
from m5_baselines.phase_lock import (aggregate_totals, expected_offset,
                                     phase_fingerprint, shift_matches_offset)

log = logging.getLogger('aggregate_stride_study')

DEFAULT_MODEL = 'mamba_global'
PERIOD = 7
CONTEXT_LEN = 56          # ssm_base.SEQ_LEN (not imported: that pulls in torch)
ORIGIN_RE = re.compile(r'^O\d+$')
CELL_RE = re.compile(r'^s(\d+)_(nocov|cov)$')
SEED_RE = re.compile(r'^seed_(-?\d+)$')

# 2x2 contrasts. Negative = the first-named cell has the LOWER (better) WRMSSE.
EFFECTS = [
    ('stride_nocov', 'stride effect, no cov: s7_nocov - s5_nocov',
     {'s7_nocov': 1, 's5_nocov': -1}),
    ('stride_cov', 'stride effect, with cov: s7_cov - s5_cov',
     {'s7_cov': 1, 's5_cov': -1}),
    ('cov_at_s7', 'covariate effect at stride 7: s7_cov - s7_nocov',
     {'s7_cov': 1, 's7_nocov': -1}),
    ('cov_at_s5', 'covariate effect at stride 5: s5_cov - s5_nocov',
     {'s5_cov': 1, 's5_nocov': -1}),
    ('interaction', 'interaction: (s7_cov - s5_cov) - (s7_nocov - s5_nocov)',
     {'s7_cov': 1, 's5_cov': -1, 's7_nocov': -1, 's5_nocov': 1}),
]
DEFAULT_GRID = {'origins': ['O1', 'O2'], 'seeds': [42, 1, 7],
                'cells': ['s7_nocov', 's7_cov', 's5_nocov', 's5_cov']}
BASELINE_CELL = 'baseline'      # the `cell` of a batch-C baseline run
DEFAULT_MAMBA_CELL = 's5_cov'   # the corrected Mamba the baselines are compared with


# ── discovery ────────────────────────────────────────────────────────────────

def _parse_run_dir(rel_parts):
    """(batch, model, origin, cell, seed) from a run dir relative to root, or None."""
    parts = list(rel_parts)
    batch = 'current'
    if parts and parts[0].startswith('_archive'):
        batch, parts = parts[0], parts[1:]
    if any(p.startswith('_') or p.startswith('.') for p in parts):
        return None
    if len(parts) == 3:
        model, (origin, cell, seed) = DEFAULT_MODEL, parts
    elif len(parts) == 4:
        model, origin, cell, seed = parts
    else:
        return None
    mc, ms = CELL_RE.match(cell), SEED_RE.match(seed)
    if not (ORIGIN_RE.match(origin) and mc and ms):
        return None
    return batch, model, origin, cell, int(ms.group(1))


def _forecast_path(run_dir: Path, model: str) -> Path | None:
    p = run_dir / f'{model}_forecasts.csv'
    if p.exists():
        return p
    cands = sorted(run_dir.glob('*_forecasts.csv'))
    return cands[0] if len(cands) == 1 else None


def discover_runs(root: Path, include_archive: bool = False) -> pd.DataFrame:
    """One row per completed run (a stage1_summary.json that parses)."""
    rows = []
    for summ in sorted(Path(root).rglob('stage1_summary.json')):
        rel = summ.parent.relative_to(root).parts
        if rel and rel[0].startswith('_archive') and not include_archive:
            continue
        key = _parse_run_dir(rel)
        if key is None:
            log.warning(f'skipping unrecognised layout: {summ}')
            continue
        batch, model, origin, cell, seed = key
        try:
            s = json.loads(summ.read_text())
        except (json.JSONDecodeError, OSError) as e:
            log.warning(f'skipping unreadable summary {summ}: {e}')
            continue
        stride, cov = int(CELL_RE.match(cell).group(1)), CELL_RE.match(cell).group(2) == 'cov'
        # A directory label that disagrees with what the run recorded would put
        # the run in the wrong cell of the 2x2: fail loudly.
        recorded = {'stride': s.get('stride', stride), 'future_covariates':
                    s.get('future_covariates', cov), 'origin': s.get('origin', origin),
                    'seed': s.get('seed', seed)}
        expected = {'stride': stride, 'future_covariates': cov, 'origin': origin,
                    'seed': seed}
        if recorded != expected:
            raise ValueError(f'{summ}: path says {expected}, summary says {recorded}')
        pl = s.get('per_level', {})
        fc = _forecast_path(summ.parent, model)
        rows.append({
            'batch': batch, 'model': model, 'origin': origin, 'cell': cell,
            'stride': stride, 'cov': cov, 'seed': seed,
            'wrmsse': s.get('wrmsse'), 'L1': pl.get('Level_1'), 'L10': pl.get('Level_10'),
            'best_epoch': s.get('best_epoch'), 'best_shift': s.get('best_shift'),
            'corr_shift0': s.get('corr_shift0'),
            'n_epochs': s.get('epochs_run') or len(s.get('val_curve') or []) or s.get('epochs'),
            'git_sha': (s.get('git_sha') or '')[:12],
            'train_minutes': s.get('train_minutes'),
            'run_dir': str(summ.parent), 'forecast_csv': str(fc) if fc else None,
        })
    cols = ['batch', 'model', 'origin', 'cell', 'stride', 'cov', 'seed', 'wrmsse', 'L1',
            'L10', 'best_epoch', 'best_shift', 'corr_shift0', 'n_epochs', 'git_sha',
            'train_minutes', 'run_dir', 'forecast_csv']
    df = pd.DataFrame(rows, columns=cols)
    return df.sort_values(['batch', 'model', 'origin', 'cell', 'seed']).reset_index(drop=True)


def discover_baselines(root: Path | None) -> pd.DataFrame:
    """One row per completed batch-C baseline run (a summary.json that parses).

    Layout <root>/<model>/<origin>/seed_<s>/summary.json
    (scripts/run_baselines_batch.sh).  Rows have the discover_runs columns,
    with cell = BASELINE_CELL and the stride / cov / phase columns empty, plus
    `deterministic`.  A missing root gives an empty frame.
    """
    cols = ['batch', 'model', 'origin', 'cell', 'stride', 'cov', 'seed', 'wrmsse', 'L1',
            'L10', 'best_epoch', 'best_shift', 'corr_shift0', 'n_epochs', 'git_sha',
            'train_minutes', 'run_dir', 'forecast_csv', 'deterministic']
    rows = []
    if root is not None and Path(root).is_dir():
        for summ in sorted(Path(root).glob('*/*/seed_*/summary.json')):
            model, origin, seed_dir = summ.parent.relative_to(root).parts
            ms = SEED_RE.match(seed_dir)
            if model.startswith(('_', '.')) or not (ORIGIN_RE.match(origin) and ms):
                log.warning(f'skipping unrecognised baseline layout: {summ}')
                continue
            seed = int(ms.group(1))
            try:
                s = json.loads(summ.read_text())
            except (json.JSONDecodeError, OSError) as e:
                log.warning(f'skipping unreadable summary {summ}: {e}')
                continue
            recorded = {'model': s.get('model', model), 'origin': s.get('origin', origin),
                        'seed': s.get('seed', seed)}
            expected = {'model': model, 'origin': origin, 'seed': seed}
            if recorded != expected:
                raise ValueError(f'{summ}: path says {expected}, summary says {recorded}')
            pl = s.get('per_level', {})
            fc = _forecast_path(summ.parent, model)
            rt = s.get('runtime_s')
            rows.append({
                'batch': 'current', 'model': model, 'origin': origin,
                'cell': BASELINE_CELL, 'stride': None, 'cov': None, 'seed': seed,
                'wrmsse': s.get('wrmsse'), 'L1': pl.get('Level_1'), 'L10': pl.get('Level_10'),
                'best_epoch': None, 'best_shift': None, 'corr_shift0': None,
                'n_epochs': None, 'git_sha': (s.get('git_sha') or '')[:12],
                'train_minutes': round(rt / 60, 2) if rt is not None else None,
                'run_dir': str(summ.parent), 'forecast_csv': str(fc) if fc else None,
                'deterministic': bool(s.get('deterministic', False)),
            })
    df = pd.DataFrame(rows, columns=cols)
    return df.sort_values(['model', 'origin', 'seed']).reset_index(drop=True)


# ── scoring ──────────────────────────────────────────────────────────────────

class OriginCache:
    """wrmsse_parts + actuals + history lengths, built once per origin."""

    def __init__(self, features: pd.DataFrame, S, order, levels, horizon: int):
        self.features, self.S, self.order, self.levels = features, S, order, levels
        self.horizon = horizon
        self._c: dict[str, dict] = {}

    def get(self, origin: str) -> dict:
        if origin not in self._c:
            fr = origin_frames(self.features, self.horizon, origin)
            log.info(f'{origin}: building wrmsse_parts (test d_{fr["days"].test_days[0]}'
                     f'-{fr["days"].test_days[-1]})')
            fr['parts'] = wrmsse_parts(fr['train_bottom'], fr['test_bottom'],
                                       self.S, self.order, self.levels)
            self._c[origin] = fr
        return self._c[origin]


def score_runs(runs: pd.DataFrame, cache: OriginCache, tol: float = 1e-6):
    """Recompute WRMSSE + phase fingerprint from each run's forecast CSV.

    Returns (runs with recomputed columns, {run index: Q matrix}).  Raises if a
    recomputed WRMSSE differs from the run's summary by more than `tol`.
    """
    runs = runs.copy()
    Qs = {}
    for col in ('wrmsse_recomputed', 'abs_diff', 'fp_best_shift', 'fp_corr_shift0',
                'fp_corr_best'):
        runs[col] = np.nan
    for i, r in runs.iterrows():
        if not r['forecast_csv']:
            log.warning(f'no forecast CSV in {r["run_dir"]}: summary-only row')
            continue
        oc = cache.get(r['origin'])
        parts = oc['parts']
        pred = pd.read_csv(r['forecast_csv'], usecols=['series_id', 'date', 'point_forecast'],
                           parse_dates=['date'])
        got = set(pred['date'].unique())
        want = set(pd.to_datetime(parts['test_dates']))
        if got != want:
            raise ValueError(f'{r["forecast_csv"]}: forecast dates do not match '
                             f'{r["origin"]} test window ({len(got)} vs {len(want)} days)')
        Q = scaled_sq_errors(parts, pred)
        w = wrmsse_from_parts(parts, Q)
        runs.at[i, 'wrmsse_recomputed'] = w
        if r['wrmsse'] is not None and not pd.isna(r['wrmsse']):
            d = abs(w - float(r['wrmsse']))
            runs.at[i, 'abs_diff'] = d
            if d > tol:
                raise AssertionError(f'{r["run_dir"]}: recomputed WRMSSE {w:.8f} != '
                                     f'summary {r["wrmsse"]} (|diff| {d:.2e} > {tol})')
        _, a, f = aggregate_totals(pred, oc['test_bottom'])
        fp = phase_fingerprint(a, f, PERIOD)
        runs.at[i, 'fp_best_shift'] = fp['best_shift']
        runs.at[i, 'fp_corr_shift0'] = fp['corr_shift0']
        runs.at[i, 'fp_corr_best'] = fp['corr_best']
        Qs[i] = Q
    return runs, Qs


# ── tables ───────────────────────────────────────────────────────────────────

def cell_table(runs: pd.DataFrame) -> pd.DataFrame:
    g = runs.groupby(['batch', 'model', 'origin', 'cell'], sort=True)
    out = g.agg(stride=('stride', 'first'), cov=('cov', 'first'),
                n_seeds=('seed', 'nunique'), seeds=('seed', lambda s: ','.join(map(str, sorted(s)))),
                wrmsse_mean=('wrmsse', 'mean'), wrmsse_std=('wrmsse', 'std'),
                L1_mean=('L1', 'mean'), L10_mean=('L10', 'mean'),
                best_shifts=('best_shift', lambda s: ','.join(map(str, s))))
    return out.reset_index()


def paired_effects(runs: pd.DataFrame, Qs: dict, cache: OriginCache,
                   n_boot: int = 2000, boot_seed: int = 0) -> pd.DataFrame:
    rows = []
    for (batch, model, origin, seed), grp in runs.groupby(
            ['batch', 'model', 'origin', 'seed'], sort=True):
        by_cell = {r['cell']: i for i, r in grp.iterrows()}
        for name, label, coefs in EFFECTS:
            if not all(c in by_cell for c in coefs):
                continue
            idx = [by_cell[c] for c in coefs]
            row = {'batch': batch, 'model': model, 'origin': origin, 'seed': seed,
                   'effect': name, 'contrast': label,
                   'delta_summary': float(sum(k * runs.at[i, 'wrmsse']
                                              for k, i in zip(coefs.values(), idx)))}
            if all(i in Qs for i in idx):
                t = wrmsse_contrast_test(cache.get(origin)['parts'], [Qs[i] for i in idx],
                                         list(coefs.values()), n_boot=n_boot, seed=boot_seed)
                row.update(delta=t['delta'], ci_low=t['ci_low'], ci_high=t['ci_high'],
                           p_value=t['p_value'])
            else:
                row.update(delta=row['delta_summary'], ci_low=np.nan, ci_high=np.nan,
                           p_value=np.nan)
            rows.append(row)
    cols = ['batch', 'model', 'origin', 'seed', 'effect', 'contrast', 'delta',
            'ci_low', 'ci_high', 'p_value', 'delta_summary']
    return pd.DataFrame(rows, columns=cols)


def pooled_effects(eff: pd.DataFrame) -> pd.DataFrame:
    rows = []
    order = {e[0]: k for k, e in enumerate(EFFECTS)}
    for (batch, model, effect), g in eff.groupby(['batch', 'model', 'effect']):
        s = paired_delta_summary(g['delta'].tolist())
        sig = g['p_value'] < 0.05
        rows.append({'batch': batch, 'model': model, 'effect': effect,
                     'contrast': g['contrast'].iloc[0], 'n_pairs': s['n'],
                     'pairs': ' '.join(f'{o}/{sd}' for o, sd in zip(g['origin'], g['seed'])),
                     'mean_delta': s['mean_delta'],
                     'min_delta': float(g['delta'].min()), 'max_delta': float(g['delta'].max()),
                     'n_negative': s['n_model1_better'],
                     'n_sig_pos': int((sig & (g['delta'] > 0)).sum()),
                     'n_sig_neg': int((sig & (g['delta'] < 0)).sum()),
                     'sign_p': s['sign_p'], 'wilcoxon_p': s['wilcoxon_p'],
                     '_o': order[effect]})
    if not rows:
        return pd.DataFrame(columns=['batch', 'model', 'effect', 'contrast', 'n_pairs'])
    return (pd.DataFrame(rows).sort_values(['batch', 'model', '_o'])
            .drop(columns='_o').reset_index(drop=True))


def vs_baselines(runs: pd.DataFrame, Qs: dict, cache: OriginCache,
                 mamba_cell: str = DEFAULT_MAMBA_CELL, n_boot: int = 2000,
                 boot_seed: int = 0) -> pd.DataFrame:
    """Mamba (`mamba_cell`) minus each baseline, paired per (origin, Mamba seed).

    delta = WRMSSE(Mamba) - WRMSSE(baseline): negative = Mamba better.  CI and
    p from wrmsse_delta_test (exact-metric circular block bootstrap over test
    days) when both forecast CSVs were scored, else the summary delta only.  A
    seeded baseline pairs with the Mamba run of the same seed; a deterministic
    one (one run per origin) pairs with every Mamba seed at its origin.
    """
    cur = runs[runs['batch'] == 'current']
    mamba = cur[(cur['model'] == DEFAULT_MODEL) & (cur['cell'] == mamba_cell)]
    base = cur[cur['cell'] == BASELINE_CELL]
    rows = []
    for bi, b in base.iterrows():
        d = b.get('deterministic')
        det = False if d is None or pd.isna(d) else bool(d)
        m = mamba[mamba['origin'] == b['origin']]
        if not det:
            m = m[m['seed'] == b['seed']]
        for mi, r in m.iterrows():
            row = {'origin': b['origin'], 'seed': int(r['seed']), 'baseline': b['model'],
                   'baseline_seed': int(b['seed']), 'deterministic': det,
                   'mamba_cell': mamba_cell, 'mamba_wrmsse': float(r['wrmsse']),
                   'baseline_wrmsse': float(b['wrmsse']),
                   'delta_summary': float(r['wrmsse']) - float(b['wrmsse'])}
            if mi in Qs and bi in Qs:
                t = wrmsse_delta_test(cache.get(b['origin'])['parts'], Qs[mi], Qs[bi],
                                      n_boot=n_boot, seed=boot_seed)
                row.update(delta=t['delta'], ci_low=t['ci_low'], ci_high=t['ci_high'],
                           p_value=t['p_value'])
            else:
                row.update(delta=row['delta_summary'], ci_low=np.nan, ci_high=np.nan,
                           p_value=np.nan)
            rows.append(row)
    cols = ['origin', 'seed', 'baseline', 'baseline_seed', 'deterministic', 'mamba_cell',
            'mamba_wrmsse', 'baseline_wrmsse', 'delta', 'ci_low', 'ci_high', 'p_value',
            'delta_summary']
    out = pd.DataFrame(rows, columns=cols)
    return out.sort_values(['baseline', 'origin', 'seed']).reset_index(drop=True)


def vs_baselines_pooled(vs: pd.DataFrame) -> pd.DataFrame:
    """Each Mamba-vs-baseline comparison pooled over its (origin, seed) pairs."""
    rows = []
    for bl, g in vs.groupby('baseline', sort=True):
        s = paired_delta_summary(g['delta'].tolist())
        sig = g['p_value'] < 0.05
        rows.append({'baseline': bl, 'mamba_cell': g['mamba_cell'].iloc[0],
                     'n_pairs': s['n'],
                     'pairs': ' '.join(f'{o}/{sd}' for o, sd in zip(g['origin'], g['seed'])),
                     'mean_mamba': float(g['mamba_wrmsse'].mean()),
                     'mean_baseline': float(g['baseline_wrmsse'].mean()),
                     'mean_delta': s['mean_delta'],
                     'min_delta': float(g['delta'].min()), 'max_delta': float(g['delta'].max()),
                     'n_mamba_better': s['n_model1_better'],
                     'n_sig_mamba_better': int((sig & (g['delta'] < 0)).sum()),
                     'n_sig_baseline_better': int((sig & (g['delta'] > 0)).sum()),
                     'sign_p': s['sign_p'], 'wilcoxon_p': s['wilcoxon_p']})
    cols = ['baseline', 'mamba_cell', 'n_pairs', 'pairs', 'mean_mamba', 'mean_baseline',
            'mean_delta', 'min_delta', 'max_delta', 'n_mamba_better', 'n_sig_mamba_better',
            'n_sig_baseline_better', 'sign_p', 'wilcoxon_p']
    return pd.DataFrame(rows, columns=cols)


def phase_table(runs: pd.DataFrame, cache: OriginCache) -> pd.DataFrame:
    """Observed best shift vs the start-anchored stride-aliasing prediction.

    inference_end = train+val rows per series (where predict()'s context ends);
    windows are start-anchored at each series' first row (ssm_base).  Series
    start on different days, so the offset is computed per series and the
    modal value is reported with the share of series that have it.
    """
    rows = []
    for _, r in runs.iterrows():
        if r['cell'] == BASELINE_CELL:     # no stride: no aliasing prediction
            continue
        hl = cache.get(r['origin'])['history_len']
        offs = hl.map(lambda n: expected_offset(int(r['stride']), PERIOD, CONTEXT_LEN, int(n)))
        counts = offs.value_counts()
        mode = int(counts.index[0])
        # the fingerprint scans shifts in [-P//2, P//2]; express -offset there
        exp_shift = ((-mode + PERIOD // 2) % PERIOD) - PERIOD // 2
        bs = r['best_shift']
        rows.append({
            'batch': r['batch'], 'model': r['model'], 'origin': r['origin'],
            'cell': r['cell'], 'seed': r['seed'], 'stride': r['stride'],
            'inference_end': int(hl.max()), 'expected_offset': mode,
            'offset_share': float(counts.iloc[0] / counts.sum()),
            'expected_shift': exp_shift, 'best_shift': bs,
            'matches_expected': (None if bs is None or pd.isna(bs)
                                 else bool(shift_matches_offset(int(bs), mode, PERIOD))),
            'fp_best_shift': r.get('fp_best_shift'),
            'corr_shift0': r['corr_shift0'], 'fp_corr_best': r.get('fp_corr_best'),
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df['fp_best_shift'] = pd.to_numeric(df['fp_best_shift']).round().astype('Int64')
    return df


# ── markdown ─────────────────────────────────────────────────────────────────

def _md(df: pd.DataFrame, floatfmt='.4f') -> str:
    if df.empty:
        return '_(none yet)_\n'
    return df.to_markdown(index=False, floatfmt=floatfmt) + '\n'


def write_markdown(path: Path, runs, cells, eff, pooled, phase, meta: dict,
                   vs=None, vs_pooled=None):
    missing = meta.get('missing', [])
    shas = sorted(set(runs['git_sha'])) if not runs.empty else []
    L = ['# Stride study: aggregated results', '',
         f'Source: `{meta["root"]}` ({len(runs)} completed runs; code SHA(s) '
         f'{", ".join(f"`{s}`" for s in shas) or "n/a"}).',
         f'Regenerate: `python scripts/aggregate_stride_study.py --n-boot {meta["n_boot"]}`.', '']
    if missing:
        L += [f'**Partial batch**: {len(missing)} of {meta["n_grid"]} default-grid '
              f'Mamba runs not complete yet: ' + ', '.join(missing) + '.', '']
    L += ['All WRMSSE values are recomputed from each run\'s forecast CSV on the full '
          '3,049-series bottom level (12 levels, 9,180 series) with the train/test '
          'split of its origin, and match the run summaries to '
          f'max |diff| = {meta["max_abs_diff"]:.1e} (tolerance 1e-6).', '',
          '## (a) Runs', '',
          _md(runs[['batch', 'model', 'origin', 'cell', 'stride', 'cov', 'seed', 'wrmsse',
                    'L1', 'L10', 'best_epoch', 'best_shift', 'corr_shift0', 'n_epochs',
                    'git_sha']]),
          '## (b) Mean ± std over seeds', '',
          'std is the sample std (ddof 1); nan with one seed.', '',
          _md(cells),
          '## (c) Paired 2x2 effects', '',
          'Within each (model, origin, seed). delta < 0: the first-named cell has the '
          'lower (better) WRMSSE. CI and p: circular 7-day block bootstrap of the exact '
          f'WRMSSE contrast over test days ({meta["n_boot"]} resamples; all terms '
          'resampled on the same days). This captures test-day sampling noise for a '
          'fixed trained model; training-seed variance enters only through the pooled '
          'table below.', '',
          _md(eff[['batch', 'model', 'origin', 'seed', 'effect', 'delta', 'ci_low',
                   'ci_high', 'p_value']]),
          '### Pooled across (origin, seed)', '',
          'paired_delta_summary: n_negative = pairs with delta < 0; exact two-sided '
          'sign test; Wilcoxon only for n >= 6. n_sig_pos / n_sig_neg = pairs whose '
          'bootstrap p < 0.05 in each direction. With n pairs the smallest attainable '
          'sign-test p is 2^(1-n).', '',
          _md(pooled[[c for c in pooled.columns if c not in ('contrast',)]]),
          'Contrasts: ' + '; '.join(f'`{n}` = {lab}' for n, lab, _ in EFFECTS) + '.', '',
          '## (d) Phase shift vs stride-aliasing prediction', '',
          'expected_offset = (inference_end - 56) mod gcd(stride, 7) with start-anchored '
          'windows (m5_baselines/phase_lock.py); inference_end = train+val rows per '
          'series (shown for the longest series; offset_share = fraction of series '
          'with the modal offset). A positional model is predicted to show '
          'best_shift ≡ -offset (mod 7). best_shift is from the run summary '
          '(train_stage1.py scans -6..6); fp_best_shift is recomputed from the forecast '
          'CSV with phase_fingerprint (scans -3..3).', '',
          _md(phase)]
    if vs is not None:
        mc = meta.get('mamba_cell', DEFAULT_MAMBA_CELL)
        L += ['## (e) Mamba (' + mc + ') vs each baseline', '',
              f'Baselines: batch C (`{meta.get("baselines_root", "n/a")}`, '
              'scripts/run_baselines_batch.sh), cell `baseline` in (a)/(b). '
              f'delta = WRMSSE(Mamba {mc}) - WRMSSE(baseline), paired within (origin, '
              'seed): negative = Mamba better. CI and p: wrmsse_delta_test, the same '
              f'circular 7-day block bootstrap over test days ({meta["n_boot"]} '
              'resamples). ETS+MinT is deterministic (one run per origin), so it pairs '
              'with every Mamba seed at its origin; seeded baselines pair seed by seed.',
              '',
              _md(vs[['origin', 'seed', 'baseline', 'baseline_seed', 'mamba_wrmsse',
                      'baseline_wrmsse', 'delta', 'ci_low', 'ci_high', 'p_value']]),
              '### Pooled across (origin, seed)', '',
              'paired_delta_summary over the pairs above (n_mamba_better = pairs with '
              'delta < 0). For a deterministic baseline the pairs share one baseline '
              'run, so their spread is Mamba seed variance only.', '',
              _md(vs_pooled)]
    path.write_text('\n'.join(L))


def missing_from_grid(runs: pd.DataFrame) -> tuple[list[str], int]:
    cur = runs[(runs['batch'] == 'current') & (runs['model'] == DEFAULT_MODEL)]
    have = set(zip(cur['origin'], cur['cell'], cur['seed']))
    grid = [(o, c, s) for s in DEFAULT_GRID['seeds'] for o in DEFAULT_GRID['origins']
            for c in DEFAULT_GRID['cells']]
    return [f'{o}/{c}/seed_{s}' for o, c, s in grid if (o, c, s) not in have], len(grid)


def _rel_label(path: Path) -> str:
    try:
        return str(Path(path).relative_to(main_checkout_root()))
    except ValueError:
        return str(path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--root', default=str(main_checkout_root() / 'artifacts' / 'stride'))
    ap.add_argument('--out', default=str(REPO_ROOT / 'artifacts' / 'stride_study'))
    ap.add_argument('--n-boot', type=int, default=2000)
    ap.add_argument('--boot-seed', type=int, default=0)
    ap.add_argument('--include-archive', action='store_true')
    ap.add_argument('--baselines-root',
                    default=str(main_checkout_root() / 'artifacts' / 'baselines'),
                    help="batch-C baseline runs (scripts/run_baselines_batch.sh); "
                         "'' = none")
    ap.add_argument('--mamba-cell', default=DEFAULT_MAMBA_CELL,
                    help='the Mamba cell compared with each baseline in (e)')
    ap.add_argument('--features', default=None,
                    help='features.parquet (default: this tree, else the main checkout)')
    ap.add_argument('--proc-dir', default=str(REPO_ROOT / 'data' / 'processed'),
                    help='S_matrix.npz / series_ordering.json / hierarchy_levels.json')
    ap.add_argument('--horizon', type=int, default=28)
    ap.add_argument('--tol', type=float, default=1e-6)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s  %(levelname)s  %(message)s')

    root, out = Path(args.root), Path(args.out)
    runs = discover_runs(root, include_archive=args.include_archive)
    log.info(f'{len(runs)} completed runs under {root}')
    broot = Path(args.baselines_root) if args.baselines_root else None
    base = discover_baselines(broot)
    if broot is not None:
        log.info(f'{len(base)} completed baseline runs under {broot}')
    if not base.empty:
        runs = pd.concat([runs.assign(deterministic=False), base], ignore_index=True)
        runs['stride'] = runs['stride'].astype('Int64')
    if runs.empty:
        log.warning('nothing to aggregate')
        return 1

    S, order, levels = load_hierarchy(args.proc_dir)
    feats = load_features(resolve_features(args.features))
    cache = OriginCache(feats, S, order, levels, args.horizon)
    runs, Qs = score_runs(runs, cache, tol=args.tol)
    max_diff = float(runs['abs_diff'].max()) if runs['abs_diff'].notna().any() else float('nan')
    log.info(f'recomputed WRMSSE: {runs["abs_diff"].notna().sum()} runs checked, '
             f'max |diff| = {max_diff:.2e}')

    cells = cell_table(runs)
    eff = paired_effects(runs, Qs, cache, n_boot=args.n_boot, boot_seed=args.boot_seed)
    pooled = pooled_effects(eff)
    phase = phase_table(runs, cache)
    missing, n_grid = missing_from_grid(runs)
    vs = vs_pooled = None
    if not base.empty:
        vs = vs_baselines(runs, Qs, cache, mamba_cell=args.mamba_cell,
                          n_boot=args.n_boot, boot_seed=args.boot_seed)
        vs_pooled = vs_baselines_pooled(vs)

    out.mkdir(parents=True, exist_ok=True)
    runs.drop(columns=['run_dir', 'forecast_csv']).to_csv(out / 'runs.csv', index=False)
    cells.to_csv(out / 'cells.csv', index=False)
    eff.to_csv(out / 'paired_effects.csv', index=False)
    pooled.to_csv(out / 'pooled_effects.csv', index=False)
    phase.to_csv(out / 'phase.csv', index=False)
    if vs is not None:
        vs.to_csv(out / 'vs_baselines.csv', index=False)
        vs_pooled.to_csv(out / 'vs_baselines_pooled.csv', index=False)
    root_label = _rel_label(root)
    write_markdown(out / 'stride_study.md', runs, cells, eff, pooled, phase,
                   {'root': root_label, 'n_boot': args.n_boot, 'missing': missing,
                    'n_grid': n_grid, 'max_abs_diff': max_diff,
                    'mamba_cell': args.mamba_cell,
                    'baselines_root': _rel_label(broot) if broot else 'n/a'},
                   vs=vs, vs_pooled=vs_pooled)
    log.info(f'wrote {out}/stride_study.md (+ CSVs)')
    with pd.option_context('display.width', 200, 'display.max_columns', 20):
        print(eff[['origin', 'seed', 'effect', 'delta', 'ci_low', 'ci_high', 'p_value']]
              .to_string(index=False))
        print(phase[['origin', 'cell', 'seed', 'expected_offset', 'best_shift',
                     'matches_expected']].to_string(index=False))
        if vs_pooled is not None:
            print(vs_pooled.drop(columns=['pairs']).to_string(index=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
