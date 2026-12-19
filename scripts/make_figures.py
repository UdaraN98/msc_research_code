"""
Figures for the paper and the thesis, drawn from the recorded run outputs.

Writes vector PDFs to paper/figures/ and thesis/figures/ (and PNG previews with
--preview DIR).  Nothing is retyped from the tables: every figure reads
artifacts/ directly, and the plotted means are checked against the values the
documents report (REPORTED below), so a figure cannot drift from its table.

  .venv/bin/python scripts/make_figures.py
  .venv/bin/python scripts/make_figures.py --preview /tmp/figs --only electricity

Run outputs live in three trees: artifacts/stride (Mac), artifacts/stride_cuda
(A40) and artifacts/review_runs/runs (the reviewer-requested runs, Mac and GPU).
A seed run in more than one tree is counted once, from the first tree.  Figures
use evaluation windows O1 and O2 only, as the tables do; the other M5 stores
live under review_runs/runs/stores and are read by stores_table().

Colour means the same thing everywhere: orange = forecasting from an untrained
phase, aqua = an aliased model on a trained phase, blue = phase-diverse
training.  Marker shapes repeat the distinction for greyscale printing.
"""
import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / 'artifacts'
ROOTS = [ART / 'stride', ART / 'stride_cuda', ART / 'review_runs/runs']   # first match wins
WINDOWS = ('O1', 'O2')                                # the windows the tables report

OFF, ON, COP = '#f47230', '#00b894', '#257de0'
INK, MUTED, GRID = '#191919', '#666666', '#dddddd'
WIDTH = 6.3                                           # text width, inches (16 cm)

FAMILIES = [('mamba_global', 'Mamba'), ('mlp_global', 'MLP'),
            ('lstm_global', 'LSTM'), ('s4_global', 'S4D'), ('patchtst_global', 'PatchTST')]

plt.rcParams.update({
    'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'font.size': 9,
    'axes.titlesize': 9, 'axes.labelsize': 9, 'xtick.labelsize': 8,
    'ytick.labelsize': 8, 'legend.fontsize': 8, 'legend.frameon': False,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.edgecolor': '#999999', 'axes.linewidth': 0.6,
    'axes.labelcolor': INK, 'text.color': INK,
    'xtick.color': MUTED, 'ytick.color': MUTED,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'axes.grid': True, 'axes.axisbelow': True, 'grid.color': GRID,
    'grid.linewidth': 0.5, 'lines.linewidth': 1.5, 'pdf.fonttype': 42,
})


# ── Run outputs ──────────────────────────────────────────────────────────────
def run_dirs():
    """One (dataset, model, origin, cell, seed) -> run directory, Mac first."""
    out = {}
    for root in ROOTS:
        for p in sorted(root.rglob('stage1_summary.json')):
            rel = p.relative_to(root).parts[:-1]
            if rel[0].startswith('_') or rel[0] == 'stores':
                continue
            if rel[0] in ('nn5', 'electricity'):
                key = rel[:4]
            elif re.fullmatch(r'O\d', rel[0]):
                key = ('m5', 'mamba_global', *rel[:2])
            else:
                key = ('m5', *rel[:3])
            if key[2] in WINDOWS:
                out.setdefault((*key, int(rel[-1].removeprefix('seed_'))), p.parent)
    return out


def stores_table(runs):
    """WRMSSE of the ten-store cells: CA_1 from runs(), the other nine stores
    from review_runs/runs/stores/<store>/<model>/<origin>/<cell>/seed_<n>."""
    rows = [('CA_1', m, o, c, s, json.loads((d / 'stage1_summary.json').read_text())['wrmsse'])
            for (ds, m, o, c, s), d in runs.items() if ds == 'm5' and s in (42, 1, 7)]
    for p in sorted((ART / 'review_runs/runs/stores').rglob('stage1_summary.json')):
        st, m, o, c, sd = p.relative_to(ART / 'review_runs/runs/stores').parts[:-1]
        if o in WINDOWS:
            rows.append((st, m, o, c, int(sd.removeprefix('seed_')),
                         json.loads(p.read_text())['wrmsse']))
    return pd.DataFrame(rows, columns=['store', 'model', 'origin', 'cell', 'seed', 'value'])


def m5_table(runs):
    rows = [(m, o, c, s, json.loads((d / 'stage1_summary.json').read_text())['wrmsse'])
            for (ds, m, o, c, s), d in runs.items() if ds == 'm5']
    return pd.DataFrame(rows, columns=['model', 'origin', 'cell', 'seed', 'value'])


def issue_table(runs, dataset, fname):
    frames = []
    for (ds, m, o, c, s), d in runs.items():
        if ds == dataset:
            frames.append(pd.read_csv(d / fname).assign(model=m, origin=o, cell=c, seed=s))
    return pd.concat(frames, ignore_index=True)


def check(name, got, reported, tol=6e-4):
    """Plotted mean must equal the value printed in the documents."""
    if abs(got - reported) > tol:
        raise SystemExit(f'{name}: plotted {got:.4f}, documents report {reported}')


def handle(color, marker=None, ls='-', label='', **kw):
    return Line2D([], [], color=color, marker=marker, ls=ls, label=label,
                  markersize=kw.pop('ms', 5), **kw)


# ── Figures ──────────────────────────────────────────────────────────────────
def fig_sampling(_):
    """Schematic: which weekdays end a training window (weekdays as on M5, O1)."""
    days = 35
    issue = days + 1                                   # two days after the last grid day
    rows = [('Stride 7', [list(range(0, days, 7))], OFF, 'o'),
            ('Stride 5', [list(range(0, days, 5))], COP, 's'),
            ('Stride 7, random\noffset per series',
             [list(range(k, days, 7)) for k in (3, 0, 5)], COP, 's')]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.35))
    y, ticks = 0.0, []
    for label, series, color, marker in rows:
        ys = [y - 0.55 * i for i in range(len(series))]
        for yy, ends in zip(ys, series):
            ax.plot([-0.5, days - 0.5], [yy, yy], color=GRID, lw=0.8, zorder=1)
            ax.plot(ends, [yy] * len(ends), ls='', marker=marker, ms=5.5, color=color, zorder=3)
        covered = len({e % 7 for s in series for e in s})
        if len(series) == 1:
            ax.text(days + 2.6, ys[0], f'{covered} of 7 weekdays', va='center', fontsize=8.5)
        else:                                          # label every series row
            names = ['Fri', 'Sat', 'Sun', 'Mon', 'Tue', 'Wed', 'Thu']
            for i, (yy, ends) in enumerate(zip(ys, series)):
                ax.text(days + 2.6, yy, f'series {i + 1}: {names[ends[0] % 7]}',
                        va='center', fontsize=8)
        ticks.append((np.mean(ys), label))
        y = ys[-1] - 1.15
    ax.axvline(issue, color=INK, lw=1.2, ls=(0, (4, 2.5)), zorder=2)
    ax.text(issue, 0.62, 'forecast issued,\ncontext ends Sunday', ha='center', va='bottom', fontsize=8)
    ax.set_yticks([t for t, _ in ticks], [l for _, l in ticks], color=INK, fontsize=8.5)
    ax.set_xticks(range(0, days, 7), ['Fri'] * 5)
    ax.set_xlabel('Last day of each training window', loc='left')
    ax.set_xlim(-1, days + 12.5)
    ax.set_ylim(y + 0.6, 0.55)
    ax.grid(axis='y', visible=False)
    ax.tick_params(axis='y', length=0)
    ax.spines['left'].set_visible(False)
    return fig


def fig_identifiability(_):
    """Schematic: slot-by-phase graph at strides 7 and 5 (weekdays as on M5, O1)."""
    days = ['Sat', 'Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri']   # slot 0 is a Saturday in training
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.75))
    for ax, stride, color, title in [
            (axes[0], 7, ON, '(a) Stride 7: seven separate components'),
            (axes[1], 5, COP, '(b) Stride 5: one connected component')]:
        origins = {k * stride % 7 for k in range(7)}
        for h in range(7):
            for q in origins:
                ax.plot([0, 1], [h, (h + q) % 7], color=color, zorder=1,
                        lw=2.4 if stride == 7 else 0.8, alpha=1 if stride == 7 else 0.55)
            ax.plot([0, 1], [h, (h + 2) % 7], color=OFF if stride == 7 else INK, lw=1.2,
                    ls=(0, (4, 2)), zorder=2)
            ax.text(-0.06, h, f'slot {h}', ha='right', va='center', fontsize=8)
            ax.text(1.06, h, days[h], ha='left', va='center', fontsize=8)
        for x in (0, 1):
            ax.plot([x] * 7, range(7), ls='', marker='o', ms=6, color=INK, zorder=3)
        ax.set_title(title, loc='center')
        ax.set_xlim(-0.32, 1.28)
        ax.set_ylim(6.5, -0.5)
        ax.axis('off')
    axes[0].legend(handles=[handle(ON, lw=2.4, label='Seen in training'),
                            handle(OFF, ls=(0, (4, 2)), lw=1.2, label='Needed by the forecast')],
                   loc='upper center', bbox_to_anchor=(0.5, 0.0), ncols=2, columnspacing=1.2)
    axes[1].legend(handles=[handle(COP, lw=0.8, label='Seen in training'),
                            handle(INK, ls=(0, (4, 2)), lw=1.2, label='Needed by the forecast')],
                   loc='upper center', bbox_to_anchor=(0.5, 0.0), ncols=2, columnspacing=1.2)
    fig.tight_layout(w_pad=1.5)
    return fig


def fig_rotation(runs):
    """Store total: stride 7 off-phase against the same stride on-phase."""
    sales = pd.read_csv(ROOT / 'data/raw/sales_train_evaluation.csv')
    sales = sales[sales.store_id == 'CA_1']
    actual = sales[[f'd_{d}' for d in range(1858, 1886)]].sum().to_numpy()
    dates = pd.date_range('2016-02-29', periods=28)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.35), sharey=True)
    for ax, cell, color, marker, title in [
            (axes[0], 's7_nocov', OFF, 'o', '(a) Forecast issued from an untrained weekday'),
            (axes[1], 's7a_nocov', ON, 's', '(b) Forecast issued from the trained weekday')]:
        d = runs['m5', 'mamba_global', 'O1', cell, 42]
        f = pd.read_csv(d / 'mamba_global_forecasts.csv', parse_dates=['date'])
        f = f.groupby('date').point_forecast.sum().reindex(dates).to_numpy()
        rec = json.loads((d / 'stage1_summary.json').read_text())
        check(f'{cell} correlation', np.corrcoef(actual, f)[0, 1], rec['corr_shift0'], 2e-3)
        ax.plot(dates, actual, color=INK, lw=1.3, ls=(0, (4, 1.6)), label='Actual')
        ax.plot(dates, f, color=color, marker=marker, ms=3.2, label='Forecast')
        ax.set_title(title, loc='left')
        ax.set_xticks(dates[5::7], [f'Sat\n{x.day} {x:%b}' for x in dates[5::7]])
        ax.text(0.99, 0.03, f'WRMSSE {rec["wrmsse"]:.3f}', transform=ax.transAxes,
                ha='right', va='bottom', fontsize=8.5)
        ax.legend(loc='upper center', ncols=2, bbox_to_anchor=(0.5, 1.0),
                  borderaxespad=0.1, handlelength=2.2, columnspacing=1.2)
    lo, hi = axes[0].get_ylim()
    axes[0].set_ylim(lo - 0.10 * (hi - lo), hi + 0.16 * (hi - lo))
    axes[0].yaxis.set_major_formatter(lambda v, _: f'{v:,.0f}')
    axes[0].set_ylabel('Store total (units per day)')
    fig.tight_layout(w_pad=1.2)
    return fig


def fig_synthetic(_):
    d = pd.read_csv(ART / 'synthetic/phase_lock_results.csv')
    d = d[d.period == 24]
    gs = sorted(d.g.unique())
    x = np.arange(len(gs))
    means = d.groupby(['cov', 'g']).rel_rmse_vs_mean.mean()
    for g, v in zip(gs, (0.076, 0.093, 0.116, 0.137, 0.171, 0.210, 0.262, 0.357)):
        check(f'synthetic g={g}', means[False, g], v)
    check('synthetic cov g=24', means[True, 24], 0.390)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.4), sharey=True)
    split = d.groupby(['cov', 'in_trained', 'g']).rel_rmse_vs_mean.mean()
    for ax, cov, title in [(axes[0], False, '(a) Without calendar covariates'),
                           (axes[1], True, '(b) With calendar covariates')]:
        ax.plot(x[1:], [split[cov, False, g] for g in gs[1:]], color=OFF, marker='o', ms=4.5)
        ax.plot(x, [means[cov, g] for g in gs], color=INK, ls=(0, (4, 1.6)), lw=1.2)
        ax.plot(x, [split[cov, True, g] for g in gs], color=ON, marker='s', ms=4.2)
        ax.set_xticks(x, gs)
        ax.set_title(title, loc='left')
        ax.set_xlabel('Aliasing factor $g = \\gcd(s, 24)$')
    axes[0].set_ylim(0, 0.45)
    axes[0].set_ylabel('Relative RMSE')
    fig.legend(handles=[handle(OFF, 'o', label='Untrained phases'),
                        handle(INK, ls=(0, (4, 1.6)), lw=1.2, label='All phases'),
                        handle(ON, 's', label='Trained phases')],
               loc='upper center', ncols=3, bbox_to_anchor=(0.53, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.95), w_pad=1.2)
    return fig


SCHEMES = [('s7', 'Stride 7', OFF, 'o'), ('s7a', 'Stride 7, issued\non-phase', ON, 's'),
           ('s7r', 'Stride 7, random\noffset per series', COP, 'D'),
           ('s7u', 'Uniformly random\nwindows', COP, 'D'), ('s5', 'Stride 5', COP, 'D'),
           ('s8', 'Stride 8', COP, 'D'), ('s1', 'Stride 1', COP, 'D')]
REPORTED = {                                           # tab:m5-families, none / cov
    ('mamba_global', 's7'): (1.367, 1.519), ('mlp_global', 's7'): (1.225, 1.401),
    ('lstm_global', 's7'): (1.379, 1.554), ('s4_global', 's7'): (1.440, 1.461),
    ('mamba_global', 's7a'): (0.593, 0.568), ('mlp_global', 's7a'): (0.581, 0.566),
    ('lstm_global', 's7a'): (0.592, 0.573), ('s4_global', 's7a'): (0.591, 0.572),
    ('mamba_global', 's5'): (0.839, 0.569), ('mlp_global', 's5'): (0.762, 0.574),
    ('lstm_global', 's5'): (0.744, 0.570), ('s4_global', 's5'): (0.990, 0.598),
    ('mlp_global', 's8'): (0.779, 0.590), ('lstm_global', 's8'): (0.764, 0.587),
    ('s4_global', 's8'): (1.026, 0.615), ('mlp_global', 's1'): (0.734, 0.568),
    ('lstm_global', 's1'): (0.707, 0.550), ('s4_global', 's1'): (0.816, 0.578),
    ('mlp_global', 's7r'): (0.767, 0.575), ('lstm_global', 's7r'): (0.753, 0.569),
    ('s4_global', 's7r'): (1.008, 0.595), ('mlp_global', 's7u'): (0.770, 0.580),
    ('lstm_global', 's7u'): (0.757, 0.584), ('s4_global', 's7u'): (1.011, 0.616),
    ('patchtst_global', 's7'): (1.202, 1.133), ('patchtst_global', 's7a'): (0.581, 0.559),
    ('patchtst_global', 's5'): (0.740, 0.566),
}


def fig_families(runs):
    t = m5_table(runs).groupby(['model', 'cell']).value.mean()
    fig, axes = plt.subplots(1, 5, figsize=(WIDTH, 2.75), sharex=True, sharey=True)
    for ax, (model, name) in zip(axes, FAMILIES):
        for i, (cell, _, color, marker) in enumerate(SCHEMES):
            if (model, f'{cell}_cov') not in t:
                ax.text(1.06, i, 'not run', ha='center', va='center', fontsize=7, color=MUTED)
                continue
            none, cov = t[model, f'{cell}_nocov'], t[model, f'{cell}_cov']
            for v, r in zip((none, cov), REPORTED[model, cell]):
                check(f'{model} {cell}', v, r)
            ax.plot([none, cov], [i, i], color=color, lw=1.2, alpha=0.5, zorder=2)
            ax.plot(none, i, marker=marker, ms=5.2, mfc='white', mec=color, mew=1.3, zorder=3)
            ax.plot(cov, i, marker=marker, ms=5.2, color=color, zorder=4)
        ax.set_title(name)
        ax.grid(axis='y', visible=False)
        ax.tick_params(axis='y', length=0)
    axes[0].set_yticks(range(len(SCHEMES)), [s[1] for s in SCHEMES], color=INK)
    axes[0].set_ylim(len(SCHEMES) - 0.5, -0.5)
    axes[0].set_xlim(0.4, 1.7)
    axes[0].set_xticks([0.5, 1.0, 1.5], ['0.5', '1.0', '1.5'])
    fig.supxlabel('Mean WRMSSE (lower is better)', fontsize=9, x=0.6, y=0.055)
    fig.legend(handles=[handle(MUTED, 'o', '', 'Without covariates', mfc='white'),
                        handle(MUTED, 'o', '', 'With covariates')],
               loc='upper center', ncols=2, bbox_to_anchor=(0.6, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.97), w_pad=0.6)
    return fig


def fig_covariate_seeds(runs):
    t = m5_table(runs)
    cells = [('s7', 'Stride 7', OFF, 'o'), ('s7a', 'Stride 7,\non-phase', ON, 's'),
             ('s5', 'Stride 5', COP, 'D')]
    reported = {('mamba_global', 's7'): 0.20, ('mlp_global', 's7'): 0.16,
                ('lstm_global', 's7'): 0.24, ('s4_global', 's7'): 0.20,
                ('patchtst_global', 's7'): 0.08}
    w = t.pivot_table(index=['model', 'origin', 'seed'], columns='cell', values='value')
    fig, axes = plt.subplots(1, 5, figsize=(WIDTH, 2.4), sharey=True)
    jitter = np.linspace(-0.22, 0.22, 5)
    for ax, (model, name) in zip(axes, FAMILIES):
        ax.axhline(0, color=MUTED, lw=1)
        for i, (cell, _, color, marker) in enumerate(cells):
            delta = (w[f'{cell}_cov'] - w[f'{cell}_nocov']).loc[model].groupby('seed').mean().dropna()
            assert len(delta) == 5, (model, cell, len(delta))
            if (model, cell) in reported:
                check(f'{model} {cell} SD', delta.std(ddof=1), reported[model, cell], 6e-3)
            ax.plot(i + jitter, np.sort(delta), ls='', marker=marker, ms=4.8, color=color,
                    mec='white', mew=0.5)
        ax.set_xticks(range(3), ['Stride 7', 'On-phase', 'Stride 5'], fontsize=7, rotation=35,
                      ha='right', rotation_mode='anchor')
        ax.set_xlim(-0.5, 2.5)
        ax.set_title(name)
        ax.grid(axis='x', visible=False)
    axes[0].set_ylabel('Change in WRMSSE\nfrom adding covariates')
    axes[0].text(2.45, 0.02, 'worse', ha='right', va='bottom', fontsize=7.5, color=MUTED)
    axes[0].text(2.45, -0.02, 'better', ha='right', va='top', fontsize=7.5, color=MUTED)
    fig.tight_layout(w_pad=0.8)
    return fig


ELEC = {                                               # tab:elec, trained / other hours
    ('mlp_global', 8): (0.614, 0.656), ('mlp_global', 12): (0.616, 0.725),
    ('mlp_global', 24): (0.667, 0.937), ('lstm_global', 8): (0.654, 0.743),
    ('lstm_global', 12): (0.673, 0.955), ('lstm_global', 24): (0.715, 1.165),
    ('s4_global', 8): (0.758, 0.970), ('s4_global', 12): (0.783, 1.270),
    ('s4_global', 24): (0.860, 1.636), ('patchtst_global', 8): (0.561, 0.699),
    ('patchtst_global', 12): (0.551, 0.779), ('patchtst_global', 24): (0.579, 0.994),
}


def fig_electricity(runs):
    t = issue_table(runs, 'electricity', 'issue_hours.csv')
    t = t[t.cell.str.endswith('_nocov')]
    m = t.groupby(['model', 'cell', 'phase']).mean_rmsse.mean()
    trained = t.groupby(['cell', 'phase']).trained.agg(['min', 'max'])
    fams = [f for f in FAMILIES if f[0] != 'mamba_global']
    fig, axes = plt.subplots(len(fams), 3, figsize=(WIDTH, 5.7), sharex=True, sharey=True)
    for i, (model, name) in enumerate(fams):
        coprime = (m[model, 's23_nocov'] + m[model, 's25_nocov']) / 2
        for j, s in enumerate((24, 12, 8)):
            ax, cell = axes[i, j], f's{s}_nocov'
            y, tr = m[model, cell], trained.loc[cell]
            assert (tr['min'] == tr['max']).all()      # same trained hours in every run
            hours = y.index.to_numpy()
            for flag, r in zip((True, False), ELEC[model, s]):
                check(f'{model} stride {s} trained={flag}', y[tr['max'] == flag].mean(), r)
            on = tr['max'].to_numpy(bool)
            assert on.sum() == 24 // s
            ax.plot(hours, coprime, color=COP, lw=1.3, ls=(0, (4, 1.6)))
            ax.plot(hours, y, color=OFF)
            ax.plot(hours[on], y[on], ls='', marker='s', ms=5.5, color=ON, mec='white', mew=0.6)
            if i == 0:
                ax.set_title(f'Stride {s} ($g = {s}$)')
            if j == 0:
                ax.set_ylabel(f'{name}\nRMSSE')
            if i == len(fams) - 1:
                ax.set_xlabel('Hour of day the forecast is issued')
    axes[0, 0].set_xticks(range(0, 24, 6))
    axes[0, 0].set_ylim(0.4, None)
    fig.legend(handles=[handle(OFF, label='Aliased stride'),
                        handle(ON, 's', '', 'Aliased stride, trained hour'),
                        handle(COP, ls=(0, (4, 1.6)), label='Coprime strides (23 and 25)')],
               loc='upper center', ncols=3, bbox_to_anchor=(0.53, 1.015))
    fig.tight_layout(rect=(0, 0, 1, 0.975), w_pad=0.8, h_pad=0.8)
    return fig


NN5 = {'mlp_global': (0.616, 1.133), 'lstm_global': (0.616, 1.179),
       's4_global': (0.631, 1.183), 'patchtst_global': (0.597, 0.941)}   # tab:nn5-phase


def fig_nn5(runs):
    t = issue_table(runs, 'nn5', 'issue_days.csv')
    fams = [f for f in FAMILIES if f[0] != 'mamba_global']
    off = t[t.cell == 's7_nocov'].groupby(['model', 'expected_offset']).mean_rmsse.mean()
    # Coprime models are matched on the issue day: the same day of the test week.
    key = ['model', 'origin', 'issue_day']
    days = t[t.cell == 's7_nocov'][[*key, 'expected_offset']].drop_duplicates()
    assert not days.duplicated(key).any()
    cop = t[t.cell == 's5_nocov'].drop(columns='expected_offset').merge(days, on=key)
    cop = cop.groupby(['model', 'expected_offset']).mean_rmsse.mean()
    fig, axes = plt.subplots(1, len(fams), figsize=(WIDTH, 2.3), sharey=True)
    for ax, (model, name) in zip(axes, fams):
        y = off[model]
        trained, other = NN5[model]
        check(f'NN5 {model} trained', y[0], trained)
        check(f'NN5 {model} other', y[1:].mean(), other)   # mean over the six other days
        ax.plot(cop[model].index, cop[model], color=COP, lw=1.3, ls=(0, (4, 1.6)))
        ax.plot(y.index, y, color=OFF, marker='o', ms=4.2)
        ax.plot(0, y[0], marker='s', ms=6, color=ON, mec='white', mew=0.6, zorder=4)
        ax.set_title(name)
        ax.set_xticks(range(7))
    fig.supxlabel('Days between the trained weekday and the issue day', fontsize=9, y=0.04)
    axes[0].set_ylabel('Mean RMSSE')
    axes[0].set_ylim(0.4, None)
    fig.legend(handles=[handle(OFF, 'o', label='Stride 7'),
                        handle(ON, 's', '', 'Stride 7, trained weekday'),
                        handle(COP, ls=(0, (4, 1.6)), label='Stride 5')],
               loc='upper center', ncols=3, bbox_to_anchor=(0.53, 1.04))
    fig.tight_layout(rect=(0, 0.03, 1, 0.95), w_pad=0.8)
    return fig


STORES = {'mlp_global': (0.36, -0.15), 'lstm_global': (0.17, -0.13),
          's4_global': (0.07, -0.28), 'patchtst_global': (-0.05, -0.13)}   # tab:stores


def fig_stores(runs):
    """Covariate effect in every store: seed means (over windows) and their range."""
    t = stores_table(runs)
    w = t.pivot_table(index=['store', 'model', 'seed', 'origin'], columns='cell', values='value')
    cells = [('s7', 'Stride 7', OFF, 'o', -0.22), ('s7a', 'Stride 7, on-phase', ON, 's', 0.0),
             ('s5', 'Stride 5', COP, 'D', 0.22)]
    stores = ['CA_1', 'CA_2', 'CA_3', 'CA_4', 'TX_1', 'TX_2', 'TX_3', 'WI_1', 'WI_2', 'WI_3']
    fams = [f for f in FAMILIES if f[0] != 'mamba_global']
    fig, axes = plt.subplots(1, len(fams), figsize=(WIDTH, 3.6), sharey=True, sharex=True)
    for ax, (model, name) in zip(axes, fams):
        ax.axvline(0, color=MUTED, lw=1)
        for cell, _, color, marker, dy in cells:
            eff = (w[f'{cell}_cov'] - w[f'{cell}_nocov']).xs(model, level='model')
            seed = eff.groupby(['store', 'seed']).mean()        # average the two windows
            store = seed.groupby('store').mean()
            assert sorted(store.index) == stores, (model, cell, list(store.index))
            if cell in ('s7', 's5'):
                check(f'{model} {cell} store mean', store.mean(),
                      STORES[model][0 if cell == 's7' else 1], 6e-3)
            for i, st in enumerate(stores):
                v = seed.loc[st]
                ax.plot([v.min(), v.max()], [i + dy] * 2, color=color, lw=1.1, alpha=0.6)
                ax.plot(store[st], i + dy, marker=marker, ms=3.8, color=color, ls='',
                        mec='white', mew=0.4)
        ax.set_title(name)
        ax.grid(axis='y', visible=False)
        ax.tick_params(axis='y', length=0)
    axes[0].set_yticks(range(len(stores)), [s.replace('_', ' ') for s in stores], color=INK)
    axes[0].set_ylim(len(stores) - 0.5, -0.6)
    fig.supxlabel('Change in WRMSSE from adding covariates (right is worse)', fontsize=9, y=0.03)
    fig.legend(handles=[handle(c[2], c[3], label=c[1]) for c in cells],
               loc='upper center', ncols=3, bbox_to_anchor=(0.53, 1.03))
    fig.tight_layout(rect=(0, 0.03, 1, 0.95), w_pad=0.6)
    return fig


def fig_origins(_):
    d0 = pd.Timestamp('2016-01-04')
    parts = [('O1', '2016-02-01', '2016-02-29', '2016-03-28'),
             ('O2', '2016-02-29', '2016-03-28', '2016-04-25'),
             ('O3', '2016-03-28', '2016-04-25', '2016-05-23')]
    fig, ax = plt.subplots(figsize=(WIDTH, 1.6))
    for i, (_, v, t, e) in enumerate(parts):
        edges = [d0, *map(pd.Timestamp, (v, t, e))]
        for k, (color, label, ink) in enumerate([('#d9d9d9', 'training', INK),
                                                 ('#9dc8f7', 'validation', INK),
                                                 ('#1757ac', 'test', 'white')]):
            width = (edges[k + 1] - edges[k]).days
            ax.barh(i, width - 0.6, left=(edges[k] - d0).days, height=0.52, color=color)
            ax.text((edges[k] - d0).days + width / 2, i, label, ha='center', va='center',
                    fontsize=8, color=ink)
    ticks = pd.to_datetime(['2016-02-01', '2016-02-29', '2016-03-28', '2016-04-25', '2016-05-23'])
    ax.set_xticks([(x - d0).days for x in ticks], [f'{x.day} {x:%b}' for x in ticks])
    ax.set_yticks(range(3), [p[0] for p in parts], color=INK, fontsize=9)
    ax.set_ylim(2.5, -0.5)
    ax.set_xlabel('2016 (training data start on 30 July 2011)')
    ax.grid(axis='y', visible=False)
    ax.tick_params(axis='y', length=0)
    ax.spines['left'].set_visible(False)
    return fig


def fig_levels(_):
    """Error by distinct hierarchy level: the first Mamba, its correction, LightGBM."""
    levels = ['Level_1', 'Level_4', 'Level_5', 'Level_10']
    names = ['Store total', 'Category', 'Department', 'Item']
    first = pd.read_csv(ART / 'seed_42/mamba_ablation_results.csv').set_index('model')
    first = first.loc['mamba_global', levels]
    check('first Mamba, store total', first['Level_1'], 1.498)
    check('first Mamba, item', first['Level_10'], 0.831)
    lgbm = pd.read_csv(ART / 'benchmark_results.csv').set_index('model').loc['lightgbm', levels]
    fixed = pd.concat([pd.read_csv(ART / f'G15_study/seed_{s}/reconciliation_study.csv')
                       .set_index('model').loc[['posthoc_bu'], levels] for s in (42, 1, 7)]).mean()
    for v, r in zip(fixed, (0.299, 0.406, 0.476, 0.785)):
        check('corrected Mamba level', v, r)
    fig, ax = plt.subplots(figsize=(WIDTH * 0.82, 2.2))
    y = np.arange(4)
    ax.hlines(y, fixed, first, color=GRID, lw=2.2, zorder=1)
    ax.plot(first, y, ls='', marker='o', ms=6, color=OFF, label='Mamba, as first trained')
    ax.plot(fixed, y, ls='', marker='D', ms=5.5, color=COP, label='Mamba, corrected')
    ax.plot(lgbm, y, ls='', marker='|', ms=12, mew=1.8, color=INK, label='LightGBM')
    ax.set_yticks(y, names, color=INK, fontsize=9)
    ax.set_ylim(3.5, -0.5)
    ax.set_xlim(0, 1.7)
    ax.set_xlabel('RMSSE (lower is better)')
    ax.grid(axis='y', visible=False)
    ax.tick_params(axis='y', length=0)
    fig.legend(*ax.get_legend_handles_labels(), loc='upper center', ncols=3,
               bbox_to_anchor=(0.53, 1.05))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


def fig_reconciliation(_):
    md = (ART / 'G15_study/r2_significance.md').read_text()
    head = next(l for l in md.splitlines() if l.startswith('| model') and 'seedmean_ci_low' in l)
    cols = [c.strip() for c in head.strip('|').split('|')]
    body = md[md.index(head):].split('\n\n')[0].splitlines()[2:]
    t = pd.DataFrame([[c.strip() for c in l.strip('|').split('|')] for l in body], columns=cols)
    t = t[t.model != 'trainable_levelwise_wls']        # same function as wrmsse on this data
    num = ['mean_delta', 'seedmean_ci_low', 'seedmean_ci_high', 'seedmean_p_holm']
    t[num] = t[num].astype(float)
    assert len(t) == 10
    fig, ax = plt.subplots(figsize=(WIDTH * 0.86, 2.9))
    for i, r in enumerate(t.itertuples()):
        sig = r.seedmean_p_holm < 0.05
        color, marker = (OFF, 'o') if sig else (COP, 'D')
        ax.plot([r.seedmean_ci_low, r.seedmean_ci_high], [i, i], color=color, lw=1.6)
        ax.plot(r.mean_delta, i, marker=marker, ms=5.5, color=color)
    ax.axvline(0, color=INK, lw=1.1, ls=(0, (4, 2.5)), zorder=1)
    names = [m.replace('posthoc_', '').replace('trainable_', '') for m in t.model]
    ax.set_yticks(range(len(t)), names, color=INK, family='DejaVu Sans Mono', fontsize=7)
    n_post = int(t.model.str.startswith('posthoc').sum())
    ax.axhline(n_post - 0.5, color='#999999', lw=0.6)
    ax.text(1.62, n_post - 0.62, 'post-hoc', ha='right', va='bottom', fontsize=8, color=MUTED)
    ax.text(1.62, n_post - 0.40, 'trainable', ha='right', va='top', fontsize=8, color=MUTED)
    ax.set_ylim(len(t) - 0.5, -0.6)
    ax.set_xlim(-0.1, 1.64)
    ax.set_xlabel('Change in WRMSSE against bottom-up, with 95% interval (right is worse)')
    ax.grid(axis='y', visible=False)
    ax.tick_params(axis='y', length=0)
    fig.legend(handles=[handle(OFF, 'o', label='Significantly worse'),
                        handle(COP, 'D', label='Not significant')],
               loc='upper center', ncols=2, bbox_to_anchor=(0.57, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return fig


FIGURES = {                                            # name -> (function, documents)
    'sampling': (fig_sampling, 'paper thesis'),
    'identifiability': (fig_identifiability, 'paper thesis'),
    'rotation': (fig_rotation, 'paper thesis'),
    'synthetic': (fig_synthetic, 'paper thesis'),
    'families': (fig_families, 'paper thesis'),
    'covariate_seeds': (fig_covariate_seeds, 'paper thesis'),
    'stores': (fig_stores, 'paper thesis'),
    'electricity': (fig_electricity, 'paper thesis'),
    'nn5': (fig_nn5, 'thesis'),
    'origins': (fig_origins, 'thesis'),
    'levels': (fig_levels, 'thesis'),
    'reconciliation': (fig_reconciliation, 'thesis'),
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--only', nargs='*', choices=list(FIGURES))
    ap.add_argument('--preview', type=Path, help='also write PNGs here')
    a = ap.parse_args(argv)
    runs = run_dirs()
    for name in a.only or FIGURES:
        func, docs = FIGURES[name]
        fig = func(runs)
        for doc in docs.split():
            out = ROOT / doc / 'figures' / f'{name}.pdf'
            out.parent.mkdir(exist_ok=True)
            fig.savefig(out, bbox_inches='tight', pad_inches=0.02,
                        metadata={'CreationDate': None})
        if a.preview:
            a.preview.mkdir(parents=True, exist_ok=True)
            fig.savefig(a.preview / f'{name}.png', dpi=170, bbox_inches='tight', pad_inches=0.05)
        plt.close(fig)
        print(f'{name}: {docs}')


if __name__ == '__main__':
    main()
