"""
P1 — controlled synthetic test of stride aliasing ("phase locking").

All series share a calendar-anchored seasonal profile of period P (as weekdays
are shared across M5 items).  A direct multi-step MLP is trained on windows
sampled at stride s, with or without horizon-aligned phase covariates
(one-hot of the target step's phase, the analogue of the M5 calendar
covariates).  It is then asked to forecast from P different inference origins,
one ending on each phase, so every residual offset 0..g-1 is exercised.

Hypotheses (m5_baselines/phase_lock.py):
  H1  g = gcd(s, P) = P, no covariates: the forecast is rotated by exactly
      expected_offset(...) and error rises whenever the offset is nonzero.
  H2  g = 1: error does not depend on the inference phase.
  H3  covariates remove the dependence when they vary across training windows
      (g < P) -- but are INERT when g = P: every training window then sees the
      identical covariate block, so they carry no information and the model
      ignores them.  (Found in the first smoke run; the M5 s7_cov cell tests it.)
  (1 < g < P is reported, not assumed: the model must partly read the
   context there, and whether that generalises to unseen phases is empirical.)

Every configuration gets the SAME number of gradient steps (windows sampled
with replacement), so stride changes which windows exist, not how much
training happens.

Usage
  uv run python scripts/synthetic_phase_lock.py                 # full grid (~20-30 min CPU)
  uv run python scripts/synthetic_phase_lock.py --quick         # smoke test
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from m5_baselines.phase_lock import expected_offset, phase_fingerprint, trained_phases  # noqa: E402

# period -> (context L, horizon H, strides to test)
GRID = {
    7:  (56, 28, list(range(1, 15))),
    12: (48, 24, [1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13, 24]),
    24: (96, 48, [1, 2, 3, 4, 5, 6, 7, 8, 12, 23, 24, 25, 48]),
}


def profile(P: int) -> np.ndarray:
    """Asymmetric seasonal shape (a pure sinusoid would hide some shifts)."""
    ph = np.arange(P)
    p = 1.0 + 0.45 * np.sin(2 * np.pi * ph / P)
    p[-max(1, P // 4):] += 0.6          # 'weekend' bump at the end of the cycle
    return p / p.mean()


def make_data(P, n_series, t_total, seed):
    rng = np.random.default_rng(seed)
    prof = profile(P)
    level = rng.uniform(2.0, 20.0, n_series)
    t = np.arange(t_total)
    mean = level[:, None] * prof[t % P][None, :]
    y = rng.poisson(mean).astype(np.float32)
    return y, mean.astype(np.float32)


class MLP(nn.Module):
    def __init__(self, L, H, cov_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(L + cov_dim, 128), nn.ReLU(),
                                 nn.Linear(128, 128), nn.ReLU(),
                                 nn.Linear(128, H))

    def forward(self, x, cov=None):
        if cov is not None:
            x = torch.cat([x, cov.flatten(1)], dim=1)
        return self.net(x)


def cov_block(P, start, H):
    """One-hot phase for each of the H target steps starting at index start."""
    m = np.zeros((H, P), np.float32)
    m[np.arange(H), (start + np.arange(H)) % P] = 1.0
    return m


def run_one(P, s, use_cov, seed, n_series, steps, n_cycles):
    L, H, _ = GRID[P]
    t_train = n_cycles * P                       # training data ends here
    t_total = t_train + P + H                    # room for P inference origins
    y, mean = make_data(P, n_series, t_total, seed)
    scale = y[:, :t_train].max(axis=1, keepdims=True).clip(min=1.0)
    yn = y / scale

    starts = np.arange(0, t_train - L - H + 1, s)     # windows within training data
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 1)
    model = MLP(L, H, P * H if use_cov else 0)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    cov_cache = {}
    for _ in range(steps):
        si = rng.integers(0, n_series, 256)
        wi = starts[rng.integers(0, len(starts), 256)]
        x = torch.tensor(np.stack([yn[a, b:b + L] for a, b in zip(si, wi)]))
        tgt = torch.tensor(np.stack([yn[a, b + L:b + L + H] for a, b in zip(si, wi)]))
        cov = None
        if use_cov:
            cov = torch.tensor(np.stack([cov_cache.setdefault((b + L) % P, cov_block(P, b + L, H))
                                         for b in wi]))
        loss = ((model(x, cov) - tgt) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()

    rows = []
    model.eval()
    phases = set(trained_phases(s, P, L))
    with torch.no_grad():
        for d in range(P):
            e = t_train + d                          # inference context ends here
            x = torch.tensor(yn[:, e - L:e])
            cov = (torch.tensor(np.broadcast_to(cov_block(P, e, H), (n_series, H, P)).copy())
                   if use_cov else None)
            f = model(x, cov).numpy() * scale       # (n_series, H)
            truth = mean[:, e:e + H]
            rel = float(np.sqrt(((f - truth) ** 2).mean()) / truth.mean())
            fp = phase_fingerprint(truth.sum(0), f.sum(0), P)
            rows.append({'period': P, 'stride': s, 'g': gcd(s, P), 'cov': use_cov,
                         'seed': seed, 'origin_phase': e % P,
                         'in_trained': (e % P) in phases,
                         'expected_offset': expected_offset(s, P, L, e),
                         'best_shift': fp['best_shift'], 'corr_shift0': fp['corr_shift0'],
                         'rel_rmse_vs_mean': rel})
    return rows


def regime(g, P):
    return 'g=1' if g == 1 else ('g=P' if g == P else '1<g<P')


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['regime'] = [regime(g, P) for g, P in zip(df.g, df.period)]
    # Does the measured rotation equal the predicted one (mod P)?
    df['shift_matches'] = ((-df.best_shift) % df.period) == (df.expected_offset % df.period)
    return (df.groupby(['period', 'regime', 'cov', 'in_trained'])
              .agg(runs=('rel_rmse_vs_mean', 'size'),
                   rel_rmse=('rel_rmse_vs_mean', 'mean'),
                   corr_shift0=('corr_shift0', 'mean'),
                   shift_matches_pred=('shift_matches', 'mean'))
              .round(4).reset_index())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--periods', type=int, nargs='+', default=[7, 12, 24])
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--n-series', type=int, default=200)
    ap.add_argument('--n-cycles', type=int, default=60)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--out', default='artifacts/synthetic')
    ap.add_argument('--quick', action='store_true')
    a = ap.parse_args()
    if a.quick:
        a.periods, a.seeds, a.steps, a.n_series = [7], [0], 400, 50
    torch.set_num_threads(a.threads)

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows, t0 = [], time.time()
    for P in a.periods:
        strides = GRID[P][2] if not a.quick else [1, 5, 7, 14]
        for s in strides:
            for cov in (False, True):
                for seed in a.seeds:
                    rows += run_one(P, s, cov, seed, a.n_series, a.steps, a.n_cycles)
            print(f'P={P} s={s:>2} done ({time.time() - t0:.0f}s)', flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out / 'phase_lock_results.csv', index=False)
    summ = summarise(df)
    (out / 'phase_lock_summary.md').write_text(
        '# Synthetic stride-aliasing study (P1)\n\n'
        f'steps={a.steps} n_series={a.n_series} n_cycles={a.n_cycles} seeds={a.seeds}\n\n'
        + summ.to_markdown(index=False) + '\n')
    json.dump(vars(a), open(out / 'phase_lock_args.json', 'w'), indent=2)
    print(summ.to_string(index=False))


if __name__ == '__main__':
    main()
