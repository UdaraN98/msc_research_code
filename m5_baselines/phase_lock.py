"""
Stride aliasing ("phase locking") — the arithmetic behind the M5 weekly-phase bug.

Training windows start at i = 0, s, 2s, ... and have a context of length L, so
window k's context ends at  e_k = L + k*s  (exclusive end index).  Modulo the
seasonal period P those ends take only

    { (L + k*s) mod P }  =  { L mod g + j*g : j = 0 .. P/g - 1 },   g = gcd(s, P)

i.e. P/g of the P phases.  With g = P (stride a multiple of the period, e.g.
stride 7 on daily data with a weekly cycle) every training context ends on the
SAME phase, so a direct multi-step model can encode seasonality by output
position alone; an inference context ending on a different phase then rotates
the whole seasonal pattern by

    offset = (e_inf - L) mod g          (0 = aligned)

which for M5 CA_1 was (1731 - 56) mod 7 = 2 days, measured exactly.

These helpers are model-agnostic: they need only the stride, period, context
length and where inference contexts end.
"""
from __future__ import annotations

from math import gcd

import numpy as np


def trained_phases(stride: int, period: int, context_len: int, start: int = 0) -> list[int]:
    """Phases (mod period) at which training contexts end."""
    g = gcd(stride, period)
    base = (start + context_len) % g
    return sorted((base + j * g) % period for j in range(period // g))


def phase_coverage(stride: int, period: int) -> float:
    """Fraction of the period's phases seen by training contexts (1/g ... 1)."""
    return 1.0 / gcd(stride, period)


def expected_offset(stride: int, period: int, context_len: int,
                    inference_end: int, start: int = 0) -> int:
    """Residual phase offset of an inference context ending at index inference_end.

    0 means the inference context ends on a trained phase.  Nonzero values are
    the rotation a purely positional model would apply (exact when g = period).
    """
    g = gcd(stride, period)
    return (inference_end - context_len - start) % g


def phase_fingerprint(actual: np.ndarray, forecast: np.ndarray, period: int,
                      max_shift: int | None = None) -> dict:
    """Best circular shift aligning a forecast with the actuals.

    Works on any 1-D aggregate (e.g. a store total).  Returns the correlation at
    shift 0, the best shift and its correlation.  A correctly phased forecast
    has best_shift == 0; a phase-locked one has best_shift == -offset (mod P).
    This is the diagnostic that found the M5 bug, generalised from
    scripts/diagnose_phase_alignment.py.
    """
    a = np.asarray(actual, dtype=float)
    f = np.asarray(forecast, dtype=float)
    if a.shape != f.shape or a.ndim != 1:
        raise ValueError('actual and forecast must be 1-D and the same length')
    m = max_shift if max_shift is not None else period // 2

    def corr(x, y):
        if np.std(x) == 0 or np.std(y) == 0:
            return 0.0
        return float(np.corrcoef(x, y)[0, 1])

    best = max(((corr(a, np.roll(f, k)), k) for k in range(-m, m + 1)),
               key=lambda t: (t[0], -abs(t[1])))
    return {'corr_shift0': corr(a, f), 'best_shift': int(best[1]),
            'corr_best': best[0]}
