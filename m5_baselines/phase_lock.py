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

Window anchoring
----------------
Libraries differ in WHERE the stride grid is anchored, and that changes which
phases are trained.

anchor='start' (this repo's ssm_base, a plain `range(0, n, s)` loop): window k
starts at start + k*s, so its context ends at

    e_k = start + L + k*s.

anchor='end' (Darts and other samplers that count windows back from the series
end): let T be the training series' (exclusive) end and H the target length
of a window (Darts: output_chunk_length + output_chunk_shift).  The last
window's target is [T-H, T), so its context ends at T-H, and window k (k >= 0,
counted backwards) has its context end, i.e. its training origin, at

    e_k = T - H - k*s.

Mod P, {-k*s mod P : k >= 0} is the subgroup of multiples of g = gcd(s, P)
(the multiples of g are closed under negation), so

    { e_k mod P }  =  { (T - H) mod g + j*g : j = 0 .. P/g - 1 },

the same coset structure as the start-anchored case but with base
(T - H) mod g in place of (start + L) mod g: the context length drops out and
the series END fixes the phase.  An inference context ending at e_inf is then
offset by

    offset = (e_inf - (T - H)) mod g.

Corollary: predicting straight off the end of the training series
(e_inf = T, Darts' usual `fit(train); predict(n)`) gives offset = H mod g,
which is 0 whenever the window's target length is a multiple of the period
(M5: H = 28, P = 7).  Extending the inference series by D days past T (e.g.
appending the validation window) gives (D + H) mod g.  If `series_end`
already denotes the last training ORIGIN (origins at T - k*s), pass H = 0.
Under end anchoring, multi-series training anchors each series at its own end,
so series ending on different dates train on different phase sets.

Detection test
--------------
phase_fingerprint() is a point diagnostic with no null distribution.  The
detection test has two levels:
  L1 phase_stratified_test   within one model: is the per-issue-time loss
                             phase-dependent?  (permutation of residue labels
                             within cycles; black-box ANOVA and coset-scan
                             statistics, plus a known-trained-set contrast)
  L2 control_calibrated_test is that phase dependence larger than in
                             coprime-stride controls of the same family?
                             (with an optional relevance margin, and
                             control_effect_bound for a confidence bound)
Size and power: scripts/phase_test_calibration.py ->
artifacts/detection/phase_test_calibration.md.
"""
from __future__ import annotations

from math import gcd

import numpy as np


ANCHORS = ('start', 'end')


def _origin_base(context_len: int, start: int, anchor: str,
                 series_end: int | None, horizon: int) -> int:
    """One training origin (context end); all others differ by multiples of s."""
    if anchor == 'start':
        return start + context_len
    if anchor == 'end':
        if series_end is None:
            raise ValueError("anchor='end' needs series_end (the training series' end)")
        return series_end - horizon
    raise ValueError(f'anchor must be one of {ANCHORS}, got {anchor!r}')


def trained_phases(stride: int, period: int, context_len: int, start: int = 0, *,
                   anchor: str = 'start', series_end: int | None = None,
                   horizon: int = 0) -> list[int]:
    """Phases (mod period) at which training contexts end.

    anchor='start': windows start at start + k*stride (default; context ends
    at start + context_len + k*stride).  anchor='end': windows counted back
    from `series_end` (context ends at series_end - horizon - k*stride; see
    the module docstring for the derivation).
    """
    g = gcd(stride, period)
    base = _origin_base(context_len, start, anchor, series_end, horizon) % g
    return sorted((base + j * g) % period for j in range(period // g))


def phase_coverage(stride: int, period: int) -> float:
    """Fraction of the period's phases seen by training contexts (1/g ... 1)."""
    return 1.0 / gcd(stride, period)


def expected_offset(stride: int, period: int, context_len: int,
                    inference_end: int, start: int = 0, *, anchor: str = 'start',
                    series_end: int | None = None, horizon: int = 0) -> int:
    """Residual phase offset of an inference context ending at index inference_end.

    0 means the inference context ends on a trained phase.  Nonzero values are
    the rotation a purely positional model would apply (exact when g = period).
    anchor='start': (inference_end - context_len - start) mod g.
    anchor='end':   (inference_end - (series_end - horizon)) mod g.
    """
    g = gcd(stride, period)
    base = _origin_base(context_len, start, anchor, series_end, horizon)
    return (inference_end - base) % g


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


def shift_matches_offset(best_shift: int, offset: int, period: int) -> bool:
    """Is a fingerprint shift the one an aliasing offset predicts (shift == -offset mod P)?"""
    return (best_shift + offset) % period == 0


def aggregate_totals(forecast, actuals):
    """Daily totals over the (series, date) rows a forecast and the actuals share.

    forecast: DataFrame[series_id, date, point_forecast]; actuals:
    DataFrame[id, date, sales].  Returns (dates, actual_total, forecast_total).
    """
    import pandas as pd
    fc = (forecast.rename(columns={'series_id': 'id'})
          [['id', 'date', 'point_forecast']].copy())
    ac = actuals[['id', 'date', 'sales']].copy()
    fc['date'] = pd.to_datetime(fc['date'])
    ac['date'] = pd.to_datetime(ac['date'])
    m = fc.merge(ac, on=['id', 'date'], how='inner')
    if m.empty:
        raise ValueError('forecast and actuals share no (series, date) rows')
    tot = m.groupby('date')[['sales', 'point_forecast']].sum().sort_index()
    return (tot.index, tot['sales'].to_numpy(float),
            tot['point_forecast'].to_numpy(float))


# ---------------------------------------------------------------------------
# Detection test: does forecast loss depend on the issue phase?
# ---------------------------------------------------------------------------

SCHEMES = ('rotate', 'shuffle')
ADJUSTMENTS = ('diff', 'log_ratio')


def _divisors(n: int) -> list[int]:
    return [d for d in range(1, n + 1) if n % d == 0]


def coset_candidates(period: int) -> list[tuple[int, tuple[int, ...]]]:
    """Every residue set an aliased stride can train on: (g, coset) pairs.

    For each divisor g > 1 of the period and each base b < g, the coset
    {b, b+g, b+2g, ...} (mod period), i.e. trained_phases() of some stride
    with gcd(stride, period) = g.  g = period gives the single residues.
    """
    return [(g, tuple(range(b, period, g)))
            for g in _divisors(period) if g > 1 for b in range(g)]


def _permuted_labels(residues, block_idx, period, n_perm, scheme, rng):
    """(n_perm + 1, n) residue labels; row 0 is the observed labelling."""
    n = len(residues)
    if scheme == 'rotate':
        nb = int(block_idx.max()) + 1
        k = rng.integers(0, period, size=(n_perm, nb))
        perm = (residues[None, :] + k[:, block_idx]) % period
    else:  # shuffle: a uniformly random permutation of the labels inside each block
        order = np.argsort(block_idx, kind='stable')
        keys = rng.random((n_perm, n)) + 2.0 * block_idx[order][None, :]
        within = np.argsort(keys, axis=1)       # stays inside each block's segment
        perm = np.empty((n_perm, n), dtype=residues.dtype)
        perm[:, order] = residues[order][within]
    return np.vstack([residues[None, :], perm])


def phase_stratified_test(errors, residues, period: int, *, n_perm: int = 4999,
                          seed: int = 0, trained=None, blocks=None, reference=None,
                          adjust: str = 'diff', scheme: str = 'rotate') -> dict:
    """Permutation test for issue-phase dependence of forecast loss (stride aliasing).

    Level 1 of the detection test (level 2: control_calibrated_test).  The
    phase fingerprint above has no null distribution; this does.

    Parameters
    ----------
    errors    : one loss per forecast issue time (e.g. mean RMSSE over series,
                or the RMSSE of the aggregate), in issue-time order.
    residues  : the issue time's phase mod `period` (e.g. issue_end_t % P).
    trained   : optional residues on which training contexts ended
                (trained_phases()); enables the one-sided contrast.
    blocks    : block label per issue time.  Default: consecutive runs of
                `period` issue times (np.arange(n) // period), i.e. one block
                per seasonal cycle when `errors` are in time order.  To pool
                several runs (seeds, origins) pass one label per (run, cycle).
    reference : optional per-issue-time loss of a phase-equivariant reference
                on the same issue times and data (a coprime-stride sibling,
                or seasonal naive).  The test then runs on errors - reference
                (adjust='diff') or log(errors / reference) (adjust='log_ratio').
    scheme    : 'rotate' (default) or 'shuffle'; see below.

    Statistics (all on block-centred losses x = e - mean of e in its block)
    -----------------------------------------------------------------------
    anova      : black box, omnibus.  eta2 = SS_between_residues / SS_total;
                 effect size rel_dispersion = RMS residue-mean deviation /
                 mean loss.
    coset_scan : black box, aliasing-shaped (needs no stride).  For every
                 residue set a stride can train on (the cosets of g*Z_P,
                 g | P, g > 1; coset_candidates()) the contrast
                 (mean_rest - mean_coset) / sqrt(1/n_coset + 1/n_rest); the
                 statistic is the max over candidates (reported / sd of x)
                 and the argmax estimates (g, trained set).  The max is
                 recalibrated under the permutation null, so the scan carries
                 no multiple-comparison inflation.  Effect size rel_gap =
                 (mean_rest - mean_coset) / mean loss at the argmax.
    contrast   : needs `trained`.  One-sided mean(untrained) - mean(trained);
                 effect size rel = contrast / mean loss.

    p-values are Monte Carlo permutation p-values (1 + #{T* >= T}) / (1 + n_perm),
    valid for any n_perm.

    The null, and why the permutation has the right size for it
    ------------------------------------------------------------
    H0: the loss process indexed by issue time is stationary, with no
    component periodic in the issue phase.  Three things break naive
    exchangeability:

    1. Serial correlation.  Consecutive issue times share H-1 of their H
       targets, so their losses are strongly correlated.  scheme='rotate'
       relabels each block by a random cyclic shift r -> (r + k_b) mod P:
       a block of P consecutive issue times keeps its internal order (its
       autocorrelation is untouched); only the phase at which the block
       starts is randomised.  Under H0 a block's joint law does not depend
       on its starting phase, so a common shift is an exact symmetry;
       independent shifts per block also assume the blocks are close to
       independent.  scheme='shuffle' (a free permutation inside each
       block) assumes within-block exchangeability, which positive serial
       correlation violates in the conservative direction.
       Resolution: rotation has P**n_blocks relabellings, but anova and the
       coset scan are invariant to a COMMON shift (and the scan to shifts
       by multiples of g), so their p-values cannot go below about
       P**-(K-1) and g**-(K-1) with K blocks.  ONE block (e.g. NN5's single
       test week) leaves the black-box statistics permutation-invariant
       (p = 1 under either scheme) and the contrast at p >= |trained|/P.
    2. Level shifts between cycles (a holiday week, a drift between
       origins): removed by centring within blocks and permuting only
       within blocks.  A trend WITHIN cycles that repeats in every cycle is
       not removed and would be flagged.
    3. Phase dependence that is not aliasing.  (a) Intrinsic difficulty:
       if the loss window is a whole number of periods, a seasonal-stationary
       series gives an oracle the same loss law at every issue phase;
       short-horizon or per-step losses do not (whether the weekend is
       scored depends on the issue day).  `reference` removes a profile the
       reference shares.  (b) Every TRAINED model is somewhat phase-dependent
       (finite windows per phase, horizon x phase interactions), so with
       precise losses (many series, several cycles) this test rejects for
       coprime strides too: it detects phase dependence, of which aliasing
       is the large, coset-shaped special case.  Measured in
       artifacts/detection/phase_test_calibration.md.  To attribute the
       phase dependence to the stride, compare the effect sizes with
       coprime-stride controls (control_calibrated_test).
    """
    e = np.asarray(errors, dtype=float)
    r = np.asarray(residues)
    if e.ndim != 1 or r.ndim != 1 or len(e) != len(r):
        raise ValueError('errors and residues must be 1-D and the same length')
    if isinstance(period, bool) or not isinstance(period, (int, np.integer)) or period < 2:
        raise ValueError(f'period must be an integer >= 2, got {period!r}')
    if len(e) < 2:
        raise ValueError('need at least two issue times')
    if not np.all(np.isfinite(e)):
        raise ValueError('errors must be finite')
    scale = 1.0 if (reference is not None and adjust == 'log_ratio') else float(np.mean(np.abs(e)))
    scale = scale if scale > 0 else 1.0
    if not np.issubdtype(r.dtype, np.integer):
        if not np.issubdtype(r.dtype, np.number) or not np.all(np.mod(r, 1) == 0):
            raise ValueError('residues must be integers')
    r = r.astype(np.int64) % period
    if scheme not in SCHEMES:
        raise ValueError(f'scheme must be one of {SCHEMES}, got {scheme!r}')
    if adjust not in ADJUSTMENTS:
        raise ValueError(f'adjust must be one of {ADJUSTMENTS}, got {adjust!r}')
    if isinstance(n_perm, bool) or not isinstance(n_perm, (int, np.integer)) or n_perm < 1:
        raise ValueError(f'n_perm must be a positive integer, got {n_perm!r}')
    if reference is not None:
        ref = np.asarray(reference, dtype=float)
        if ref.shape != e.shape or not np.all(np.isfinite(ref)):
            raise ValueError('reference must be finite and the same shape as errors')
        if adjust == 'log_ratio':
            if np.any(e <= 0) or np.any(ref <= 0):
                raise ValueError("adjust='log_ratio' needs positive errors and reference")
            e = np.log(e) - np.log(ref)
        else:
            e = e - ref
    if blocks is None:
        blocks = np.arange(len(e)) // period
    blocks = np.asarray(blocks)
    if blocks.shape != e.shape:
        raise ValueError('blocks must have one label per issue time')
    _, block_idx = np.unique(blocks, return_inverse=True)
    block_idx = block_idx.reshape(-1)
    tr_mask = None
    if trained is not None:
        tr = sorted({int(t) % period for t in np.atleast_1d(trained)})
        if not tr:
            raise ValueError('trained must name at least one residue')
        if len(tr) == period:
            raise ValueError('trained covers every residue: no untrained phase to contrast')
        tr_mask = np.zeros(period)
        tr_mask[tr] = 1.0

    # Centre within blocks (removes level shifts; invariant under relabelling).
    bsum = np.bincount(block_idx, weights=e)
    bcnt = np.bincount(block_idx)
    x = e - (bsum / bcnt)[block_idx]
    n = len(x)

    rng = np.random.default_rng(seed)
    labs = _permuted_labels(r, block_idx, period, int(n_perm), scheme, rng)
    rows = labs.shape[0]
    flat = (np.arange(rows)[:, None] * period + labs).ravel()
    sums = np.bincount(flat, weights=np.tile(x, rows),
                       minlength=rows * period).reshape(rows, period)
    cnts = np.bincount(flat, minlength=rows * period).reshape(rows, period).astype(float)
    total = x.sum()

    def pval(stat):
        obs, null = stat[0], stat[1:]
        tol = 1e-9 * max(1.0, abs(obs))
        return float((1 + np.sum(null >= obs - tol)) / (1 + len(null)))

    # anova: between-residue share of the total sum of squares
    safe = np.where(cnts > 0, cnts, 1.0)
    ssb = np.where(cnts > 0, sums ** 2 / safe, 0.0).sum(1) - total ** 2 / n
    sst = float(((x - x.mean()) ** 2).sum())
    eta2 = ssb / sst if sst > 0 else np.zeros_like(ssb)

    # coset scan: max standardised (rest - coset) contrast over aliasing cosets
    cands = coset_candidates(period)
    C = np.zeros((period, len(cands)))
    for j, (_, cs) in enumerate(cands):
        C[list(cs), j] = 1.0
    sC, nC = sums @ C, cnts @ C
    sR, nR = total - sC, n - nC
    ok = (nC > 0) & (nR > 0)
    with np.errstate(invalid='ignore', divide='ignore'):
        d = (sR / nR - sC / nC) / np.sqrt(1.0 / nC + 1.0 / nR)
    d = np.where(ok, d, -np.inf)
    scan = d.max(1)
    j_hat = int(np.argmax(d[0]))

    sd = float(np.sqrt(sst / n))
    z = scan / sd if sd > 0 else scan
    gap = float(sR[0, j_hat] / nR[0, j_hat] - sC[0, j_hat] / nC[0, j_hat])
    rm = np.full(period, np.nan)
    seen = cnts[0] > 0
    rm[seen] = sums[0, seen] / cnts[0, seen]
    out = {
        'n': n, 'n_blocks': int(block_idx.max()) + 1, 'period': int(period),
        'scheme': scheme, 'n_perm': int(n_perm), 'seed': seed,
        'adjusted': reference is not None, 'scale': scale,
        'residue_means': [None if np.isnan(v) else float(v) for v in rm],
        'anova': {'eta2': float(eta2[0]), 'p_value': pval(eta2),
                  'rel_dispersion': float(np.sqrt(max(ssb[0], 0.0) / n) / scale)},
        'coset_scan': {'stat': float(z[0]), 'p_value': pval(scan),
                       'g_hat': int(cands[j_hat][0]),
                       'trained_hat': list(cands[j_hat][1]),
                       'gap': gap, 'rel_gap': gap / scale},
        'contrast': None,
    }
    if tr_mask is not None:
        sT, nT = sums @ tr_mask, cnts @ tr_mask
        sU, nU = total - sT, n - nT
        okc = (nT > 0) & (nU > 0)
        if not okc[0]:
            raise ValueError('no issue time falls on a trained (or on an untrained) residue')
        with np.errstate(invalid='ignore', divide='ignore'):
            con = np.where(okc, sU / nU - sT / nT, -np.inf)
        out['contrast'] = {'stat': float(con[0]), 'p_value': pval(con),
                           'rel': float(con[0]) / scale,
                           'trained': [int(i) for i in np.flatnonzero(tr_mask)]}
    return out


MARGIN_TYPES = ('shift', 'ratio')


def control_calibrated_test(test_stats, control_stats, *, test_strata=None,
                            control_strata=None, n_perm: int = 9999, seed: int = 0,
                            margin: float | None = None, margin_type: str = 'shift') -> dict:
    """Is a model's phase dependence larger than that of coprime-stride controls?

    The second level of the detection test.  phase_stratified_test() is an
    exact test of "the loss does not depend on the issue phase", but every
    TRAINED model has some phase dependence (finite windows per phase,
    horizon x phase interactions), so with precise losses it also rejects
    for coprime strides (see artifacts/detection/phase_test_calibration.md).
    The aliasing null is relative: "this model is no more phase-dependent
    than the same family trained at a stride coprime with the period".

    test_stats / control_stats : one effect-size statistic per run, e.g.
        phase_stratified_test(...)['coset_scan']['rel_gap'] (black box),
        ['anova']['rel_dispersion'] (black box) or ['contrast']['rel']
        (needs the suspected trained set), for the suspect run(s) and for
        controls of the same family on the same data (other seeds, coprime
        strides).
    *_strata : optional stratum per run (e.g. origin x covariate setting).
        Runs are exchanged only within a stratum; strata without both a
        test and a control run are ignored.

    Statistic: sum over strata of mean(test) - mean(control).  Null: the
    test/control labels are exchangeable within strata (the suspect runs are
    draws from the same distribution as the controls), which is EXACT when
    the controls are independent retrainings that differ from the suspect
    run only in a coprime stride and the seed.  One-sided (larger = more
    phase-dependent).  Resolution: with one stratum of a test and m control
    runs, p >= 1/(m + 1) (a rank test), so m >= 19 is needed to reject at
    0.05 with a single suspect run; several strata multiply the resolution.

    Relevance margin.  Exact exchangeability is itself too strict on real
    data: two COPRIME strides (NN5 s5 vs s8) already differ systematically in
    how phase-dependent they are, and with seed-to-seed spread small that
    difference is "significant".  `margin` tests the relevance null
      shift : H0  E[test] <= E[control] + margin   (test values - margin)
      ratio : H0  E[test] <= margin * E[control]   (test values / margin;
              positive statistics only, e.g. rel_dispersion, rel_gap)
    by permuting the margin-adjusted values (exact at the boundary under a
    location / scale model, conservative inside H0).  control_effect_bound()
    inverts it into a one-sided lower confidence bound on the shift / ratio.
    """
    t = np.asarray(test_stats, dtype=float).ravel()
    c = np.asarray(control_stats, dtype=float).ravel()
    if len(t) < 1 or len(c) < 1:
        raise ValueError('need at least one test and one control statistic')
    if not (np.all(np.isfinite(t)) and np.all(np.isfinite(c))):
        raise ValueError('statistics must be finite')
    if isinstance(n_perm, bool) or not isinstance(n_perm, (int, np.integer)) or n_perm < 1:
        raise ValueError(f'n_perm must be a positive integer, got {n_perm!r}')
    if margin_type not in MARGIN_TYPES:
        raise ValueError(f'margin_type must be one of {MARGIN_TYPES}, got {margin_type!r}')
    t_raw = t
    if margin is not None:
        if margin_type == 'ratio':
            if margin <= 0 or np.any(t <= 0) or np.any(c <= 0):
                raise ValueError('ratio margin needs a positive margin and positive statistics')
            t = t / margin
        else:
            t = t - margin
    ts = np.zeros(len(t), int) if test_strata is None else np.asarray(test_strata)
    cs = np.zeros(len(c), int) if control_strata is None else np.asarray(control_strata)
    if ts.shape != t.shape or cs.shape != c.shape:
        raise ValueError('strata must have one label per statistic')
    vals = np.concatenate([t, c])
    is_t = np.concatenate([np.ones(len(t), bool), np.zeros(len(c), bool)])
    _, sidx = np.unique(np.concatenate([ts.astype(str), cs.astype(str)]), return_inverse=True)
    keep = np.zeros(len(vals), bool)
    for k in np.unique(sidx):
        m = sidx == k
        if is_t[m].any() and (~is_t[m]).any():
            keep |= m
    if not keep.any():
        raise ValueError('no stratum has both a test and a control run')
    vals, is_t, sidx = vals[keep], is_t[keep], sidx[keep]
    _, sidx = np.unique(sidx, return_inverse=True)
    ns = int(sidx.max()) + 1
    rng = np.random.default_rng(seed)
    order = np.argsort(sidx, kind='stable')
    keys = rng.random((n_perm, len(vals))) + 2.0 * sidx[order][None, :]
    lab = np.empty((n_perm, len(vals)), bool)
    lab[:, order] = is_t[order][np.argsort(keys, axis=1)]
    lab = np.vstack([is_t[None, :], lab])
    nt = np.bincount(sidx, weights=is_t, minlength=ns)
    nc = np.bincount(sidx, weights=~is_t, minlength=ns)
    tot = np.bincount(sidx, weights=vals, minlength=ns)
    S = np.zeros((len(vals), ns))
    S[np.arange(len(vals)), sidx] = 1.0
    st = (lab * vals[None, :]) @ S
    stat = (st / nt - (tot - st) / nc).sum(1)
    tol = 1e-9 * max(1.0, abs(stat[0]))
    p = float((1 + np.sum(stat[1:] >= stat[0] - tol)) / (1 + n_perm))
    return {'stat': float(stat[0]), 'p_value': p, 'n_test': int(is_t.sum()),
            'n_control': int((~is_t).sum()), 'n_strata': ns,
            'margin': margin, 'margin_type': margin_type,
            'control_mean': float(vals[~is_t].mean()),
            'control_sd': float(vals[~is_t].std(ddof=1)) if (~is_t).sum() > 1 else None,
            'test_mean': float(t_raw[keep[:len(t_raw)]].mean())}


def control_effect_bound(test_stats, control_stats, *, alpha: float = 0.05,
                         margin_type: str = 'ratio', test_strata=None, control_strata=None,
                         n_perm: int = 4999, seed: int = 0, grid=None) -> float | None:
    """One-sided (1 - alpha) lower confidence bound on the suspect/control effect.

    The largest margin on `grid` that control_calibrated_test still rejects at
    `alpha` (every smaller grid margin rejecting too).  margin_type='ratio':
    "the suspect is at least this many times as phase-dependent as the
    controls"; 'shift': "at least this much more".  None if even the smallest
    grid margin is not rejected.  Default grid: ratios 1 .. 1000 (log-spaced),
    shifts 0 .. 2 (relative-loss units).
    """
    if grid is None:
        grid = (np.exp(np.linspace(0.0, np.log(1000.0), 141)) if margin_type == 'ratio'
                else np.linspace(0.0, 2.0, 201))
    best = None
    for m in grid:
        r = control_calibrated_test(test_stats, control_stats, test_strata=test_strata,
                                    control_strata=control_strata, n_perm=n_perm, seed=seed,
                                    margin=float(m), margin_type=margin_type)
        if r['p_value'] > alpha:
            break
        best = float(m)
    return best
