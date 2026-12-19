"""
Shared training infrastructure for S4 and Mamba global models.

One neural network is trained across all 3,049 bottom-level series
using sliding windows of length SEQ_LEN (56 = 2 × horizon).  Series are
scaled per-series by their maximum training sales value.  Windows whose
entire forecast horizon is zero are discarded to avoid training on silent
periods for inactive items.
"""

import logging
import math
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from abc import abstractmethod
from .base import BaseModel
from ..losses import tweedie_nll
from ..device import setup_device, autocast_ctx, try_compile, forced_device
from .future_covariates import FutureCovariates, FUTURE_COV_DIM, get_builder

logger = logging.getLogger(__name__)

SEQ_LEN = 56   # lookback = 2 × horizon, matches N-BEATS input_size
STRIDE  = 7    # sample one window per week to bound dataset size

# train.sampling: where each series' training windows start (see
# SSMGlobalBase._window_starts).  'grid' is the historical behaviour.
SAMPLING_MODES = ('grid', 'random_offset', 'uniform')

# Full engineered-feature set (sales + 36 features = input_dim 37).
DEFAULT_FEATURE_COLS = (
    # calendar
    'wday', 'month', 'is_weekend', 'has_event', 'is_sporting', 'is_cultural',
    'is_national', 'is_religious', 'year', 'week_of_year', 'day_of_month', 'quarter',
    # SNAP
    'snap', 'snap_foods',
    # price
    'sell_price', 'price_max', 'price_min', 'price_norm', 'price_momentum',
    'price_changed', 'release',
    # lags
    'lag_28', 'lag_35', 'lag_42', 'lag_56', 'lag_91', 'lag_182',
    # rolling stats
    'rolling_mean_7', 'rolling_mean_14', 'rolling_mean_28', 'rolling_mean_56',
    'rolling_std_7', 'rolling_std_14', 'rolling_std_28', 'rolling_std_56',
    'rolling_trend',
)

# Lag / rolling-mean / rolling-std columns: normalised by series `scale`
# rather than z-scored, since they live on the same scale as `sales`.
SALES_SCALE_COLS = frozenset({
    'lag_28', 'lag_35', 'lag_42', 'lag_56', 'lag_91', 'lag_182',
    'rolling_mean_7', 'rolling_mean_14', 'rolling_mean_28', 'rolling_mean_56',
    'rolling_std_7', 'rolling_std_14', 'rolling_std_28', 'rolling_std_56',
})

# Feature subset for direct-multistep SSMs: excludes calendar/SNAP columns,
# which would otherwise leak the forecast date into the input window.
SSM_SAFE_FEATURE_COLS = (
    'lag_28', 'lag_35', 'lag_42', 'lag_56', 'lag_91', 'lag_182',
    'rolling_mean_7', 'rolling_mean_14', 'rolling_mean_28', 'rolling_mean_56',
    'rolling_std_7', 'rolling_std_14', 'rolling_std_28', 'rolling_std_56', 'rolling_trend',
    'sell_price', 'price_max', 'price_min', 'price_norm', 'price_momentum',
    'price_changed', 'release',
)


class DeviceBatches:
    """DataLoader(TensorDataset(*tensors), shuffle=True) with the tensors kept on `device`.

    Yields the same batches in the same order as the DataLoader it replaces:
    it consumes `generator` exactly as a DataLoader epoch does (one base-seed
    draw, then RandomSampler's permutations), which tests/test_device_batches.py
    checks over several epochs.  Only the assembly differs: the loader collates
    256 Python-level samples per step on the CPU, which on a rented GPU took
    longer than the training step itself (MLP on M5: 20 ms per batch on the
    A40 pod's shared vCPUs).
    """

    def __init__(self, tensors, batch_size: int, generator: torch.Generator, device):
        n = {len(t) for t in tensors}
        if len(n) != 1:
            raise ValueError(f'tensors differ in length: {sorted(n)}')
        self.n, self.batch_size, self.generator = n.pop(), batch_size, generator
        self.tensors = [t.to(device) for t in tensors]
        self.device = device

    def __len__(self) -> int:
        return math.ceil(self.n / self.batch_size)

    def __iter__(self):
        # DataLoader iterator: _base_seed = empty(int64).random_(generator)
        torch.empty((), dtype=torch.int64).random_(generator=self.generator)
        # RandomSampler, num_samples == n: one permutation, then a second one
        # drawn for the (empty) remainder once the first is used up.
        perm = torch.randperm(self.n, generator=self.generator).to(self.device)
        for a in range(0, self.n, self.batch_size):
            idx = perm[a:a + self.batch_size]
            yield [t[idx] for t in self.tensors]
        torch.randperm(self.n, generator=self.generator)


def set_seed(seed: int):
    """Seed Python, NumPy, and PyTorch (CPU + MPS/CUDA) for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # Skip the MPS generator when $M5_DEVICE forces another device, so a
    # CPU-only job never initialises the GPU.
    if torch.backends.mps.is_available() and forced_device() in (None, 'mps'):
        torch.mps.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ─────────────────────────────────────────────────────────────────────────────

class SSMGlobalBase(BaseModel):
    """
    Abstract base class for global SSM forecasting models.

    Subclasses implement only `_build_network()`, which returns an
    nn.Module that maps (B, SEQ_LEN, input_dim) → (B, horizon).
    """

    def __init__(self, config: dict):
        super().__init__(config)
        self.batch_size = 256
        self.epochs     = 30
        self.lr         = 1e-3
        self.net        = None
        self.scales_    = {}    # {series_id: float}
        self.history_   = None  # combined train+val, for predict()

        # Feature-augmented input mode ('raw' | 'features').
        self.input_mode    = 'raw'
        self.feature_cols  = []
        self.feat_mean_    = {}  # {col: float} global z-score stats
        self.feat_std_     = {}  # {col: float} global z-score stats
        self.feat_history_ = None  # combined train+val incl. feature cols

        # ── Loss configuration (default: MSE for backward compatibility) ───────
        loss_cfg = config.get('loss', {})
        self.loss_type  = loss_cfg.get('type', 'mse')
        self.tweedie_p  = float(loss_cfg.get('tweedie_p', 1.3))

        # ── Window stride ─────────────────────────────────────────────────────
        # STRIDE=7 emits one window per week, so every window's context ends on
        # the same weekday and the network encodes day-of-week positionally.
        # A stride coprime with 7 removes that shortcut — but only pair it with
        # future covariates, which give the model an explicit weekday signal to
        # use instead.  See PHASE0_FINDINGS.md.
        train_cfg = config.get('train', {})
        self.stride = int(train_cfg.get('stride', STRIDE))

        # ── Held-out validation (default off: preserves prior behaviour) ──────
        # Historically fit() built training windows from train+val, so windows
        # whose targets fall in the val period were trained on and the "val"
        # curve was partly in-sample.  With holdout_val on, training windows and
        # per-series scales use only rows strictly before the first val date;
        # predict() still uses train+val as context.
        self.holdout_val = bool(train_cfg.get('holdout_val', False))

        # ── Count-matched window subsampling (default off) ────────────────────
        # A coarser stride changes BOTH the weekday phases sampled (g =
        # gcd(stride, 7)) and the number of training windows.  max_windows
        # caps the built windows by uniform subsampling so cells can be
        # matched on window count and the two effects separated.  None = off,
        # and then nothing below draws any random numbers.
        mw = train_cfg.get('max_windows', None)
        self.max_windows = int(mw) if mw is not None else None
        self.n_windows_total_: int | None = None  # windows built, before the cap
        self.n_windows_: int | None = None        # windows actually trained on

        # ── Training-window sampling (remedy comparison; default 'grid') ──────
        # grid          : starts 0, s, 2s, ... for every series (historical,
        #                 bit-identical; all series share one phase set).
        # random_offset : the same grid shifted by a per-series offset drawn
        #                 once from [0, s), so phases differ ACROSS series
        #                 while each series still sees only P/g of them.
        # uniform       : starts drawn uniformly without replacement from all
        #                 valid positions (GluonTS-style), as many per series
        #                 as grid would build, so the window budget matches.
        # Draws come from a numpy Generator seeded from torch.initial_seed()
        # (see _sampling_rng); 'grid' draws nothing.  The zero-target filter
        # applies after the starts are chosen, in every mode.
        self.sampling = str(train_cfg.get('sampling', 'grid') or 'grid')
        if self.sampling not in SAMPLING_MODES:
            raise ValueError(f'train.sampling must be one of {SAMPLING_MODES}, '
                             f'got {self.sampling!r}')

        # ── Grid anchor (phase-aligned control; default 'start') ─────────────
        # start : grid starts 0, s, 2s, ...  (historical, bit-identical).
        # end   : the grid is anchored on the LAST valid start (Darts-style),
        #         starts (n_valid-1) mod s, ..., n_valid-1.  The last training
        #         context then ends 2H steps before the forecast context
        #         (H for the val window, H for the target), so with 2H = 0
        #         mod s the test forecast is on a trained phase (delta = 0):
        #         the aligned control for Prop. 1 / Cor. 1.  Grid sampling only.
        self.grid_anchor = str(train_cfg.get('grid_anchor', 'start') or 'start')
        if self.grid_anchor not in ('start', 'end'):
            raise ValueError(f"train.grid_anchor must be 'start' or 'end', "
                             f'got {self.grid_anchor!r}')
        if self.grid_anchor == 'end' and self.sampling != 'grid':
            raise ValueError("train.grid_anchor='end' needs train.sampling='grid'")

        # ── Early stopping on val loss (default off) ──────────────────────────
        # Stage-1 only (ignored when _train_loop runs extra fine-tuning epochs).
        # Restores the best-val weights at the end.  Only meaningful together
        # with holdout_val, which fit() enforces.
        es_cfg = train_cfg.get('early_stopping', {}) or {}
        self.early_stop_enabled  = bool(es_cfg.get('enabled', False))
        self.early_stop_patience = int(es_cfg.get('patience', 2))
        self.val_curve_: list[float] = []   # per-epoch val loss, last _train_loop
        self.best_epoch_: int | None = None  # 1-based argmin of val_curve_

        # ── Known-future covariates (default off) ─────────────────────────────
        fc_cfg = config.get('future_covariates', {})
        self.future_cov_enabled = bool(fc_cfg.get('enabled', False))
        self.future_cov_ = None      # builder instance, built in fit()
        # Which calendar to build: 'm5_daily' (default; M5 daily, 15 dims),
        # 'hourly' (hour-of-day + day-of-week, 31 dims), 'daily' (day-of-week
        # + month from the date alone, 9 dims) or 'weekday' (day-of-week only,
        # 7 dims).  The class also fixes
        # the forecast-step spacing predict() lays the horizon out with.
        self.future_cov_builder = fc_cfg.get('builder', None) or 'm5_daily'
        self.future_cov_cls = get_builder(self.future_cov_builder)
        # Width of one covariate row.  Networks size their covariate head from
        # this attribute, not the module constant, so a builder with a
        # different layout (e.g. hourly calendars) can set it and plug in.
        self.future_cov_dim = self.future_cov_cls.dim

        # ── Phase-aligned inference (default off: preserves prior behaviour) ──
        # Training windows are generated at a fixed STRIDE, so every window's
        # context ends at the same residue mod STRIDE.  With no calendar input
        # the network encodes day-of-week *positionally*, so an inference
        # context ending at a different residue rotates the whole weekly
        # pattern.  When enabled, the context is trimmed to the training
        # residue; the horizon shrinks by that trim (see predict()).
        infer_cfg = config.get('inference', {})
        self.phase_aligned_predict = bool(infer_cfg.get('phase_aligned', False))

        # ── Conditioning (all disabled by default) ────────────────────────────
        cond_cfg = config.get('conditioning', {})
        self.cond_per_series = bool(cond_cfg.get('per_series_affine', False))
        self.cond_embedding  = bool(cond_cfg.get('embedding_bias',    False))
        self.cond_film       = bool(cond_cfg.get('film_selectivity',  False))
        self.cond_hier_film  = bool(cond_cfg.get('hier_film',         False))
        self.cond_emb_dim    = int(cond_cfg.get('emb_dim', 16))
        # series_embedding: a learned per-series vector fed to the MLP / LSTM
        # input (DeepAR-style item identity; review of 19 Dec, concern 4).
        # Uses the same series index as the Mamba conditioning above.
        self.cond_series_emb = bool(cond_cfg.get('series_embedding', False))
        self.conditioning_enabled = (
            self.cond_per_series or self.cond_embedding or self.cond_film
            or self.cond_series_emb
        )
        # Built during fit() when conditioning_enabled
        self.series_id_to_idx:   dict = {}
        self.item_to_idx:        dict = {}
        self.dept_to_idx:        dict = {}
        self.cat_to_idx:         dict = {}
        self.store_to_idx:       dict = {}
        self.state_to_idx:       dict = {}
        self.series_to_cat_idxs: dict = {}  # series_pos → (item_idx, dept_idx, cat_idx, store_idx, state_idx)

        # ── Device / mixed-precision / compile (Phase 0 MPS integration) ──────
        train_cfg = config.get('train', {})
        self.autocast_enabled = bool(train_cfg.get('autocast', False))
        self.compile_enabled  = bool(train_cfg.get('compile', False))
        self.device = setup_device()
        logger.info(f"{self.__class__.__name__} using device: {self.device}")

    # ── abstract ──────────────────────────────────────────────────────────────
    @abstractmethod
    def _build_network(self) -> nn.Module:
        ...

    @property
    def input_dim(self) -> int:
        """Number of features per timestep: 1 (sales) + n extra features."""
        if self.input_mode == 'features':
            return 1 + len(self.feature_cols)
        return 1

    # ── data helpers ──────────────────────────────────────────────────────────
    @staticmethod
    def _make_sequences(values: np.ndarray, horizon: int,
                        stride: int = STRIDE, starts=None) -> tuple:
        """
        Slide a window of SEQ_LEN over *values* and collect (x, y) pairs.
        Windows whose y is entirely zero are skipped (inactive items).
        `starts` overrides the stride grid with explicit window starts.
        """
        xs, ys, idxs = [], [], []
        if starts is None:
            starts = range(0, len(values) - SEQ_LEN - horizon + 1, stride)
        for i in starts:
            y = values[i + SEQ_LEN: i + SEQ_LEN + horizon]
            if y.sum() > 0:
                xs.append(values[i: i + SEQ_LEN])
                ys.append(y)
                idxs.append(i)
        # idxs are the accepted window starts — needed to line future
        # covariates up with each window's target days, since the y.sum()>0
        # filter makes them non-contiguous.
        return xs, ys, idxs

    def _build_feat_matrix(self, grp_sorted: pd.DataFrame, scale: float) -> np.ndarray:
        """
        Build a (n_days, input_dim) feature matrix for one series.

        Column 0      : sales / scale
        Columns 1..k  : lag/rolling columns / scale
        Columns k..n  : all other feature columns z-scored by global stats
        """
        n_days = len(grp_sorted)
        mat = np.zeros((n_days, 1 + len(self.feature_cols)), dtype=np.float32)
        mat[:, 0] = grp_sorted['sales'].values.astype(np.float32) / scale

        for j, col in enumerate(self.feature_cols, start=1):
            if col not in grp_sorted.columns:
                continue
            vals = grp_sorted[col].values.astype(np.float32)
            if col in SALES_SCALE_COLS:
                vals = vals / max(scale, 1e-8)
            else:
                mean = self.feat_mean_.get(col, 0.0)
                std = self.feat_std_.get(col, 1.0)
                vals = (vals - mean) / max(abs(std), 1e-8)
            mat[:, j] = np.nan_to_num(vals, nan=0.0)

        return mat

    @staticmethod
    def _sampling_rng() -> np.random.Generator:
        """Generator for train.sampling draws, seeded from the run seed.

        torch.initial_seed() is what set_seed() set, so the draw is
        deterministic per seed.  The extra key word keeps this stream apart
        from _subsample_windows' (seeded from the same torch seed).
        """
        return np.random.default_rng([torch.initial_seed(), 0x5A4D])

    def _window_starts(self, n_days: int, rng: np.random.Generator | None):
        """Candidate window starts for one series of n_days rows.

        Valid starts are 0 .. n_valid-1 with n_valid = n_days - SEQ_LEN -
        horizon + 1.  grid -> range(0, n_valid, stride); random_offset ->
        range(o, n_valid, stride), o ~ U{0..stride-1} drawn once for this
        series (count within 1 of grid's); uniform -> len(grid) starts drawn
        without replacement from 0..n_valid-1, sorted.
        """
        n_valid = n_days - SEQ_LEN - self.horizon + 1
        first = (n_valid - 1) % self.stride if (self.grid_anchor == 'end' and n_valid > 0) else 0
        grid = range(first, max(n_valid, 0), self.stride)
        if self.sampling == 'grid' or n_valid <= 0:
            return grid
        if self.sampling == 'random_offset':
            off = int(rng.integers(self.stride))
            return range(off, n_valid, self.stride)
        # uniform
        return np.sort(rng.choice(n_valid, size=len(grid), replace=False)).tolist()

    def _build_train_tensors(
        self, combined: pd.DataFrame
    ) -> tuple:
        """Build (X, Y [, series_idx]) tensors from a combined train+val DataFrame.

        Returns a 3-tuple when conditioning_enabled, else a 2-tuple.
        series_idx is a LongTensor of shape (N,) mapping each window to its series.
        Window starts follow train.sampling (see _window_starts).
        """
        all_x, all_y = [], []
        all_idx: list[int] = []  # populated only when conditioning_enabled
        all_fc: list = []        # populated only when future_cov_enabled
        rng = None if self.sampling == 'grid' else self._sampling_rng()
        n_cand = 0               # candidate starts, before the zero-target filter
        for uid, grp in combined.groupby('id'):
            grp_s = grp.sort_values('date')
            vals  = grp_s['sales'].values.astype(np.float32)
            scale = self.scales_[uid]
            sidx  = self.series_id_to_idx.get(uid, 0)

            # Calendar rows for this series' own date grid; window w's target
            # days are cov_s[w + SEQ_LEN : w + SEQ_LEN + horizon].
            cov_s = (self.future_cov_.rows_for(grp_s['date'].values)
                     if self.future_cov_enabled else None)

            starts = self._window_starts(len(vals), rng)
            n_cand += len(starts)
            if self.input_mode == 'raw':
                xs, ys, widx = self._make_sequences(
                    vals / scale, self.horizon, stride=self.stride, starts=starts
                )
                all_x.extend(xs)
                all_y.extend(ys)
                if self.conditioning_enabled:
                    all_idx.extend([sidx] * len(xs))
                if cov_s is not None:
                    all_fc.extend(cov_s[w + SEQ_LEN: w + SEQ_LEN + self.horizon]
                                  for w in widx)
                continue

            feat_mat = self._build_feat_matrix(grp_s, scale)
            for i in starts:
                y_raw = vals[i + SEQ_LEN: i + SEQ_LEN + self.horizon]
                if y_raw.sum() > 0:
                    all_x.append(feat_mat[i: i + SEQ_LEN])
                    all_y.append(y_raw / scale)
                    if self.conditioning_enabled:
                        all_idx.append(sidx)
                    if cov_s is not None:
                        all_fc.append(cov_s[i + SEQ_LEN: i + SEQ_LEN + self.horizon])

        if not all_x:
            raise RuntimeError("No training windows — check data columns / split.")
        logger.info(f'  sampling={self.sampling} stride={self.stride}: '
                    f'{n_cand:,} candidate windows, {len(all_x):,} after the '
                    'zero-target filter')

        all_x, all_y, all_idx, all_fc = self._subsample_windows(
            all_x, all_y, all_idx, all_fc)

        X_arr = np.array(all_x, dtype=np.float32)
        if self.input_mode == 'raw':
            X = torch.tensor(X_arr).unsqueeze(-1)  # (N, L, 1)
        else:
            X = torch.tensor(X_arr)                # (N, L, input_dim)
        Y = torch.tensor(np.array(all_y, dtype=np.float32))  # (N, horizon)
        logger.info(
            f"  {len(X):,} windows from {combined['id'].nunique()} series "
            f"[input_dim={self.input_dim}, mode={self.input_mode}]"
        )
        FC = (torch.tensor(np.array(all_fc, dtype=np.float32))
              if self.future_cov_enabled else None)
        sidx_t = (torch.tensor(all_idx, dtype=torch.long)
                  if self.conditioning_enabled else None)
        return X, Y, sidx_t, FC

    def _subsample_windows(self, all_x: list, all_y: list, all_idx: list, all_fc: list):
        """Apply train.max_windows: keep a uniform random subset of windows.

        The same index set is applied to x, y and the (optional) series_idx
        and future-covariate lists, so they stay aligned.  The draw uses a
        numpy Generator seeded from torch.initial_seed(), i.e. from the run
        seed, so it is deterministic per seed and touches no global RNG
        stream.  Kept indices are sorted, preserving the original order.
        """
        n = len(all_x)
        self.n_windows_total_ = n
        cap = self.max_windows
        if cap is None or n <= cap:
            if cap is not None:
                logger.warning(f'  max_windows={cap:,} >= {n:,} built windows; '
                               'nothing subsampled')
            self.n_windows_ = n
            return all_x, all_y, all_idx, all_fc
        if cap <= 0:
            raise ValueError(f'train.max_windows must be positive, got {cap}')
        rng = np.random.default_rng(torch.initial_seed())
        keep = np.sort(rng.choice(n, size=cap, replace=False))
        pick = lambda seq: [seq[i] for i in keep] if seq else seq
        self.n_windows_ = cap
        logger.info(f'  max_windows: subsampled {n:,} -> {cap:,} windows '
                    f'({100 * cap / n:.1f}%)')
        return pick(all_x), pick(all_y), pick(all_idx), pick(all_fc)

    def _build_val_tensors(self, combined: pd.DataFrame, val_df: pd.DataFrame):
        """One held-out window per series: context = train tail, target = val period.

        The val period is only `horizon` days long, too short to slide a
        SEQ_LEN window over, so this is the single window the split actually
        supports — exactly the quantity predict() is later judged on.
        """
        if val_df is None or val_df.empty:
            return None, None
        val_dates = pd.to_datetime(val_df['date'])
        first_val = val_dates.min()

        hist = combined[combined['date'] < first_val]
        tgt = val_df.copy()
        tgt['date'] = pd.to_datetime(tgt['date'])

        xs, ys = [], []
        self._val_ids_ = []   # row order of X/Y, for _build_val_extras()
        tgt_by_id = {k: v for k, v in tgt.groupby('id')}
        for uid, grp in hist.groupby('id'):
            t = tgt_by_id.get(uid)
            if t is None:
                continue
            self._val_ids_.append(uid)
            scale = self.scales_.get(uid, 1.0)
            grp_s = grp.sort_values('date')
            y = t.sort_values('date')['sales'].values.astype(np.float32)
            if len(y) < self.horizon:
                y = np.concatenate([y, np.zeros(self.horizon - len(y), dtype=np.float32)])

            # The context must have the SAME input_dim the network was built
            # with. Building raw 1-dim context here while the network expects
            # 23 feature dims crashes only when a feature-mode model trains
            # from scratch — which cached weights had been hiding.
            if self.input_mode == 'features':
                fm = self._build_feat_matrix(grp_s, scale)
                if len(fm) < SEQ_LEN:
                    pad = np.zeros((SEQ_LEN - len(fm), fm.shape[1]), dtype=np.float32)
                    fm = np.concatenate([pad, fm], axis=0)
                xs.append(fm[-SEQ_LEN:])
            else:
                h = grp_s['sales'].values.astype(np.float32)
                if len(h) < SEQ_LEN:
                    h = np.concatenate([np.zeros(SEQ_LEN - len(h), dtype=np.float32), h])
                xs.append((h[-SEQ_LEN:] / max(scale, 1e-8))[:, None])
            ys.append(y[:self.horizon] / max(scale, 1e-8))
        if not xs:
            return None, None
        X = torch.tensor(np.array(xs, dtype=np.float32))     # (N, SEQ_LEN, input_dim)
        Y = torch.tensor(np.array(ys, dtype=np.float32))
        return X, Y

    def _build_val_extras(self, val_df: pd.DataFrame):
        """series_idx and future covariates for the rows _build_val_tensors made.

        The val forward pass must see the same side inputs as training. Without
        them a covariate model is scored with its covariate path switched off
        (the only channel carrying day-of-week once stride is coprime with 7),
        so its val curve says nothing about the model actually being trained.
        """
        ids = getattr(self, '_val_ids_', [])
        if not ids:
            return None, None
        sidx = None
        if self.conditioning_enabled:
            sidx = torch.tensor([self.series_id_to_idx.get(u, 0) for u in ids],
                                dtype=torch.long)
        fc = None
        if self.future_cov_enabled:
            dates = np.sort(pd.to_datetime(val_df['date']).unique())[:self.horizon]
            if len(dates) < self.horizon:
                raise ValueError(
                    f'val period has {len(dates)} dates, need {self.horizon} '
                    'to build future covariates for the val window')
            rows = self.future_cov_.rows_for(dates)            # (horizon, FC_DIM)
            fc = torch.tensor(np.broadcast_to(
                rows, (len(ids),) + rows.shape).copy(), dtype=torch.float32)
        return sidx, fc

    # ── fit ───────────────────────────────────────────────────────────────────
    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame = None, **kwargs):
        """
        Parameters
        ----------
        train_df : DataFrame with at least 'id', 'date', 'sales'.
                   If input_mode='features', must also have feature columns.
        val_df   : same schema; concatenated with train so predict() covers the
                   test period.
        **kwargs : forwarded to subclasses (e.g. S_matrix for reconciliation).
        """
        needed = ['id', 'date', 'sales']
        if self.input_mode == 'features':
            present = [c for c in self.feature_cols if c in train_df.columns]
            if not present:
                logger.warning(
                    "input_mode='features' but no feature columns found in "
                    "train_df — falling back to raw mode."
                )
                self.input_mode = 'raw'
            else:
                if len(present) < len(self.feature_cols):
                    missing = set(self.feature_cols) - set(present)
                    logger.warning(f"Feature columns missing from train_df: {missing}")
                self.feature_cols = present
                needed = needed + present

        if self.future_cov_enabled and self.input_mode == 'features':
            # predict() anchors the covariate block on the raw-mode context's
            # last date; the feature-mode context is assembled differently
            # (it splices test rows in), so the anchor would be wrong.
            raise NotImplementedError(
                'future_covariates is currently supported for input_mode="raw" only'
            )
        if self.future_cov_enabled:
            src = self.future_cov_cls.source_cols
            missing = [c for c in src if c not in train_df.columns]
            if missing:
                raise ValueError(
                    f'future_covariates.enabled=true but train_df lacks {missing}. '
                    'Pass the engineered feature frame, not a bare id/date/sales frame.'
                )
            needed = needed + [c for c in src if c not in needed]

        dfs = [train_df[needed]]
        if val_df is not None:
            dfs.append(val_df[needed])
        combined = pd.concat(dfs).sort_values(['id', 'date'])
        combined['date'] = pd.to_datetime(combined['date'])

        if self.future_cov_enabled:
            self.future_cov_ = self.future_cov_cls(combined)
            width = self.future_cov_.M.shape[1]
            if width != self.future_cov_dim:
                raise ValueError(
                    f'covariate builder produces {width}-dim rows but '
                    f'future_cov_dim={self.future_cov_dim}; set the attribute '
                    'to match the builder')
            logger.info(f'Future covariates: {width} dims over '
                        f'{len(self.future_cov_)} dates')

        # Rows the network may be trained on.  Default: train+val (historical
        # behaviour).  holdout_val: strictly before the first val date.
        has_val = val_df is not None and not val_df.empty
        if self.early_stop_enabled and not (self.holdout_val and has_val):
            raise ValueError(
                'train.early_stopping requires train.holdout_val: true and a '
                'non-empty val_df; otherwise it would stop on in-sample loss')
        if self.holdout_val and has_val:
            first_val = pd.to_datetime(val_df['date']).min()
            fit_rows = combined[combined['date'] < first_val]
            logger.info(f'holdout_val: training windows end before {first_val.date()}')
        else:
            fit_rows = combined

        self.history_ = combined[['id', 'date', 'sales']].copy()
        self.scales_  = fit_rows.groupby('id')['sales'].max().clip(lower=1).to_dict()

        if self.input_mode == 'features':
            self.feat_history_ = combined.copy()
            train_only  = train_df[needed]
            global_cols = [c for c in self.feature_cols if c not in SALES_SCALE_COLS]
            self.feat_mean_ = train_only[global_cols].mean().to_dict()
            self.feat_std_  = train_only[global_cols].std().fillna(1.0).replace(0.0, 1.0).to_dict()
            logger.info(
                f"Feature mode: {len(self.feature_cols)} feature cols, "
                f"input_dim={self.input_dim}"
            )

        # Build series conditioning maps (no-op when conditioning_enabled=False)
        if self.conditioning_enabled:
            from .conditioning import build_conditioning_maps
            series_ids = list(combined['id'].unique())
            self.series_id_to_idx = {sid: i for i, sid in enumerate(series_ids)}
            maps = build_conditioning_maps(series_ids)
            self.item_to_idx        = maps['item_to_idx']
            self.dept_to_idx        = maps['dept_to_idx']
            self.cat_to_idx         = maps['cat_to_idx']
            self.store_to_idx       = maps['store_to_idx']
            self.state_to_idx       = maps['state_to_idx']
            self.series_to_cat_idxs = maps['series_to_cat_idxs']

        X, Y, sidx, FC = self._build_train_tensors(fit_rows)
        Xv, Yv = self._build_val_tensors(combined, val_df)
        val_data = None
        if Xv is not None:
            sidx_v, fc_v = self._build_val_extras(val_df)
            val_data = (Xv, Yv, sidx_v, fc_v)
            kind = 'held-out' if self.holdout_val else 'NOT held-out (in training windows)'
            logger.info(f'  Validation: {Xv.shape[0]:,} windows, {kind}')
        self._train_loop(X, Y, series_idx=sidx, future_cov=FC, val_data=val_data)

    def _stage1_loss(self, pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """MSE (default) or Tweedie NLL depending on self.loss_type."""
        if self.loss_type == 'tweedie':
            return tweedie_nll(pred, y, p=self.tweedie_p)
        return F.mse_loss(pred, y)

    def warm_start_from_mse_checkpoint(
        self, checkpoint_path: str, calib_X: torch.Tensor
    ) -> None:
        """
        Load an MSE-trained checkpoint and calibrate the head bias for Tweedie.

        The MSE model's head outputs z_mse ≈ μ_norm (nonneg linear values).
        Tweedie expects z_tw = log(μ_norm).  A first-order correction adds
        mean(log(z_mse.clamp(1e-5)) - z_mse) to the head bias, so that on the
        calibration batch exp(head_new(x)) ≈ head_old(x).

        Call this method BEFORE fit() when loss_type='tweedie' and a prior MSE
        checkpoint exists.  fit() will then continue from the corrected head.
        """
        state = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        if self.net is None:
            self.net = self._build_network().to(self.device)
        self.net.load_state_dict(state['state_dict'])
        self.scales_ = state.get('scales_', self.scales_)
        self.net.eval()
        with torch.no_grad():
            z_mse = self.net(calib_X.to(self.device))
            correction = (torch.log(z_mse.clamp(min=1e-5)) - z_mse).mean().item()
        self.net.head.bias.data += correction
        logger.info(
            f'Warm-start: loaded {checkpoint_path}; '
            f'head bias corrected by {correction:+.4f} for Tweedie'
        )

    def _train_loop(
        self,
        X: torch.Tensor,
        Y: torch.Tensor,
        extra_epochs: int = 0,
        extra_loss_fn=None,
        series_idx: torch.Tensor | None = None,
        future_cov: torch.Tensor | None = None,
        val_data: tuple | None = None,
    ):
        """
        Core training loop.  Called from fit() and (optionally) a reconciliation
        fine-tuning stage via extra_epochs / extra_loss_fn.

        series_idx : (N,) LongTensor mapping each window to its series, required
                     when any conditioning is enabled.  None → conditioning skipped.
        """
        generator = torch.Generator()
        generator.manual_seed(torch.initial_seed() % 2**32)

        # X and Y are always present; series_idx and future_cov are optional and
        # independent, so assemble positionally and record what was included
        # rather than branching over every combination.
        tensors = [X, Y]
        has_sidx = series_idx is not None
        has_fcov = future_cov is not None
        if has_sidx:
            tensors.append(series_idx)
        if has_fcov:
            tensors.append(future_cov)
        # CUDA only, so every Mac (MPS) result keeps its original code path; the
        # batches are the same either way (see DeviceBatches).
        if self.device.type == 'cuda':
            loader = DeviceBatches(tensors, self.batch_size, generator, self.device)
        else:
            loader = DataLoader(
                TensorDataset(*tensors), batch_size=self.batch_size,
                shuffle=True, drop_last=False, generator=generator,
            )

        if self.net is None:
            self.net = self._build_network().to(self.device)
            # Probe with a real batch so a failing backend falls back here
            # rather than crashing the first training step (compile is lazy).
            _probe = X[:min(4, X.shape[0])].to(self.device) if len(X) else None
            self.net = try_compile(self.net, enabled=self.compile_enabled,
                                   probe_input=_probe)

        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        total_epochs = self.epochs + extra_epochs
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_epochs)

        # Early stopping applies to plain Stage-1 runs only: a fine-tuning call
        # (extra_epochs > 0) optimises a different objective from epoch
        # self.epochs on, so the Stage-1 val loss is not its stopping signal.
        es_active = (self.early_stop_enabled and val_data is not None
                     and extra_epochs == 0)
        best_val, best_state, bad_epochs = math.inf, None, 0
        self.val_curve_, self.best_epoch_ = [], None

        self.net.train()
        for epoch in range(total_epochs):
            epoch_loss = 0.0
            for batch in loader:
                bx = batch[0].to(self.device)
                by = batch[1].to(self.device)
                k = 2
                kw = {}
                if has_sidx:
                    kw['series_idx'] = batch[k].to(self.device); k += 1
                if has_fcov:
                    kw['future_cov'] = batch[k].to(self.device); k += 1
                opt.zero_grad()
                with autocast_ctx(self.device, enabled=self.autocast_enabled):
                    # kwargs are omitted entirely when unused, so networks that
                    # do not accept them (e.g. S4) are unaffected.
                    pred = self.net(bx, **kw)
                    loss = self._stage1_loss(pred, by)
                if extra_loss_fn is not None and epoch >= self.epochs:
                    loss = loss + extra_loss_fn()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=1.0)
                opt.step()
                epoch_loss += loss.item()
            scheduler.step()

            # Held-out loss, purely for observability: eval mode, no_grad, and
            # the model has no stochastic layers, so this consumes no RNG and
            # leaves training bit-identical to a run without it.  Without it
            # there is no way to tell convergence from overfitting.
            val_msg = ''
            stop = False
            if val_data is not None:
                # Accept the legacy (X, Y) pair as well as (X, Y, sidx, fc).
                Xv, Yv, sidx_v, fc_v = (tuple(val_data) + (None, None))[:4]
                self.net.eval()
                with torch.no_grad():
                    vl, nb = 0.0, 0
                    for i in range(0, Xv.shape[0], self.batch_size):
                        bx = Xv[i:i + self.batch_size].to(self.device)
                        by = Yv[i:i + self.batch_size].to(self.device)
                        # Same side inputs as training, passed only when present
                        # so networks without these kwargs (S4) are unaffected.
                        vkw = {}
                        if has_sidx and sidx_v is not None:
                            vkw['series_idx'] = sidx_v[i:i + self.batch_size].to(self.device)
                        if has_fcov and fc_v is not None:
                            vkw['future_cov'] = fc_v[i:i + self.batch_size].to(self.device)
                        vl += float(self._stage1_loss(self.net(bx, **vkw), by))
                        nb += 1
                self.net.train()
                v = vl / max(nb, 1)
                self.val_curve_.append(v)
                val_msg = f" | val={v:.5f}"

                if es_active:
                    if v < best_val:
                        best_val, bad_epochs = v, 0
                        best_state = {k: t.detach().to('cpu', copy=True)
                                      for k, t in self.net.state_dict().items()}
                    else:
                        bad_epochs += 1
                        stop = bad_epochs >= self.early_stop_patience

            logger.info(
                f"  Epoch {epoch+1}/{total_epochs} "
                f"| loss={epoch_loss/len(loader):.5f} [{self.loss_type}]{val_msg}"
            )
            if stop:
                logger.info(f"  Early stopping: no val improvement for "
                            f"{self.early_stop_patience} epochs")
                break

        if self.val_curve_:
            self.best_epoch_ = int(np.argmin(self.val_curve_)) + 1
            logger.info(f"  Best val {min(self.val_curve_):.5f} at epoch {self.best_epoch_}")
        if es_active and best_state is not None:
            self.net.load_state_dict(best_state)
            logger.info(f"  Restored best-val weights (epoch {self.best_epoch_})")

        logger.info(f"{self.__class__.__name__} training complete.")

    # ── predict ───────────────────────────────────────────────────────────────
    def predict(self, test_df: pd.DataFrame) -> pd.DataFrame:
        if self.net is None:
            raise RuntimeError("Call fit() before predict().")

        test_df = test_df.copy()
        test_df['date'] = pd.to_datetime(test_df['date'])
        series_ids = test_df['id'].unique()

        # The covariate table is built in fit() from train+val, so it does not
        # cover the forecast horizon.  Fold the horizon's calendar in here —
        # it is deterministic and known in advance, so this is not leakage.
        if self.future_cov_enabled and self.future_cov_ is not None:
            src = self.future_cov_cls.source_cols
            have = [c for c in src if c in test_df.columns]
            if len(have) == len(src):
                self.future_cov_ = self.future_cov_.extend(test_df)
            else:
                logger.warning(
                    'future covariates enabled but test_df lacks '
                    f'{sorted(set(src) - set(have))}; '
                    'horizon calendar cannot be resolved'
                )

        self.net.eval()
        rows = []
        # Row positions per series, looked up once: a boolean scan of the whole
        # history for each of ~3,000 series dominated prediction time.
        hist_rows = (self.history_.groupby('id', observed=True).indices
                     if self.input_mode == 'raw' else {})
        test_rows = test_df.groupby('id', observed=True).indices
        no_rows = np.empty(0, dtype=np.intp)
        for uid in series_ids:
            scale = self.scales_.get(uid, 1.0)
            # How many leading horizon slots are consumed by the phase trim.
            # 0 unless phase_aligned_predict is on (raw mode only).
            slot_offset = 0

            last_ctx_date = None
            if self.input_mode == 'raw':
                _h = (self.history_.iloc[hist_rows.get(uid, no_rows)]
                      .sort_values('date'))
                hist = _h['sales'].values.astype(np.float32)
                hist_dates = _h['date'].values
                if self.phase_aligned_predict:
                    # Drop trailing days so the context ends at the same residue
                    # mod STRIDE that every training window ended at.  Computed
                    # from the TRUE history length, before any zero-padding —
                    # padding does not move the context's end date, so a short
                    # series has the same phase as a long one.
                    slot_offset = (len(hist) - SEQ_LEN) % self.stride
                    if slot_offset:
                        hist = hist[:len(hist) - slot_offset]
                        hist_dates = hist_dates[:len(hist_dates) - slot_offset]
                if len(hist_dates):
                    last_ctx_date = pd.Timestamp(hist_dates[-1])
                if len(hist) < SEQ_LEN:
                    hist = np.concatenate([np.zeros(SEQ_LEN - len(hist), dtype=np.float32), hist])
                ctx = (hist[-SEQ_LEN:] / scale).reshape(1, SEQ_LEN, 1)
            else:
                grp_hist = (
                    self.feat_history_[self.feat_history_['id'] == uid]
                    .sort_values('date')
                )
                grp_test = test_df[test_df['id'] == uid].sort_values('date').copy()
                feat_cols_in_test = [c for c in self.feature_cols if c in grp_test.columns]

                if (
                    not grp_test.empty
                    and 'lag_28' in grp_test.columns
                    and len(feat_cols_in_test) == len(self.feature_cols)
                ):
                    # Test rows carry no 'sales' (the target); use lag_28 — the
                    # actual sales value 28 days prior — as a known proxy so
                    # _build_feat_matrix has a sensible column-0 input.
                    grp_test['sales'] = grp_test['lag_28'].fillna(0.0)
                    n_hist_needed = SEQ_LEN - len(grp_test)
                    grp_ctx = pd.concat(
                        [grp_hist.tail(max(n_hist_needed, 0)), grp_test],
                        ignore_index=True,
                    )
                else:
                    grp_ctx = grp_hist

                feat_mat = self._build_feat_matrix(grp_ctx, scale)
                if len(feat_mat) < SEQ_LEN:
                    pad = np.zeros((SEQ_LEN - len(feat_mat), feat_mat.shape[1]), dtype=np.float32)
                    feat_mat = np.concatenate([pad, feat_mat], axis=0)
                ctx = feat_mat[-SEQ_LEN:].reshape(1, SEQ_LEN, -1)

            xt = torch.tensor(ctx).to(self.device)

            # Slot j predicts (context_end + 1 + j) steps, so the covariate block
            # is anchored on the context's own last date — which the phase trim
            # may have moved back — not on the first test date.  One step is a
            # day for the M5 builder and an hour for the hourly one.
            fut_t = None
            if self.future_cov_enabled and self.future_cov_ is not None:
                if last_ctx_date is None:
                    logger.warning(
                        'future covariates enabled but no context dates for '
                        f'{uid}; predicting without them'
                    )
                else:
                    fut_dates = pd.date_range(
                        last_ctx_date + self.future_cov_cls.step,
                        periods=self.horizon, freq=self.future_cov_cls.freq,
                    )
                    fut = self.future_cov_.rows_for(fut_dates.values)
                    fut_t = torch.tensor(
                        fut.reshape(1, self.horizon, -1)
                    ).to(self.device)

            with torch.no_grad():
                kw = {}
                if self.conditioning_enabled and uid in self.series_id_to_idx:
                    kw['series_idx'] = torch.tensor(
                        [self.series_id_to_idx[uid]], dtype=torch.long, device=self.device
                    )
                if fut_t is not None:
                    kw['future_cov'] = fut_t
                pred_scaled = self.net(xt, **kw).cpu().numpy().flatten()

            if self.loss_type == 'tweedie':
                forecast = np.exp(np.clip(pred_scaled, -30.0, 15.0)) * scale
            else:
                forecast = np.clip(pred_scaled * scale, 0.0, None)
            dates = sorted(test_df['date'].iloc[test_rows[uid]].unique())
            # Slot j predicts the day at (context_end + j).  A phase trim moves
            # context_end back by slot_offset days, so test day i is slot
            # (i + slot_offset) and the last slot_offset days fall off the end.
            n_usable = self.horizon - slot_offset
            for i, d in enumerate(dates[:n_usable]):
                j = i + slot_offset
                f = float(forecast[j]) if j < len(forecast) else 0.0
                rows.append({'series_id': uid, 'date': d, 'point_forecast': f,
                             'lower': f, 'upper': f})

        return pd.DataFrame(rows)

    # ── predict from arbitrary issue times (rolling origin) ──────────────────
    def predict_at(self, history_df: pd.DataFrame, issue_times,
                   future_df: pd.DataFrame | None = None,
                   batch_size: int = 2048, step=None) -> pd.DataFrame:
        """Direct H-step forecasts issued at each of `issue_times`.

        For every series in history_df and every issue time tau:
          context = the last SEQ_LEN rows of that series with date < tau
                    (zero-padded on the left if shorter, as in predict()),
                    divided by the per-series scale stored by fit();
          targets = tau + j*step, j = 0..horizon-1.  `step` defaults to the
                    data's own grid spacing (smallest gap in the first
                    series); with covariates on it must equal the builder's
                    step (a day for m5_daily, an hour for hourly).
        Rows at or after tau are never read, so history_df may hold actuals
        past the issue times (e.g. the whole test window): a forecast sees
        only what is known at its issue time.  The context must end exactly
        one step before tau (a gap would silently shift the phase): ValueError
        otherwise.

        Covariate rows for the targets come from the fitted builder, extended
        with the target dates (hourly: from the timestamps alone; m5_daily:
        from `future_df`, which must carry the builder's source columns).
        self.future_cov_ is left unchanged.

        predict() is untouched (M5 stays bit-identical); for tau = end of
        history + step this returns the same forecasts up to float rounding
        of the batched forward pass (tests/test_predict_at.py).  Raw input
        mode only, and not combined with inference.phase_aligned (here the
        issue time itself sets the phase).

        Returns DataFrame[series_id, issue_time, date, step, point_forecast],
        one row per (series, issue time, horizon step).
        """
        if self.net is None:
            raise RuntimeError('Call fit() before predict_at().')
        if self.input_mode != 'raw':
            raise NotImplementedError('predict_at supports input_mode="raw" only')
        if self.phase_aligned_predict:
            raise NotImplementedError('predict_at does not combine with inference.phase_aligned')

        h = history_df[['id', 'date', 'sales']].copy()
        h['date'] = pd.to_datetime(h['date'])
        h = h.sort_values(['id', 'date'])
        # Grid step: the data's own spacing (with covariates off the builder
        # is the M5 default whatever the data, so its step says nothing).
        if step is None:
            d0 = h.loc[h['id'] == h['id'].iloc[0], 'date']
            diffs = d0.diff().dropna()
            if diffs.empty:
                raise ValueError('cannot infer the time step from one row; pass step=')
            step = diffs.min()
        step = pd.Timedelta(step)
        if self.future_cov_enabled and step != pd.Timedelta(self.future_cov_cls.step):
            raise ValueError(f'data step {step} != {self.future_cov_builder} covariate step '
                             f'{self.future_cov_cls.step}')
        issue = pd.DatetimeIndex(pd.to_datetime(list(issue_times))).sort_values()
        if issue.empty or issue.has_duplicates:
            raise ValueError('issue_times must be non-empty and distinct')
        H = self.horizon
        offs = np.array([(step * j).to_timedelta64() for j in range(H)],
                        dtype='timedelta64[ns]')
        targets = issue.values.astype('datetime64[ns]')[:, None] + offs[None, :]  # (n_i, H)
        n_i = len(issue)

        # Covariate rows per issue time; one calendar grid serves every series.
        fut = None
        if self.future_cov_enabled and self.future_cov_ is not None:
            if self.future_cov_cls.source_cols:
                if future_df is None:
                    raise ValueError(f'{self.future_cov_builder} covariates need future_df '
                                     'with the calendar columns of the target dates')
                cov = self.future_cov_.extend(future_df)
            else:
                cov = self.future_cov_.extend(
                    pd.DataFrame({'date': np.unique(targets.reshape(-1))}))
            fut = cov.rows_for(targets.reshape(-1)).reshape(n_i, H, -1).astype(np.float32)

        prev = (issue - step).values.astype('datetime64[ns]')
        xs, uids, scales = [], [], []
        for uid, g in h.groupby('id', sort=True):
            dates = g['date'].values.astype('datetime64[ns]')
            vals = g['sales'].values.astype(np.float32)
            scale = self.scales_.get(uid, 1.0)
            pos = np.searchsorted(dates, issue.values.astype('datetime64[ns]'), side='left')
            ok = (pos > 0) & (dates[np.maximum(pos - 1, 0)] == prev)
            if not ok.all():
                k = int(np.flatnonzero(~ok)[0])
                raise ValueError(f'{uid}: no context row at {issue[k] - step}, one step '
                                 f'before issue time {issue[k]}')
            for p in pos:
                ctx = vals[max(0, p - SEQ_LEN):p]
                if len(ctx) < SEQ_LEN:
                    ctx = np.concatenate([np.zeros(SEQ_LEN - len(ctx), np.float32), ctx])
                xs.append(ctx / scale)
            uids.append(uid)
            scales.append(scale)
        n_s = len(uids)

        X = np.stack(xs).astype(np.float32)[:, :, None]       # (n_s*n_i, SEQ_LEN, 1)
        sidx = None
        if self.conditioning_enabled and all(u in self.series_id_to_idx for u in uids):
            sidx = np.repeat([self.series_id_to_idx[u] for u in uids], n_i).astype(np.int64)

        self.net.eval()
        out = []
        with torch.no_grad():
            for a in range(0, len(X), batch_size):
                b = slice(a, a + batch_size)
                kw = {}
                if sidx is not None:
                    kw['series_idx'] = torch.tensor(sidx[b], dtype=torch.long,
                                                    device=self.device)
                if fut is not None:
                    rows = np.arange(len(X))[b] % n_i            # issue index of each row
                    kw['future_cov'] = torch.tensor(fut[rows]).to(self.device)
                out.append(self.net(torch.tensor(X[b]).to(self.device), **kw)
                           .cpu().numpy().reshape(-1, H))
        P = np.concatenate(out)                                # (n_s*n_i, H) float32

        # Same arithmetic as predict(): float32 prediction x the series scale.
        sc = np.repeat(np.asarray(scales, dtype=np.float32), n_i)[:, None]
        if self.loss_type == 'tweedie':
            fc = np.exp(np.clip(P, -30.0, 15.0)) * sc
        else:
            fc = np.clip(P * sc, 0.0, None)

        return pd.DataFrame({
            'series_id': np.repeat(np.asarray(uids, dtype=object), n_i * H),
            'issue_time': np.tile(np.repeat(issue.values, H), n_s),
            'date': np.tile(targets.reshape(-1), n_s),
            'step': np.tile(np.arange(H), n_s * n_i),
            'point_forecast': fc.reshape(-1).astype(float),
        })
