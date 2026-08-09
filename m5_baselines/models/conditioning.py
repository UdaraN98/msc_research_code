"""
Static identity conditioning modules for Mamba SSM.

Four independently-toggleable conditioning types, all off by default:

  PerSeriesAffine    — per-item scalar scale + bias applied to the head output z.
  EmbeddingBias      — item/dept/cat(/store/state) embeddings summed into s, then
                       added to the input-projected d_model representation at
                       every timestep.
  FiLMSelectivity    — same s injected into the Δ and B/C projections inside
                       each SelectiveSSM block (see mamba_global.py).
  LevelEmbedding     — per-hierarchy-level embedding (Exp F3), summed into s the
                       same way. Only meaningful in TreeScan's tree-mode forward
                       pass (apply_treescan=True, one batch row per hierarchy
                       node) — standard bottom-only training sees every row at
                       the same level, so this embedding contributes a fixed
                       per-series-set offset there rather than distinguishing
                       anything; see mamba_treescan.py's Stage T.

When ALL conditioning is disabled (default), every forward pass through these
modules is a no-op and produces outputs bit-identical to the unconditioned model.

Helpers:
  build_conditioning_maps(series_ids)  —  parses M5 series IDs into
    item/dept/cat/store/state integer indices and returns the vocabulary
    mappings needed by MambaNet.
  build_level_idx(all_ids, hierarchy_levels) — per-n_all-node hierarchy level
    index, for LevelEmbedding in TreeScan's tree-mode forward pass.
"""

from __future__ import annotations
import torch
import torch.nn as nn


# ─────────────────────────────────────────────────────────────────────────────
#  Helper: parse M5 series IDs → categorical indices
# ─────────────────────────────────────────────────────────────────────────────

def _parse_m5_id(sid: str) -> tuple[str, str, str, str, str]:
    """
    Extract (item_id, dept_id, cat_id, store_id, state_id) from an M5
    bottom-level series ID.

    M5 format: {category}_{dept_num}_{item_num}_{state}_{store_num}
    e.g. 'FOODS_3_003_CA_1' -> ('FOODS_3_003', 'FOODS_3', 'FOODS', 'CA_1', 'CA')

    Falls back to (sid, sid, sid, sid, sid) for non-standard IDs, and to
    (item, dept, cat, sid, sid) when a store/state suffix isn't present.
    """
    parts = sid.split('_')
    if len(parts) >= 5:
        cat   = parts[0]
        dept  = f'{parts[0]}_{parts[1]}'
        item  = f'{parts[0]}_{parts[1]}_{parts[2]}'
        state = parts[3]
        store = f'{parts[3]}_{parts[4]}'
        return item, dept, cat, store, state
    if len(parts) >= 3:
        cat  = parts[0]
        dept = f'{parts[0]}_{parts[1]}'
        item = f'{parts[0]}_{parts[1]}_{parts[2]}'
        return item, dept, cat, sid, sid
    return sid, sid, sid, sid, sid


def build_conditioning_maps(series_ids: list[str]) -> dict:
    """
    Build integer-index vocabularies for item / dept / cat / store / state
    from a list of M5 bottom-level series IDs.

    Note: for a single-store subset (e.g. CA_1) store_to_idx and
    state_to_idx each have exactly one entry — a real but degenerate
    (constant, zero-information) embedding input. Included for
    forward-compatibility with multi-store subsets, where they're
    meaningful; harmless here (EmbeddingBias/FiLM stay zero-init no-ops
    regardless of vocab size until trained).

    Returns
    -------
    dict with keys:
        item_to_idx / dept_to_idx / cat_to_idx / store_to_idx / state_to_idx
            : {id: int}
        series_to_cat_idxs: {series_pos: (item_idx, dept_idx, cat_idx, store_idx, state_idx)}
          where series_pos is the position of the series_id in the input list.
    """
    items, depts, cats, stores, states = [], [], [], [], []
    parsed = []
    for sid in series_ids:
        item, dept, cat, store, state = _parse_m5_id(sid)
        items.append(item)
        depts.append(dept)
        cats.append(cat)
        stores.append(store)
        states.append(state)
        parsed.append((item, dept, cat, store, state))

    item_vocab  = sorted(set(items))
    dept_vocab  = sorted(set(depts))
    cat_vocab   = sorted(set(cats))
    store_vocab = sorted(set(stores))
    state_vocab = sorted(set(states))

    item_to_idx  = {v: i for i, v in enumerate(item_vocab)}
    dept_to_idx  = {v: i for i, v in enumerate(dept_vocab)}
    cat_to_idx   = {v: i for i, v in enumerate(cat_vocab)}
    store_to_idx = {v: i for i, v in enumerate(store_vocab)}
    state_to_idx = {v: i for i, v in enumerate(state_vocab)}

    series_to_cat_idxs = {
        pos: (
            item_to_idx[item], dept_to_idx[dept], cat_to_idx[cat],
            store_to_idx[store], state_to_idx[state],
        )
        for pos, (item, dept, cat, store, state) in enumerate(parsed)
    }

    return {
        'item_to_idx':        item_to_idx,
        'dept_to_idx':        dept_to_idx,
        'cat_to_idx':         cat_to_idx,
        'store_to_idx':       store_to_idx,
        'state_to_idx':       state_to_idx,
        'series_to_cat_idxs': series_to_cat_idxs,
    }


def build_lookup_tensors(
    series_to_cat_idxs: dict, n_series: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Build (item_idx_map, dept_idx_map, cat_idx_map, store_idx_map,
    state_idx_map) LongTensors of shape (n_series,) for use as registered
    buffers in MambaNet.
    """
    item_t  = torch.zeros(n_series, dtype=torch.long)
    dept_t  = torch.zeros(n_series, dtype=torch.long)
    cat_t   = torch.zeros(n_series, dtype=torch.long)
    store_t = torch.zeros(n_series, dtype=torch.long)
    state_t = torch.zeros(n_series, dtype=torch.long)
    for sidx, idxs in series_to_cat_idxs.items():
        ii, di, ci, si, ti = idxs
        item_t[sidx]  = ii
        dept_t[sidx]  = di
        cat_t[sidx]   = ci
        store_t[sidx] = si
        state_t[sidx] = ti
    return item_t, dept_t, cat_t, store_t, state_t


def build_level_idx(all_ids: list[str], hierarchy_levels: dict) -> torch.Tensor:
    """
    (n_all,) LongTensor: level_idx[i] = the 0-indexed hierarchy level
    (Level_1 -> 0, Level_2 -> 1, ...) of all_ids[i]. For LevelEmbedding in
    TreeScan's tree-mode forward pass (mamba_treescan.py).
    """
    all_to_i = {s: i for i, s in enumerate(all_ids)}
    level_idx = torch.zeros(len(all_ids), dtype=torch.long)
    sorted_keys = sorted(hierarchy_levels.keys(), key=lambda k: int(k.split('_')[1]))
    for lvl, lk in enumerate(sorted_keys):
        for sid in hierarchy_levels[lk]:
            if sid in all_to_i:
                level_idx[all_to_i[sid]] = lvl
    return level_idx


# ─────────────────────────────────────────────────────────────────────────────
#  Conditioning modules
# ─────────────────────────────────────────────────────────────────────────────

class PerSeriesAffine(nn.Module):
    """
    Per-series learned scale and bias on the network's raw output z.

    Parameterized as exp(log_a) to keep scale positive; initialized to
    (a=1, b=0) so training starts from the unconditioned model's behavior.

    forward(z, series_idx) → a[series_idx] * z + b[series_idx]
    """

    def __init__(self, n_series: int, horizon: int):
        super().__init__()
        # log_a=0 → a=exp(0)=1, b=0 → identity at initialization
        self.log_a = nn.Parameter(torch.zeros(n_series))
        self.b     = nn.Parameter(torch.zeros(n_series))

    def forward(self, z: torch.Tensor, series_idx: torch.Tensor) -> torch.Tensor:
        """z: (B, horizon), series_idx: (B,) LongTensor → (B, horizon)"""
        a = torch.exp(self.log_a[series_idx]).unsqueeze(1)  # (B, 1)
        b = self.b[series_idx].unsqueeze(1)                 # (B, 1)
        return a * z + b


class SeriesEmbedding(nn.Module):
    """
    Item + dept + cat + store + state embeddings summed into a static
    conditioning vector s.

    Each embedding is initialized with small-σ normal weights (σ=0.01), so
    s ≈ 0 at the start of training → all conditioned paths begin as no-ops
    (provided downstream linear layers that project s are zero-initialized).

    store/state vocab sizes are 1 for a single-store subset like CA_1 — a
    real but degenerate (constant) embedding contribution; harmless, and
    forward-compatible with multi-store subsets where they're meaningful.

    forward(item_idxs, dept_idxs, cat_idxs, store_idxs, state_idxs) → s of
    shape (B, emb_dim)
    """

    def __init__(
        self, n_items: int, n_depts: int, n_cats: int, emb_dim: int,
        n_stores: int = 1, n_states: int = 1,
    ):
        super().__init__()
        self.item_emb  = nn.Embedding(n_items,  emb_dim)
        self.dept_emb  = nn.Embedding(n_depts,  emb_dim)
        self.cat_emb   = nn.Embedding(n_cats,   emb_dim)
        self.store_emb = nn.Embedding(n_stores, emb_dim)
        self.state_emb = nn.Embedding(n_states, emb_dim)
        for emb in (self.item_emb, self.dept_emb, self.cat_emb, self.store_emb, self.state_emb):
            nn.init.normal_(emb.weight, std=0.01)

    def forward(
        self,
        item_idxs:  torch.Tensor,
        dept_idxs:  torch.Tensor,
        cat_idxs:   torch.Tensor,
        store_idxs: torch.Tensor,
        state_idxs: torch.Tensor,
    ) -> torch.Tensor:
        return (
            self.item_emb(item_idxs)
            + self.dept_emb(dept_idxs)
            + self.cat_emb(cat_idxs)
            + self.store_emb(store_idxs)
            + self.state_emb(state_idxs)
        )  # (B, emb_dim)


class LevelEmbedding(nn.Module):
    """
    Per-hierarchy-level embedding (Exp F3) — see module docstring. Small-σ
    init like SeriesEmbedding, so it starts as a near-zero contribution to s.

    forward(level_idxs) → s of shape (B, emb_dim)
    """

    def __init__(self, n_levels: int, emb_dim: int):
        super().__init__()
        self.level_emb = nn.Embedding(n_levels, emb_dim)
        nn.init.normal_(self.level_emb.weight, std=0.01)

    def forward(self, level_idxs: torch.Tensor) -> torch.Tensor:
        return self.level_emb(level_idxs)
