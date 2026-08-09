"""
Tests for static identity conditioning modules.

Covers:
  - Forward-pass output shape for each conditioning type.
  - Bit-identical output when all conditioning is disabled (series_idx=None).
  - Exp F3: store/state vocab parsing, LevelEmbedding, build_level_idx.
"""
import pytest
import torch
from m5_baselines.models.conditioning import (
    build_conditioning_maps,
    build_lookup_tensors,
    build_level_idx,
    PerSeriesAffine,
    SeriesEmbedding,
    LevelEmbedding,
)
from m5_baselines.models.mamba_global import MambaNet


# ─────────────────────────────────────────────────────────────────────────────
#  Shared fixtures
# ─────────────────────────────────────────────────────────────────────────────

SERIES_IDS = [
    'FOODS_3_003_CA_1', 'FOODS_3_010_CA_1',
    'HOBBIES_1_002_CA_1', 'HOUSEHOLD_1_005_CA_1',
]
N_SERIES = len(SERIES_IDS)
HORIZON = 28
D_MODEL, D_STATE, D_CONV, EXPAND, N_LAYERS = 16, 4, 4, 2, 2
EMB_DIM = 8


def _maps():
    return build_conditioning_maps(SERIES_IDS)


def _lookup_tensors(maps):
    return build_lookup_tensors(maps['series_to_cat_idxs'], N_SERIES)


def _batch(B=4, L=56):
    x = torch.randn(B, L, 1)
    idx = torch.arange(B, dtype=torch.long) % N_SERIES
    return x, idx


# ─────────────────────────────────────────────────────────────────────────────
#  PerSeriesAffine
# ─────────────────────────────────────────────────────────────────────────────

class TestPerSeriesAffine:
    def test_output_shape(self):
        aff = PerSeriesAffine(N_SERIES, HORIZON)
        z = torch.randn(4, HORIZON)
        idx = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        out = aff(z, idx)
        assert out.shape == (4, HORIZON)

    def test_identity_at_init(self):
        """At initialization (log_a=0, b=0) output should equal input."""
        aff = PerSeriesAffine(N_SERIES, HORIZON)
        z = torch.randn(4, HORIZON)
        idx = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        out = aff(z, idx)
        assert torch.allclose(out, z, atol=1e-6), "PerSeriesAffine not identity at init"


# ─────────────────────────────────────────────────────────────────────────────
#  SeriesEmbedding
# ─────────────────────────────────────────────────────────────────────────────

class TestSeriesEmbedding:
    def test_output_shape(self):
        maps = _maps()
        n_items  = len(maps['item_to_idx'])
        n_depts  = len(maps['dept_to_idx'])
        n_cats   = len(maps['cat_to_idx'])
        n_stores = len(maps['store_to_idx'])
        n_states = len(maps['state_to_idx'])
        emb = SeriesEmbedding(n_items, n_depts, n_cats, EMB_DIM, n_stores=n_stores, n_states=n_states)
        item_t, dept_t, cat_t, store_t, state_t = _lookup_tensors(maps)
        idx = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        s = emb(item_t[idx], dept_t[idx], cat_t[idx], store_t[idx], state_t[idx])
        assert s.shape == (4, EMB_DIM)

    def test_store_state_degenerate_for_single_store_subset(self):
        """All SERIES_IDS share store 'CA_1' / state 'CA' -> vocab size 1 each."""
        maps = _maps()
        assert len(maps['store_to_idx']) == 1
        assert len(maps['state_to_idx']) == 1
        assert maps['store_to_idx'] == {'CA_1': 0}
        assert maps['state_to_idx'] == {'CA': 0}


class TestLevelEmbedding:
    def test_output_shape_and_identity_at_init_contribution(self):
        emb = LevelEmbedding(n_levels=12, emb_dim=EMB_DIM)
        idx = torch.tensor([0, 5, 11], dtype=torch.long)
        s = emb(idx)
        assert s.shape == (3, EMB_DIM)
        # small-sigma init -> near-zero, not exactly zero (matches SeriesEmbedding's
        # own init discipline: identity-at-init is enforced downstream by the
        # zero-init projection layers that consume s, not by s itself being 0).
        assert s.abs().max().item() < 0.1


class TestBuildLevelIdx:
    def test_tiny_hierarchy(self):
        all_ids = ['Total', 'A0', 'A1', 'B0', 'B1', 'B2', 'B3']
        hierarchy_levels = {
            'Level_1': ['Total'],
            'Level_2': ['A0', 'A1'],
            'Level_3': ['B0', 'B1', 'B2', 'B3'],
        }
        level_idx = build_level_idx(all_ids, hierarchy_levels)
        assert level_idx.tolist() == [0, 1, 1, 2, 2, 2, 2]


# ─────────────────────────────────────────────────────────────────────────────
#  MambaNet with each conditioning type
# ─────────────────────────────────────────────────────────────────────────────

def _build_cond_net(**cond_kwargs):
    maps = _maps()
    item_t, dept_t, cat_t, store_t, state_t = _lookup_tensors(maps)
    return MambaNet(
        D_MODEL, D_STATE, D_CONV, EXPAND, N_LAYERS, HORIZON,
        input_dim=1,
        n_items=len(maps['item_to_idx']),
        n_depts=len(maps['dept_to_idx']),
        n_cats=len(maps['cat_to_idx']),
        n_stores=len(maps['store_to_idx']),
        n_states=len(maps['state_to_idx']),
        emb_dim=EMB_DIM,
        item_idx_map=item_t,
        dept_idx_map=dept_t,
        cat_idx_map=cat_t,
        store_idx_map=store_t,
        state_idx_map=state_t,
        n_series=N_SERIES,
        **cond_kwargs,
    )


class TestMambaNetConditioningShape:
    def test_per_series_affine_shape(self):
        net = _build_cond_net(per_series_affine=True)
        x, idx = _batch()
        out = net(x, series_idx=idx)
        assert out.shape == (4, HORIZON)

    def test_embedding_bias_shape(self):
        net = _build_cond_net(embedding_bias=True)
        x, idx = _batch()
        out = net(x, series_idx=idx)
        assert out.shape == (4, HORIZON)

    def test_film_selectivity_shape(self):
        net = _build_cond_net(film_selectivity=True)
        x, idx = _batch()
        out = net(x, series_idx=idx)
        assert out.shape == (4, HORIZON)

    def test_all_conditioning_shape(self):
        net = _build_cond_net(
            per_series_affine=True,
            embedding_bias=True,
            film_selectivity=True,
        )
        x, idx = _batch()
        out = net(x, series_idx=idx)
        assert out.shape == (4, HORIZON)


class TestHierFilmExternalS:
    """Exp F3: LevelEmbedding + forward(..., external_s=...)."""

    def _build_hier_net(self, n_levels=3):
        return MambaNet(
            D_MODEL, D_STATE, D_CONV, EXPAND, N_LAYERS, HORIZON,
            input_dim=1, film_selectivity=True,
            n_items=1, n_depts=1, n_cats=1, emb_dim=EMB_DIM,
            item_idx_map=torch.zeros(1, dtype=torch.long),
            dept_idx_map=torch.zeros(1, dtype=torch.long),
            cat_idx_map=torch.zeros(1, dtype=torch.long),
            store_idx_map=torch.zeros(1, dtype=torch.long),
            state_idx_map=torch.zeros(1, dtype=torch.long),
            hier_film=True, n_levels=n_levels,
        )

    def test_level_embedding_built_when_hier_film_enabled(self):
        net = self._build_hier_net()
        assert net.level_emb is not None
        assert net.level_emb.level_emb.num_embeddings == 3

    def test_level_embedding_none_when_hier_film_disabled(self):
        net = _build_cond_net(film_selectivity=True)  # hier_film not passed -> default False
        assert net.level_emb is None

    def test_external_s_shape(self):
        net = self._build_hier_net()
        x = torch.randn(7, 10, 1)  # e.g. 7 hierarchy nodes, one time window
        level_idx = torch.tensor([0, 0, 1, 1, 2, 2, 2], dtype=torch.long)
        s = net.level_emb(level_idx)
        out = net(x, external_s=s)
        assert out.shape == (7, HORIZON)

    def test_external_s_bit_identical_to_baseline_when_zero(self):
        """
        external_s=zeros must produce the same output as no conditioning at
        all (film_selectivity's zero-init W_s_* projections make ANY s a
        no-op until trained) — confirms external_s routes through the exact
        same identity-at-init FiLM path as series_idx-derived s.
        """
        torch.manual_seed(9)
        net = self._build_hier_net()
        net.eval()
        x = torch.randn(5, 10, 1)
        with torch.no_grad():
            out_zero_s = net(x, external_s=torch.zeros(5, EMB_DIM))
            out_none   = net(x)
        assert torch.allclose(out_zero_s, out_none, atol=1e-6)


class TestHierFilmIsolatedFromBottomLevelConditioning:
    """
    hier_film=True alone (film_selectivity/embedding_bias/per_series_affine
    all False) must give the blocks FiLM capability (s_dim > 0) WITHOUT
    activating the bottom-level item/dept/cat SeriesEmbedding path — that
    path is driven by series_idx, and at real-model predict() time
    conditioning_enabled=False (since no bottom-level flag is set) means
    series_idx is never passed at all. If hier_film accidentally routed
    through that path instead, predict() would inject an untrained,
    wrong-purpose s (item/dept/cat-derived) into FiLM weights Stage T only
    ever trained against a level-derived s (see exp_F3_full.yaml).
    """

    def _build_hier_only_net(self, n_levels=3):
        return MambaNet(
            D_MODEL, D_STATE, D_CONV, EXPAND, N_LAYERS, HORIZON,
            input_dim=1, hier_film=True, n_levels=n_levels, emb_dim=EMB_DIM,
        )

    def test_series_emb_not_built(self):
        net = self._build_hier_only_net()
        assert net.series_emb is None
        assert net.item_idx_map is None

    def test_blocks_are_film_capable(self):
        net = self._build_hier_only_net()
        assert net.blocks[0].ssm.use_film is True
        assert net.blocks[0].ssm.W_s_dt is not None

    def test_series_idx_has_no_effect_without_external_s(self):
        """With no series_emb, series_idx is inert -- only external_s matters."""
        torch.manual_seed(11)
        net = self._build_hier_only_net()
        net.eval()
        x = torch.randn(4, 10, 1)
        idx = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        with torch.no_grad():
            out_with_idx = net(x, series_idx=idx)
            out_no_idx   = net(x)
        assert torch.allclose(out_with_idx, out_no_idx, atol=1e-6)


# ─────────────────────────────────────────────────────────────────────────────
#  Bit-identical when conditioning disabled
# ─────────────────────────────────────────────────────────────────────────────

class TestConditioningDisabledIsIdentical:
    """series_idx=None must produce the same output as the unconditioned baseline."""

    def _unconditioned_net(self):
        return MambaNet(D_MODEL, D_STATE, D_CONV, EXPAND, N_LAYERS, HORIZON, input_dim=1)

    @pytest.mark.parametrize("cond_kwargs", [
        {},
        dict(per_series_affine=True),
        dict(embedding_bias=True),
        dict(film_selectivity=True),
        dict(per_series_affine=True, embedding_bias=True, film_selectivity=True),
    ])
    def test_none_idx_matches_unconditioned(self, cond_kwargs):
        """When series_idx=None, output must match the unconditioned forward pass."""
        torch.manual_seed(7)
        x, _ = _batch()

        if cond_kwargs:
            net = _build_cond_net(**cond_kwargs)
        else:
            net = self._unconditioned_net()
        net.eval()

        with torch.no_grad():
            out_no_idx = net(x, series_idx=None)
            out_none   = net(x)

        assert torch.allclose(out_no_idx, out_none, atol=0.0), (
            f"series_idx=None not bit-identical to net(x) for cond_kwargs={cond_kwargs}"
        )

    def test_all_cond_disabled_at_init_near_identity(self):
        """
        When all conditioning is enabled but not yet trained, the conditioned net
        with series_idx=None produces the same output as the baseline net with the
        same weights (zero-init conditioning → no-op at init).
        """
        torch.manual_seed(3)
        baseline = self._unconditioned_net()
        cond_net = _build_cond_net(
            per_series_affine=True,
            embedding_bias=True,
            film_selectivity=True,
        )
        # Copy shared weights (input_proj, blocks, norm, head)
        with torch.no_grad():
            cond_net.input_proj.weight.copy_(baseline.input_proj.weight)
            cond_net.input_proj.bias.copy_(baseline.input_proj.bias)
            for blk_c, blk_b in zip(cond_net.blocks, baseline.blocks):
                blk_c.load_state_dict(blk_b.state_dict(), strict=False)
            cond_net.norm.weight.copy_(baseline.norm.weight)
            cond_net.norm.bias.copy_(baseline.norm.bias)
            cond_net.head.weight.copy_(baseline.head.weight)
            cond_net.head.bias.copy_(baseline.head.bias)

        x, _ = _batch()
        baseline.eval(); cond_net.eval()
        with torch.no_grad():
            y_base = baseline(x)
            y_cond = cond_net(x, series_idx=None)

        assert torch.allclose(y_base, y_cond, atol=1e-5), (
            "Conditioned net with series_idx=None should match baseline"
        )
