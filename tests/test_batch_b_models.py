"""
Stride study batch B: more model families behind the same training loop.

Pins down:
  * S4 with covariates OFF is bit-identical to the pre-batch-B S4DNet (golden
    values recorded from the unmodified code), and the covariate head is
    zero-init and built last, so even an ON network matches it at init.
  * Every family (Mamba, S4, LSTM, MLP) sizes its covariate head from the
    instance attribute future_cov_dim, not the module constant.
  * LSTM / MLP networks: shapes, covariate path, warm-start-compatible `head`.
  * Each family fits and predicts end-to-end through SSMGlobalBase, with and
    without covariates.
"""
import numpy as np
import pandas as pd
import pytest
import torch

from m5_baselines.models.future_covariates import FUTURE_COV_DIM
from m5_baselines.models.lstm_global import LSTMGlobalModel, LSTMNet
from m5_baselines.models.mamba_global import MambaGlobalModel
from m5_baselines.models.mlp_global import MLPGlobalModel, MLPNet
from m5_baselines.models.patchtst_global import PatchTSTGlobalModel
from m5_baselines.models.s4_global import S4DNet, S4GlobalModel
from m5_baselines.models.ssm_base import SEQ_LEN, SSMGlobalBase

H = 28

# Recorded from S4DNet(16, 8, 2, 28) at commit dd11bfd (before the covariate
# head existed): torch.manual_seed(0) before construction, eval mode, input
# torch.randn(3, 56, 1, generator=Generator().manual_seed(123)).
GOLDEN_FIRST6 = [
    [0.8022860884666443, 0.471367746591568, 0.6002931594848633,
     -0.8323150873184204, 0.16716742515563965, -0.14403632283210754],
    [1.202977180480957, 0.6333483457565308, 0.47539782524108887,
     -0.7132779359817505, 0.34144115447998047, -0.12990990281105042],
    [0.9146244525909424, 0.4918246269226074, 0.5635143518447876,
     -0.8069063425064087, 0.228325754404068, -0.14207571744918823],
]
GOLDEN_SUM, GOLDEN_ABS_SUM = 7.855365753173828, 29.294008255004883
GOLDEN_KEYS = sorted([
    'blocks.0.norm.bias', 'blocks.0.norm.weight', 'blocks.0.out_proj.bias',
    'blocks.0.out_proj.weight', 'blocks.0.ssm.B', 'blocks.0.ssm.C', 'blocks.0.ssm.D',
    'blocks.0.ssm.log_A', 'blocks.0.ssm.log_dt', 'blocks.1.norm.bias',
    'blocks.1.norm.weight', 'blocks.1.out_proj.bias', 'blocks.1.out_proj.weight',
    'blocks.1.ssm.B', 'blocks.1.ssm.C', 'blocks.1.ssm.D', 'blocks.1.ssm.log_A',
    'blocks.1.ssm.log_dt', 'head.bias', 'head.weight', 'input_proj.bias',
    'input_proj.weight', 'norm.bias', 'norm.weight',
])


def _golden_input():
    return torch.randn(3, SEQ_LEN, 1, generator=torch.Generator().manual_seed(123))


def _check_golden(y):
    np.testing.assert_allclose(y[:, :6].tolist(), GOLDEN_FIRST6, rtol=0, atol=1e-6)
    assert float(y.sum()) == pytest.approx(GOLDEN_SUM, abs=1e-5)
    assert float(y.abs().sum()) == pytest.approx(GOLDEN_ABS_SUM, abs=1e-5)


def _s4_cfg(cov: bool):
    return {'forecast': {'horizon': H},
            'models': {'s4_global': {'d_model': 16, 'd_state': 8, 'n_layers': 2}},
            'future_covariates': {'enabled': cov}}


class TestS4Covariates:
    def test_cov_off_is_bit_identical_to_pre_batch_b(self):
        torch.manual_seed(0)
        net = S4DNet(16, 8, 2, H).eval()
        assert sorted(net.state_dict().keys()) == GOLDEN_KEYS
        assert net.future_head is None
        with torch.no_grad():
            _check_golden(net(_golden_input()))

    def test_model_wrapper_cov_off_builds_the_same_network(self):
        m = S4GlobalModel(_s4_cfg(cov=False))
        torch.manual_seed(0)
        net = m._build_network().eval()
        assert sorted(net.state_dict().keys()) == GOLDEN_KEYS
        with torch.no_grad():
            _check_golden(net(_golden_input()))

    def test_cov_on_matches_cov_off_at_init(self):
        """future_head is created last and zero-init: every other weight and
        the output (with or without covariates passed) match the golden net."""
        m = S4GlobalModel(_s4_cfg(cov=True))
        torch.manual_seed(0)
        net = m._build_network().eval()
        assert net.future_head is not None
        assert net.future_head.in_features == 16 + FUTURE_COV_DIM
        fc = torch.rand(3, H, FUTURE_COV_DIM)
        with torch.no_grad():
            _check_golden(net(_golden_input()))
            _check_golden(net(_golden_input(), future_cov=fc))

    def test_cov_head_responds_to_covariates_once_trained(self):
        torch.manual_seed(0)
        net = S4DNet(16, 8, 2, H, future_cov_dim=FUTURE_COV_DIM).eval()
        with torch.no_grad():
            net.future_head.weight.normal_()
        x = _golden_input()
        a = torch.zeros(3, H, FUTURE_COV_DIM)
        b = torch.zeros(3, H, FUTURE_COV_DIM); b[:, :, 0] = 1.0
        with torch.no_grad():
            assert not torch.allclose(net(x, future_cov=a), net(x, future_cov=b))


# ── covariate width comes from the instance attribute, for all families ─────

FAMILIES = {
    'mamba_global': MambaGlobalModel,
    's4_global': S4GlobalModel,
    'lstm_global': LSTMGlobalModel,
    'mlp_global': MLPGlobalModel,
    'patchtst_global': PatchTSTGlobalModel,
}


def _cfg(name, cov, **train):
    return {'forecast': {'horizon': H},
            'models': {name: {'d_model': 16, 'n_layers': 1, 'd_state': 4,
                              'epochs': 1, 'scan_mode': 'parallel'}},
            'train': train,
            'future_covariates': {'enabled': cov}}


@pytest.mark.parametrize('name', sorted(FAMILIES))
class TestCovDimAttribute:
    def test_default_is_module_constant(self, name):
        m = FAMILIES[name](_cfg(name, cov=True))
        assert m.future_cov_dim == FUTURE_COV_DIM
        net = m._build_network()
        assert net.future_head.in_features == m.d_model + FUTURE_COV_DIM

    def test_override_resizes_the_head(self, name):
        m = FAMILIES[name](_cfg(name, cov=True))
        m.future_cov_dim = 9           # e.g. a future hourly-calendar builder
        net = m._build_network()
        assert net.future_head.in_features == m.d_model + 9
        x = torch.rand(2, SEQ_LEN, 1)
        assert net(x, future_cov=torch.rand(2, H, 9)).shape == (2, H)

    def test_cov_off_has_no_head(self, name):
        net = FAMILIES[name](_cfg(name, cov=False))._build_network()
        assert net.future_head is None
        assert not any(k.startswith('future_head') for k in net.state_dict())

    def test_fit_rejects_mismatched_builder_width(self, name):
        m = FAMILIES[name](_cfg(name, cov=True))
        m.future_cov_dim = 9
        tr, va = _split(_frame())
        with pytest.raises(ValueError, match='future_cov_dim'):
            m.fit(tr, val_df=va)


class TestMambaDefaultUnchanged:
    def test_mamba_cov_on_head_width(self):
        m = MambaGlobalModel({'forecast': {'horizon': H},
                              'future_covariates': {'enabled': True}})
        net = m._build_network()
        assert net.future_head.in_features == 64 + FUTURE_COV_DIM

    def test_mamba_cov_off_identical_to_explicit_zero(self):
        cfg = {'forecast': {'horizon': H}, 'models': {'mamba_global': {
            'd_model': 16, 'n_layers': 1, 'scan_mode': 'parallel'}}}
        torch.manual_seed(0)
        a = MambaGlobalModel(cfg)._build_network().eval()
        from m5_baselines.models.mamba_global import MambaNet
        torch.manual_seed(0)
        b = MambaNet(16, 16, 4, 2, 1, H, scan_mode='parallel').eval()
        x = _golden_input()
        with torch.no_grad():
            assert torch.equal(a(x), b(x))


# ── LSTM / MLP networks ─────────────────────────────────────────────────────

@pytest.mark.parametrize('make', [
    lambda fc: LSTMNet(3, 16, 2, H, future_cov_dim=fc),
    lambda fc: MLPNet(3, 16, H, future_cov_dim=fc),
], ids=['lstm', 'mlp'])
class TestControlNetworks:
    def test_shape_and_head(self, make):
        net = make(0)
        assert net(torch.rand(4, SEQ_LEN, 3)).shape == (4, H)
        # warm_start_from_mse_checkpoint() adjusts net.head.bias
        assert isinstance(net.head, torch.nn.Linear) and net.head.out_features == H

    def test_cov_head_zero_init_then_live(self, make):
        torch.manual_seed(0)
        net = make(FUTURE_COV_DIM).eval()
        x = torch.rand(2, SEQ_LEN, 3)
        fc = torch.rand(2, H, FUTURE_COV_DIM)
        with torch.no_grad():
            assert torch.equal(net(x), net(x, future_cov=fc))
            net.future_head.weight.normal_()
            assert not torch.allclose(net(x), net(x, future_cov=fc))


def test_lstm_is_two_layer_by_default():
    m = LSTMGlobalModel({'forecast': {'horizon': H}})
    assert m.n_layers == 2 and m.d_model == 64 and m.epochs == 10
    assert m._build_network().lstm.num_layers == 2


def test_mlp_defaults_are_small():
    m = MLPGlobalModel({'forecast': {'horizon': H}})
    assert m.d_model == 64 and m.epochs == 10
    n_params = sum(p.numel() for p in m._build_network().parameters())
    assert n_params < 10_000


# ── end-to-end fit / predict through SSMGlobalBase, CPU ─────────────────────

def _frame(n_series=3, n_days=200, start='2015-01-01'):
    dates = pd.date_range(start, periods=n_days, freq='D')
    rng = np.random.default_rng(0)
    out = []
    for i in range(n_series):
        sales = rng.integers(1, 10, n_days).astype(float)
        out.append(pd.DataFrame({
            'id': f'FOODS_1_{i:03d}_CA_1_validation', 'date': dates, 'sales': sales,
            'wday': (dates.dayofweek + 1), 'month': dates.month,
            'snap': 0, 'has_event': 0, 'is_sporting': 0, 'is_cultural': 0,
            'is_national': 0, 'is_religious': 0,
        }))
    return pd.concat(out, ignore_index=True)


def _split(df):
    first_val = df['date'].max() - pd.Timedelta(days=H - 1)
    return df[df['date'] < first_val], df[df['date'] >= first_val]


@pytest.mark.parametrize('cov', [False, True], ids=['nocov', 'cov'])
@pytest.mark.parametrize('name', sorted(FAMILIES))
def test_fit_predict_end_to_end(name, cov):
    torch.manual_seed(0)
    m = FAMILIES[name](_cfg(name, cov=cov, stride=5, holdout_val=True))
    m.device = torch.device('cpu')
    df = _frame(n_days=260)
    test = df[df['date'] > df['date'].max() - pd.Timedelta(days=H)]
    hist = df[df['date'] <= df['date'].max() - pd.Timedelta(days=H)]
    tr, va = _split(hist)
    m.fit(tr, val_df=va)
    assert len(m.val_curve_) == 1
    preds = m.predict(test)
    assert len(preds) == 3 * H
    assert preds['point_forecast'].notna().all()
    assert (preds['point_forecast'] >= 0).all()
