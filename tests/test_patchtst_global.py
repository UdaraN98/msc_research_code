"""
PatchTST-style transformer family (stride study).

Pins down: patching (56-step context -> 7 patches of 8), output shapes, the
zero-init covariate head (covariates ON is identical to OFF at init, same
weights and same output), that the head is live once trained, and that the
runner and both entry scripts accept --model patchtst_global.
"""
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from m5_baselines.models.future_covariates import FUTURE_COV_DIM
from m5_baselines.models.patchtst_global import PatchTSTGlobalModel, PatchTSTNet
from m5_baselines.models.ssm_base import SEQ_LEN, SSMGlobalBase

ROOT = Path(__file__).resolve().parent.parent
H = 28


def _model(cov, **cfg):
    return PatchTSTGlobalModel({'forecast': {'horizon': H},
                                'models': {'patchtst_global': cfg},
                                'future_covariates': {'enabled': cov}})


class TestShapes:
    def test_defaults(self):
        m = _model(False)
        assert issubclass(PatchTSTGlobalModel, SSMGlobalBase)
        assert (m.d_model, m.n_heads, m.n_layers, m.patch_len, m.patch_stride, m.epochs) \
            == (64, 4, 2, 8, 8, 10)
        net = m._build_network()
        assert net.n_patches == 7 and net.skip == 0
        assert net.pos_embed.shape == (1, 7, 64)
        assert net.head.in_features == 7 * 64 and net.head.out_features == H
        assert len(net.encoder.layers) == 2

    @pytest.mark.parametrize('input_dim', [1, 5])
    def test_forward_shape(self, input_dim):
        net = PatchTSTNet(input_dim, H)
        assert net(torch.randn(4, SEQ_LEN, input_dim)).shape == (4, H)

    def test_patchify_is_time_major_and_exact(self):
        net = PatchTSTNet(2, H)
        x = torch.arange(SEQ_LEN * 2, dtype=torch.float32).reshape(1, SEQ_LEN, 2)
        p = net.patchify(x)
        assert p.shape == (1, 7, 16)
        assert torch.equal(p[0, 3], x[0, 24:32].reshape(-1))

    def test_non_tiling_patches_keep_the_latest_step(self):
        net = PatchTSTNet(1, H, patch_len=16, patch_stride=8)   # 6 patches, skip 0
        assert net.n_patches == 6
        net = PatchTSTNet(1, H, patch_len=10, patch_stride=10)  # 5 patches, skip 6
        assert (net.n_patches, net.skip) == (5, 6)
        x = torch.arange(SEQ_LEN, dtype=torch.float32).reshape(1, SEQ_LEN, 1)
        assert float(net.patchify(x)[0, -1, -1]) == SEQ_LEN - 1

    def test_covariate_shapes(self):
        net = _model(True)._build_network()
        assert net.future_head.in_features == 64 + FUTURE_COV_DIM
        out = net(torch.randn(3, SEQ_LEN, 1), future_cov=torch.randn(3, H, FUTURE_COV_DIM))
        assert out.shape == (3, H)


class TestZeroInitCovariateHead:
    def _pair(self):
        torch.manual_seed(0)
        on = _model(True)._build_network()
        torch.manual_seed(0)
        off = _model(False)._build_network()
        return on.eval(), off.eval()

    def test_head_is_zero(self):
        on, _ = self._pair()
        assert torch.count_nonzero(on.future_head.weight) == 0
        assert torch.count_nonzero(on.future_head.bias) == 0

    def test_shared_weights_identical(self):
        on, off = self._pair()
        so, sf = on.state_dict(), off.state_dict()
        assert set(so) - set(sf) == {'future_head.weight', 'future_head.bias'}
        for k, v in sf.items():
            assert torch.equal(so[k], v), k

    def test_cov_on_equals_cov_off_at_init(self):
        on, off = self._pair()
        x = torch.randn(5, SEQ_LEN, 1)
        fc = torch.randn(5, H, FUTURE_COV_DIM)
        with torch.no_grad():
            assert torch.equal(on(x, future_cov=fc), off(x))
            assert torch.equal(on(x), off(x))

    def test_head_is_live_when_nonzero(self):
        on, _ = self._pair()
        with torch.no_grad():
            on.future_head.weight.normal_()
        x = torch.randn(2, SEQ_LEN, 1)
        a = torch.zeros(2, H, FUTURE_COV_DIM)
        b = a.clone(); b[:, :, 0] = 1.0
        with torch.no_grad():
            assert not torch.allclose(on(x, future_cov=a), on(x, future_cov=b))


def test_no_dropout():
    """The training loop's val pass assumes no stochastic layers."""
    net = PatchTSTNet(1, H).train()
    x = torch.randn(2, SEQ_LEN, 1)
    assert torch.equal(net(x), net(x))


def test_entry_scripts_accept_the_family():
    sys.path.insert(0, str(ROOT / 'scripts'))
    import train_stage1
    assert train_stage1.MODELS['patchtst_global'] is PatchTSTGlobalModel
    # Electricity and NN5 share scripts/issue_study.py, which must use the
    # same registry as M5.
    src = (ROOT / 'scripts' / 'issue_study.py').read_text()
    assert 'from train_stage1 import MODELS' in src      # same registry


def test_runner_accepts_the_family():
    src = (ROOT / 'scripts' / 'run_stride_study.sh').read_text()
    assert 's4_global|lstm_global|mlp_global|patchtst_global) ROOT="${ART}/${MODEL}" ;;' in src
    subprocess.run(['bash', '-n', str(ROOT / 'scripts' / 'run_stride_study.sh')], check=True)
