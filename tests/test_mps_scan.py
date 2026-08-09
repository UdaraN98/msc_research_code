"""
Phase 0.6 — equivalence tests for the MPS-safe selective scan.

Everything runs on CPU (device-independent correctness); MPS/CUDA use the
exact same code path so passing here is sufficient evidence for those
devices too.
"""

import torch

from m5_baselines.mps_selective_scan import (
    selective_scan,
    selective_scan_chunked,
    _sequential_reference,
)
from m5_baselines.models.mamba_global import MambaNet


def _random_inputs(Bsz=4, L=33, d_inner=8, d_state=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    u     = torch.randn(Bsz, L, d_inner, generator=g)
    delta = torch.rand(Bsz, L, d_inner, generator=g) + 1e-3   # positive (post-softplus)
    A     = -torch.rand(d_inner, d_state, generator=g) - 0.1  # negative diagonal
    B     = torch.randn(Bsz, L, d_state, generator=g)
    C     = torch.randn(Bsz, L, d_state, generator=g)
    return u, delta, A, B, C


class TestSelectiveScanEquivalence:
    def test_parallel_matches_sequential_reference(self):
        u, delta, A, B, C = _random_inputs()
        y_seq = _sequential_reference(u, delta, A, B, C)
        y_par = selective_scan(u, delta, A, B, C)
        assert torch.allclose(y_seq, y_par, atol=1e-4)

    def test_chunked_matches_sequential_reference_nondivisible_chunk(self):
        # L=33, chunk=17 does NOT evenly divide L — exercises the remainder chunk.
        u, delta, A, B, C = _random_inputs(L=33)
        y_seq = _sequential_reference(u, delta, A, B, C)
        y_chk = selective_scan_chunked(u, delta, A, B, C, chunk_size=17)
        assert torch.allclose(y_seq, y_chk, atol=1e-4)

    def test_chunked_matches_parallel_various_chunk_sizes(self):
        u, delta, A, B, C = _random_inputs(L=33)
        y_par = selective_scan(u, delta, A, B, C)
        for chunk_size in (1, 5, 16, 17, 33, 100):
            y_chk = selective_scan_chunked(u, delta, A, B, C, chunk_size=chunk_size)
            assert torch.allclose(y_par, y_chk, atol=1e-4), f"mismatch at chunk_size={chunk_size}"

    def test_gradient_equivalence_sequential_vs_parallel(self):
        u1, delta1, A, B, C = _random_inputs(L=20)
        u2, delta2 = u1.clone(), delta1.clone()
        for t in (u1, delta1, u2, delta2):
            t.requires_grad_(True)

        y_seq = _sequential_reference(u1, delta1, A, B, C)
        y_seq.sum().backward()

        y_par = selective_scan(u2, delta2, A, B, C)
        y_par.sum().backward()

        assert torch.allclose(u1.grad, u2.grad, atol=1e-4)
        assert torch.allclose(delta1.grad, delta2.grad, atol=1e-4)

    def test_gradient_equivalence_sequential_vs_chunked(self):
        u1, delta1, A, B, C = _random_inputs(L=20)
        u2, delta2 = u1.clone(), delta1.clone()
        for t in (u1, delta1, u2, delta2):
            t.requires_grad_(True)

        y_seq = _sequential_reference(u1, delta1, A, B, C)
        y_seq.sum().backward()

        y_chk = selective_scan_chunked(u2, delta2, A, B, C, chunk_size=6)
        y_chk.sum().backward()

        assert torch.allclose(u1.grad, u2.grad, atol=1e-4)
        assert torch.allclose(delta1.grad, delta2.grad, atol=1e-4)

    def test_optional_skip_connection_D(self):
        u, delta, A, B, C = _random_inputs()
        D = torch.randn(u.shape[-1])
        y_no_d = selective_scan(u, delta, A, B, C)
        y_with_d = selective_scan(u, delta, A, B, C, D=D)
        assert torch.allclose(y_with_d, y_no_d + u * D, atol=1e-6)
        # D=None (default) is a true no-op, not just D=0 multiplied in.
        assert torch.allclose(y_no_d, selective_scan(u, delta, A, B, C, D=None))


class TestMambaNetScanModeEquivalence:
    """scan_mode='sequential' vs 'parallel' vs 'chunked' must agree at the full-network level."""

    def _build_nets(self, scan_chunk=7):
        torch.manual_seed(0)
        kwargs = dict(d_model=16, d_state=5, d_conv=3, expand=2,
                      n_layers=2, horizon=8, input_dim=1)
        net_seq = MambaNet(**kwargs, scan_mode='sequential')
        net_par = MambaNet(**kwargs, scan_mode='parallel')
        net_chk = MambaNet(**kwargs, scan_mode='chunked', scan_chunk=scan_chunk)
        net_par.load_state_dict(net_seq.state_dict())
        net_chk.load_state_dict(net_seq.state_dict())
        for net in (net_seq, net_par, net_chk):
            net.eval()
        return net_seq, net_par, net_chk

    def test_outputs_identical_at_init(self):
        net_seq, net_par, net_chk = self._build_nets(scan_chunk=9)
        x = torch.randn(3, 20, 1)  # L=20, chunk=9 does not evenly divide it
        with torch.no_grad():
            y_seq = net_seq(x)
            y_par = net_par(x)
            y_chk = net_chk(x)
        assert torch.allclose(y_seq, y_par, atol=1e-4)
        assert torch.allclose(y_seq, y_chk, atol=1e-4)
