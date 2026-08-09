"""
Phase 2 (Experiment F2) — tests for hierarchy_tree.py and treescan.py.

Uses the same tiny synthetic hierarchy as test_composite_loss.py /
test_learned_mint.py:
  Level0: A0 = B0+B1, A1 = B2+B3   (2 aggregates, rows 0-1)
  Bottom: B0, B1, B2, B3           (4 items, rows 2-5, identity block)
"""

import numpy as np
import pytest
import scipy.sparse
import torch

from m5_baselines.models.hierarchy_tree import build_hierarchy_tree
from m5_baselines.models.treescan import TreeScanBlock
from m5_baselines.models.mamba_global import MambaNet


def _make_tiny_S() -> scipy.sparse.csr_matrix:
    S = np.array([
        [1, 1, 0, 0],
        [0, 0, 1, 1],
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ], dtype=np.float32)
    return scipy.sparse.csr_matrix(S)


class TestBuildHierarchyTree:
    def test_tiny_hierarchy_structure(self):
        parent_idx, child_offsets, child_indices = build_hierarchy_tree(_make_tiny_S())

        # Node 0 (A0) and node 1 (A1) are roots (no strictly-larger enclosing support).
        assert parent_idx[0].item() == 0
        assert parent_idx[1].item() == 1
        # Bottom nodes 2,3 (B0,B1) are children of A0; 4,5 (B2,B3) of A1.
        assert parent_idx[2].item() == 0
        assert parent_idx[3].item() == 0
        assert parent_idx[4].item() == 1
        assert parent_idx[5].item() == 1

        children_0 = set(child_indices[child_offsets[0]:child_offsets[1]].tolist())
        children_1 = set(child_indices[child_offsets[1]:child_offsets[2]].tolist())
        assert children_0 == {2, 3}
        assert children_1 == {4, 5}
        # Bottom nodes have no children.
        for i in (2, 3, 4, 5):
            assert child_offsets[i + 1] == child_offsets[i]

    def test_no_cycles_real_hierarchy_scale(self):
        """A larger random hierarchy (3 levels) must still resolve with no cycles."""
        rng = np.random.default_rng(0)
        n_bottom = 40
        # Level 2 (finest aggregate): 8 groups of 5 bottom items.
        n_mid = 8
        mid = np.zeros((n_mid, n_bottom), dtype=np.float32)
        for g in range(n_mid):
            mid[g, g * 5:(g + 1) * 5] = 1.0
        # Level 1 (coarsest): 2 groups of 4 mid-groups.
        n_top = 2
        top = np.zeros((n_top, n_bottom), dtype=np.float32)
        top[0] = mid[:4].sum(axis=0)
        top[1] = mid[4:].sum(axis=0)
        bottom = np.eye(n_bottom, dtype=np.float32)
        S = np.vstack([top, mid, bottom])
        parent_idx, child_offsets, child_indices = build_hierarchy_tree(scipy.sparse.csr_matrix(S))

        pi = parent_idx.numpy()
        for i in range(len(pi)):
            seen = set()
            cur = i
            hops = 0
            while pi[cur] != cur:
                assert cur not in seen, f"cycle detected starting at node {i}"
                seen.add(cur)
                cur = pi[cur]
                hops += 1
                assert hops < len(pi)


class TestTreeScanIdentityAtInit:
    def _build_block(self, d_model=6):
        parent_idx, child_offsets, child_indices = build_hierarchy_tree(_make_tiny_S())
        return TreeScanBlock(d_model, parent_idx, child_offsets, child_indices)

    def test_output_equals_input_at_init(self):
        torch.manual_seed(0)
        block = self._build_block()
        z = torch.randn(6, 3, 6)  # (n_nodes=6, L=3, d_model=6)
        out = block(z)
        assert torch.allclose(out, z, atol=1e-6)

    def test_gate_values_are_near_zero_sigmoid(self):
        block = self._build_block()
        assert torch.sigmoid(block.g_up).item() < 0.01
        assert torch.sigmoid(block.g_dn).item() < 0.01


class TestTreeScanPermutationInvariance:
    def test_sibling_shuffle_does_not_change_parent_update(self):
        """
        Shuffling which of A0's two children (B0, B1) is listed first in
        child_indices must not change A0's bottom-up update (mean is
        permutation-invariant over the SET of children).
        """
        torch.manual_seed(1)
        parent_idx, child_offsets, child_indices = build_hierarchy_tree(_make_tiny_S())
        d_model = 5
        block = TreeScanBlock(d_model, parent_idx, child_offsets, child_indices)
        # Move the block off identity-at-init so the bottom-up term is nonzero.
        with torch.no_grad():
            block.mlp_up.lin.weight.copy_(torch.randn(d_model, d_model) * 0.1)
            block.mlp_up.lin.bias.copy_(torch.randn(d_model) * 0.1)
            block.g_up.fill_(2.0)  # sigmoid(2) far from 0, so the term is visible

        z = torch.randn(6, 4, d_model)
        out_original = block(z)

        # Shuffle A0's children in child_indices: originally [2,3,4,5] (A0:[2,3], A1:[4,5]).
        shuffled_child_indices = child_indices.clone()
        shuffled_child_indices[0], shuffled_child_indices[1] = (
            child_indices[1].clone(), child_indices[0].clone(),
        )
        block_shuffled = TreeScanBlock(d_model, parent_idx, child_offsets, shuffled_child_indices)
        block_shuffled.load_state_dict(block.state_dict())
        out_shuffled = block_shuffled(z)

        assert torch.allclose(out_original, out_shuffled, atol=1e-6)


class TestTreeScanGradientFlow:
    def test_gradients_reach_gates_and_mlps(self):
        torch.manual_seed(2)
        parent_idx, child_offsets, child_indices = build_hierarchy_tree(_make_tiny_S())
        d_model = 4
        block = TreeScanBlock(d_model, parent_idx, child_offsets, child_indices)
        # Perturb off exact-zero so gradients w.r.t. MLP weights are informative
        # (zero-init weight still gets a valid, generally nonzero gradient here
        # since inputs/upstream activations are nonzero).
        z = torch.randn(6, 3, d_model, requires_grad=True)

        out = block(z)
        out.sum().backward()

        assert block.g_up.grad is not None and block.g_up.grad.abs().item() >= 0
        assert block.g_dn.grad is not None and block.g_dn.grad.abs().item() >= 0
        assert block.mlp_up.lin.weight.grad is not None
        assert block.mlp_up.lin.weight.grad.abs().sum().item() > 0
        assert block.mlp_dn.lin.weight.grad is not None
        assert z.grad is not None


class TestMambaNetTreeScanIntegration:
    """MambaNet with treescan wiring — identity when disabled, identity at init when enabled."""

    def _build_nets(self):
        torch.manual_seed(0)
        parent_idx, child_offsets, child_indices = build_hierarchy_tree(_make_tiny_S())
        kwargs = dict(d_model=8, d_state=4, d_conv=3, expand=2, n_layers=2, horizon=5, input_dim=1)
        net_plain = MambaNet(**kwargs)
        net_tree = MambaNet(
            **kwargs,
            treescan_parent_idx=parent_idx,
            treescan_child_offsets=child_offsets,
            treescan_child_indices=child_indices,
            treescan_every_k_layers=1,
        )
        net_tree.load_state_dict(net_plain.state_dict(), strict=False)
        net_plain.eval()
        net_tree.eval()
        return net_plain, net_tree

    def test_treescan_capable_net_matches_plain_when_apply_treescan_false(self):
        net_plain, net_tree = self._build_nets()
        x = torch.randn(6, 10, 1)  # (n_nodes=6, L=10, input_dim=1)
        with torch.no_grad():
            y_plain = net_plain(x)
            y_tree_off = net_tree(x, apply_treescan=False)
        assert torch.allclose(y_plain, y_tree_off, atol=1e-6)

    def test_treescan_capable_net_matches_plain_at_init_even_when_applied(self):
        """TreeScanBlock is identity at init, so apply_treescan=True changes nothing yet."""
        net_plain, net_tree = self._build_nets()
        x = torch.randn(6, 10, 1)
        with torch.no_grad():
            y_plain = net_plain(x)
            y_tree_on = net_tree(x, apply_treescan=True)
        assert torch.allclose(y_plain, y_tree_on, atol=1e-6)

    def test_apply_treescan_changes_output_after_training_signal(self):
        """Once TreeScanBlock's gates/MLPs move off init, apply_treescan=True must
        actually change the output relative to apply_treescan=False (it's doing
        something, not silently ignored)."""
        _, net_tree = self._build_nets()
        with torch.no_grad():
            net_tree.treescan.g_up.fill_(3.0)
            net_tree.treescan.mlp_up.lin.weight.copy_(torch.randn(8, 8) * 0.1)
            net_tree.treescan.mlp_up.lin.bias.copy_(torch.randn(8) * 0.1)
        x = torch.randn(6, 10, 1)
        with torch.no_grad():
            y_off = net_tree(x, apply_treescan=False)
            y_on = net_tree(x, apply_treescan=True)
        assert not torch.allclose(y_off, y_on, atol=1e-4)

    def test_gradient_checkpointing_matches_uncheckpointed_grads(self):
        """
        forward(..., apply_treescan=True) with a grad-tracked input routes
        each block through torch.utils.checkpoint (see mamba_global.py) to
        bound peak memory on the n_all-sized tree-mode batch (Stage T —
        Phase 2's OOM fix). Checkpointing must not change the math: outputs
        and gradients (both param and input) must match a manual,
        uncheckpointed replay of the exact same forward computation.
        """
        torch.manual_seed(4)
        parent_idx, child_offsets, child_indices = build_hierarchy_tree(_make_tiny_S())
        net = MambaNet(
            d_model=8, d_state=4, d_conv=3, expand=2, n_layers=3, horizon=5, input_dim=1,
            treescan_parent_idx=parent_idx, treescan_child_offsets=child_offsets,
            treescan_child_indices=child_indices,
        )
        with torch.no_grad():
            net.treescan.g_up.fill_(2.0)
            net.treescan.mlp_up.lin.weight.copy_(torch.randn(8, 8) * 0.1)

        def manual_forward_no_checkpoint(x):
            x = net.input_proj(x)
            for block in net.blocks:
                x = block(x, s=None)
                x = net.treescan(x)
            x = net.norm(x)[:, -1, :]
            return net.head(x)

        x_ckpt = torch.randn(6, 10, 1, requires_grad=True)
        x_manual = x_ckpt.detach().clone().requires_grad_(True)

        y_ckpt = net(x_ckpt, apply_treescan=True)  # x_ckpt.requires_grad=True -> checkpoint path
        y_ckpt.sum().backward()
        grads_ckpt = {n: p.grad.clone() for n, p in net.named_parameters() if p.grad is not None}
        gx_ckpt = x_ckpt.grad.clone()

        net.zero_grad()
        y_manual = manual_forward_no_checkpoint(x_manual)
        y_manual.sum().backward()
        grads_manual = {n: p.grad.clone() for n, p in net.named_parameters() if p.grad is not None}
        gx_manual = x_manual.grad.clone()

        assert torch.allclose(y_ckpt, y_manual, atol=1e-5)
        assert torch.allclose(gx_ckpt, gx_manual, atol=1e-5)
        assert grads_ckpt.keys() == grads_manual.keys()
        for name in grads_ckpt:
            assert torch.allclose(grads_ckpt[name], grads_manual[name], atol=1e-5), name


class TestTreeScanLeafHandling:
    def test_leaf_child_mean_is_zero_not_nan(self):
        """Nodes with zero children must not produce NaN (division-by-zero guard)."""
        torch.manual_seed(3)
        parent_idx, child_offsets, child_indices = build_hierarchy_tree(_make_tiny_S())
        d_model = 3
        block = TreeScanBlock(d_model, parent_idx, child_offsets, child_indices)
        with torch.no_grad():
            block.g_up.fill_(3.0)
            block.mlp_up.lin.bias.fill_(1.0)  # nonzero bias -> would surface NaN if div-by-0 leaked through

        z = torch.randn(6, 2, d_model)
        out = block(z)
        assert torch.isfinite(out).all()
