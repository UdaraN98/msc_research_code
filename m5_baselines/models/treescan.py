"""
TreeScanBlock — cross-level state exchange for hierarchy-aware Mamba (Exp F2).

Interleaved between temporal Mamba blocks (every `every_k_layers` layers),
TreeScanBlock lets hidden representations exchange information up and down
the hierarchy tree (see hierarchy_tree.py) at every timestep, so
intermediate features become approximately coherent — not just the Stage-2
output projection (Exp F1's LearnedMinTHead).

Given z : (n_nodes, L, d_model) — one hidden representation per hierarchy
node, all from the SAME time window, in S-matrix row order:

    Bottom-up: for each parent p with children C(p):
        z_p <- z_p + sigmoid(g_up) * MLP_up(mean_{c in C(p)} z_c)
    Top-down: for each child c with parent p(c):
        z_c <- z_c + sigmoid(g_dn) * MLP_dn(z_{p(c)})

g_up, g_dn init to -6 (sigmoid(-6) ~= 0.0025) AND MLP_up/MLP_dn have a
zero-initialised output layer — double safety, so at init the block is an
EXACT (not just approximate) identity: y = z + 0 * (anything) = z.

Leaf nodes (no children) get child_mean = 0 (no phantom aggregation), so
their bottom-up term is mlp_up(0) — exactly 0 at init, and after training a
learned per-leaf-class constant (mlp_up's bias) rather than a real
aggregate; a documented simplification, not a bug — the bottom-up pathway
between REAL parent/child pairs is unaffected.
"""

import torch
import torch.nn as nn


class _ZeroInitLinear(nn.Module):
    """Single linear layer, zero-init weight AND bias -> f(x) == 0 at init."""

    def __init__(self, d_model: int):
        super().__init__()
        self.lin = nn.Linear(d_model, d_model)
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(x)


class TreeScanBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        parent_idx: torch.Tensor,
        child_offsets: torch.Tensor,
        child_indices: torch.Tensor,
        init_gate: float = -6.0,
    ):
        """
        parent_idx    : (n_nodes,) LongTensor. parent_idx[i] == i marks a root.
        child_offsets : (n_nodes+1,) LongTensor, CSR-style.
        child_indices : (n_children_total,) LongTensor. Node i's children are
                        child_indices[child_offsets[i]:child_offsets[i+1]].
        """
        super().__init__()
        n_nodes = parent_idx.shape[0]
        self.register_buffer('parent_idx', parent_idx)
        self.register_buffer('child_offsets', child_offsets)
        self.register_buffer('child_indices', child_indices)
        self.register_buffer('_is_root', parent_idx == torch.arange(n_nodes))
        self.register_buffer(
            '_child_counts',
            (child_offsets[1:] - child_offsets[:-1]).clamp(min=1).to(torch.float32),
        )

        self.mlp_up = _ZeroInitLinear(d_model)
        self.mlp_dn = _ZeroInitLinear(d_model)
        self.g_up = nn.Parameter(torch.tensor(float(init_gate)))
        self.g_dn = nn.Parameter(torch.tensor(float(init_gate)))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """z : (n_nodes, L, d_model) -> (n_nodes, L, d_model)"""
        n_nodes = z.shape[0]

        # ── Bottom-up ────────────────────────────────────────────────────────
        # Every non-root node contributes its z into its parent's running sum;
        # index_add is order-independent, so sibling order never matters.
        has_parent = ~self._is_root
        child_sum = z.new_zeros(n_nodes, *z.shape[1:])
        child_sum = child_sum.index_add(
            0, self.parent_idx[has_parent], z[has_parent]
        )
        counts_shape = (n_nodes,) + (1,) * (z.dim() - 1)
        child_mean = child_sum / self._child_counts.view(counts_shape).to(z.dtype)
        z = z + torch.sigmoid(self.g_up) * self.mlp_up(child_mean)

        # ── Top-down ─────────────────────────────────────────────────────────
        # Every node (including roots, via their self-loop) reads its
        # parent's post-bottom-up z.
        parent_z = z[self.parent_idx]
        z = z + torch.sigmoid(self.g_dn) * self.mlp_dn(parent_z)

        return z
