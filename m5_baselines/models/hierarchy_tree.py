"""
Hierarchy tree construction for TreeScanBlock (Experiment F2).

Builds a single-parent tree over ALL n_all hierarchy nodes (aggregates and
bottom-level series) directly from the S summing matrix, with no hardcoded
M5 level semantics. This matters because M5's 12 levels are a *grouped*
(crossed) hierarchy, not a strict tree, and for a single-store subset like
CA_1 several levels are numerically degenerate aliases of each other (e.g.
"state" and "store" coincide when there is only one store in the subset) —
a hardcoded level-number parent chain would either be wrong in general or
right only by accident for this particular subset.

parent(i) := the node j != i with the SMALLEST bottom-series support that
STRICTLY contains i's support (the tightest enclosing aggregate). Nodes
with no strictly-larger enclosing support get parent_idx[i] = i (a root).
For CA_1, this makes Total/CA/CA_1 — all numerically identical since there
is only one store/state in the subset — three independent single-node
roots rather than a forced Total->CA->CA_1 chain; that's a known, minor
simplification (3 nodes out of ~9180) rather than a correctness bug: no
information is lost within each of the three, only the (redundant, since
they're numerically equal) exchange between them.
"""

import numpy as np
import scipy.sparse
import torch


def build_hierarchy_tree(S_matrix: scipy.sparse.spmatrix) -> tuple:
    """
    Returns (parent_idx, child_offsets, child_indices):
      parent_idx    : (n_all,) LongTensor. parent_idx[i] == i for roots.
      child_offsets : (n_all+1,) LongTensor, CSR-style.
      child_indices : (n_children_total,) LongTensor. Node i's children are
                      child_indices[child_offsets[i]:child_offsets[i+1]].
    """
    S_csr = S_matrix.tocsr()
    n_all = S_csr.shape[0]

    supports = [
        frozenset(S_csr.indices[S_csr.indptr[i]:S_csr.indptr[i + 1]].tolist())
        for i in range(n_all)
    ]
    sizes = np.array([len(s) for s in supports])
    order = np.argsort(sizes, kind='stable')          # ascending support size
    sorted_sizes = sizes[order]

    parent_idx = np.arange(n_all)
    for rank in range(n_all):
        i = order[rank]
        size_i = sizes[i]
        # Skip directly past every same-size candidate (ties can't be a
        # *strict* superset) instead of scanning them one by one.
        start = int(np.searchsorted(sorted_sizes, size_i, side='right'))
        s_i = supports[i]
        for jr in range(start, n_all):
            j = order[jr]
            if s_i <= supports[j]:
                parent_idx[i] = j
                break

    children: list[list[int]] = [[] for _ in range(n_all)]
    for i in range(n_all):
        p = int(parent_idx[i])
        if p != i:
            children[p].append(i)

    child_offsets = np.zeros(n_all + 1, dtype=np.int64)
    child_indices: list[int] = []
    for i in range(n_all):
        child_offsets[i + 1] = child_offsets[i] + len(children[i])
        child_indices.extend(children[i])

    return (
        torch.tensor(parent_idx, dtype=torch.long),
        torch.tensor(child_offsets, dtype=torch.long),
        torch.tensor(np.array(child_indices, dtype=np.int64), dtype=torch.long),
    )
