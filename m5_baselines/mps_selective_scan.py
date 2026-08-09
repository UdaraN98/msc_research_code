"""
MPS-safe selective scan for Mamba SSMs.

Computes the same linear recurrence as a sequential Python-loop reference:

    h[t] = A_t * h[t-1] + B_t * u[t],   h[-1] = 0
    y[t] = (C_t * h[t]).sum(-1)  [+ D * u[t]]

for all timesteps at once, via a Hillis-Steele (sequential-doubling) prefix
scan over affine-map composition. Deliberately linear-space, not the
log-space exp(cumsum(log A)) trick: that trick overflows/underflows in fp32
for longer sequences, and MPS has no float64 escape hatch to rescue it.

Two entry points:
  selective_scan(...)          — single Hillis-Steele pass, O(log L) rounds,
                                  O(B*L*d_inner*d_state) peak memory.
  selective_scan_chunked(...)  — splits L into chunks, scans each chunk in
                                  isolation, carrying the chunk-final state
                                  into the next chunk sequentially. Bounds
                                  peak memory to O(B*chunk*d_inner*d_state)
                                  instead of O(B*L*d_inner*d_state).

Both use only slice/cat/mul/add/exp — no custom CUDA kernels — so they run
on MPS, CUDA, and CPU identically.
"""

import torch


def _hillis_steele(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    h[t] = a[t]*h[t-1] + b[t], h[-1]=0, via sequential doubling.

    a, b : (B, L, D, N) — scan is over dim 1 (L).
    """
    L = a.shape[1]
    a_s, b_s = a, b
    step = 1
    while step < L:
        n_shift = L - step
        a_prev = a_s[:, :n_shift]
        b_prev = b_s[:, :n_shift]
        b_tail = a_s[:, step:] * b_prev + b_s[:, step:]
        a_tail = a_s[:, step:] * a_prev
        b_s = torch.cat([b_s[:, :step], b_tail], dim=1)
        a_s = torch.cat([a_s[:, :step], a_tail], dim=1)
        step *= 2
    return b_s


def selective_scan(
    u: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    u     : (Bsz, L, d_inner)   input
    delta : (Bsz, L, d_inner)   Delta, already softplus'd (positive)
    A     : (d_inner, d_state)  negative diagonal state matrix
    B     : (Bsz, L, d_state)   input-dependent
    C     : (Bsz, L, d_state)   input-dependent
    D     : (d_inner,) or None  optional skip connection (y += u * D)

    Returns y : (Bsz, L, d_inner)
    """
    dA  = torch.exp(delta.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0))   # (Bsz,L,d_inner,d_state)
    dBu = delta.unsqueeze(-1) * B.unsqueeze(2) * u.unsqueeze(-1)         # (Bsz,L,d_inner,d_state)
    h   = _hillis_steele(dA, dBu)                                       # (Bsz,L,d_inner,d_state)
    y   = (C.unsqueeze(2) * h).sum(-1)                                  # (Bsz,L,d_inner)
    if D is not None:
        y = y + u * D
    return y


def selective_scan_chunked(
    u: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor | None = None,
    chunk_size: int = 256,
) -> torch.Tensor:
    """
    Same recurrence as selective_scan, computed chunk-by-chunk along L to
    bound peak memory. Numerically identical to selective_scan (same fp32
    ops; only the batching of intermediate tensors differs). Handles any L,
    including L not evenly divisible by chunk_size (the last chunk is the
    remainder).
    """
    Bsz, L, _ = u.shape
    d_state = A.shape[-1]
    h_carry = u.new_zeros(Bsz, u.shape[-1], d_state)

    ys = []
    for start in range(0, L, chunk_size):
        end = min(start + chunk_size, L)
        u_c, delta_c = u[:, start:end], delta[:, start:end]
        B_c, C_c = B[:, start:end], C[:, start:end]

        dA_c  = torch.exp(delta_c.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0))  # (Bsz,c,d_inner,d_state)
        dBu_c = delta_c.unsqueeze(-1) * B_c.unsqueeze(2) * u_c.unsqueeze(-1)    # (Bsz,c,d_inner,d_state)

        # Fold the carried state from the previous chunk into this chunk's
        # first timestep (functional, not in-place, so autograd stays happy).
        first = dA_c[:, :1] * h_carry.unsqueeze(1) + dBu_c[:, :1]
        dBu_c = torch.cat([first, dBu_c[:, 1:]], dim=1)

        h_c = _hillis_steele(dA_c, dBu_c)                     # (Bsz,c,d_inner,d_state)
        y_c = (C_c.unsqueeze(2) * h_c).sum(-1)                # (Bsz,c,d_inner)
        ys.append(y_c)
        h_carry = h_c[:, -1]

    y = torch.cat(ys, dim=1)
    if D is not None:
        y = y + u * D
    return y


def _sequential_reference(
    u: torch.Tensor, delta: torch.Tensor, A: torch.Tensor,
    B: torch.Tensor, C: torch.Tensor, D: torch.Tensor | None = None,
) -> torch.Tensor:
    """Plain Python-loop reference, used only for equivalence tests/benchmarks."""
    Bsz, L, d_inner = u.shape
    d_state = A.shape[-1]
    h = u.new_zeros(Bsz, d_inner, d_state)
    ys = []
    for t in range(L):
        dt_t = delta[:, t, :]
        dA = torch.exp(dt_t.unsqueeze(-1) * A.unsqueeze(0))
        dB = dt_t.unsqueeze(-1) * B[:, t, :].unsqueeze(1)
        h = dA * h + dB * u[:, t, :].unsqueeze(-1)
        y_t = (C[:, t, :].unsqueeze(1) * h).sum(-1)
        ys.append(y_t)
    y = torch.stack(ys, dim=1)
    if D is not None:
        y = y + u * D
    return y


if __name__ == '__main__':
    # Task 0.7: benchmark sequential vs parallel vs chunked on the target device.
    import time

    def _setup_device() -> torch.device:
        if torch.cuda.is_available():
            return torch.device('cuda')
        if torch.backends.mps.is_available():
            return torch.device('mps')
        return torch.device('cpu')

    device = _setup_device()
    print(f'Device: {device}')

    torch.manual_seed(0)
    Bsz, L, d_inner, d_state = 256, 56, 128, 16
    u     = torch.randn(Bsz, L, d_inner, device=device)
    delta = torch.rand(Bsz, L, d_inner, device=device).abs() + 1e-3
    A     = -torch.rand(d_inner, d_state, device=device) - 0.1
    B     = torch.randn(Bsz, L, d_state, device=device)
    C     = torch.randn(Bsz, L, d_state, device=device)

    with torch.no_grad():
        y_seq = _sequential_reference(u, delta, A, B, C)
        y_par = selective_scan(u, delta, A, B, C)
        y_chk = selective_scan_chunked(u, delta, A, B, C, chunk_size=16)

    print('max|seq-par| =', (y_seq - y_par).abs().max().item())
    print('max|seq-chk| =', (y_seq - y_chk).abs().max().item())

    def _bench(fn, n_warmup=5, n_reps=20):
        with torch.no_grad():
            for _ in range(n_warmup):
                fn()
            if device.type == 'mps':
                torch.mps.synchronize()
            t0 = time.perf_counter()
            for _ in range(n_reps):
                fn()
            if device.type == 'mps':
                torch.mps.synchronize()
            return (time.perf_counter() - t0) / n_reps * 1000.0

    t_seq = _bench(lambda: _sequential_reference(u, delta, A, B, C))
    t_par = _bench(lambda: selective_scan(u, delta, A, B, C))
    t_chk = _bench(lambda: selective_scan_chunked(u, delta, A, B, C, chunk_size=16))

    print(f'sequential: {t_seq:.3f} ms/iter')
    print(f'parallel:   {t_par:.3f} ms/iter  (speedup {t_seq / t_par:.2f}x)')
    print(f'chunked16:  {t_chk:.3f} ms/iter  (speedup {t_seq / t_chk:.2f}x)')
