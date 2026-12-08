"""
Device selection, autocast, and torch.compile helpers shared by all SSM models.

Centralizes what SSMGlobalBase used to do inline (cuda > mps > cpu selection)
so Phase-0 MPS integration work (autocast, compile) has one place to live.
"""

import contextlib
import logging
import os

import torch

logger = logging.getLogger(__name__)

# MPS lacks kernels for a handful of ops (e.g. some sparse paths); falling
# back to CPU for just those ops is far cheaper than failing the whole run.
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')


# Env var that forces the device for every SSMGlobalBase model (and, through
# tests/conftest.py, hides MPS from the test suite).  Unset = the historical
# cuda > mps > cpu choice.  Used to keep side jobs (smoke runs, inference
# analyses) off the GPU while a batch is training on it.
DEVICE_ENV = 'M5_DEVICE'
_DEVICES = ('cpu', 'mps', 'cuda')


def forced_device() -> 'str | None':
    """The device named by $M5_DEVICE, or None when unset/empty."""
    name = os.environ.get(DEVICE_ENV, '').strip().lower()
    if not name:
        return None
    if name not in _DEVICES:
        raise ValueError(f'{DEVICE_ENV} must be one of {_DEVICES}, got {name!r}')
    # Refuse rather than silently fall back to another device.
    if name == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError(f'{DEVICE_ENV}=cuda but CUDA is not available')
    if name == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError(f'{DEVICE_ENV}=mps but MPS is not available')
    return name


def setup_device() -> torch.device:
    """$M5_DEVICE if set; else cuda > mps > cpu (the previous inline selection
    in ssm_base.py)."""
    forced = forced_device()
    if forced is not None:
        return torch.device(forced)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


@contextlib.contextmanager
def autocast_ctx(device: torch.device, enabled: bool = True):
    """
    Mixed-precision context for the given device. No-op when disabled or on
    a device/torch build without autocast support (never raises).

    The selective scan internally upcasts its own math to fp32 regardless of
    this context (see mps_selective_scan.py) — autocast only affects the
    surrounding linear/conv layers.
    """
    if not enabled:
        yield
        return
    try:
        if device.type == 'cuda':
            with torch.autocast(device_type='cuda', dtype=torch.float16):
                yield
        elif device.type == 'mps':
            with torch.autocast(device_type='mps', dtype=torch.float16):
                yield
        else:
            with torch.autocast(device_type='cpu', dtype=torch.bfloat16):
                yield
    except RuntimeError as e:
        logger.warning(f'autocast unavailable on {device.type} ({e}); running fp32')
        yield


def try_compile(model: torch.nn.Module, enabled: bool = True,
                probe_input: 'torch.Tensor | None' = None) -> torch.nn.Module:
    """
    Wrap `model` with torch.compile, falling back inductor -> aot_eager ->
    eager. `enabled=False` (default) returns the model untouched.

    Pass `probe_input` (a representative batch) to force compilation inside
    the try/except so a failing backend actually falls back. Without it
    compilation is deferred to the first real forward pass and this function
    cannot honour its fallback contract.
    """
    if not enabled:
        return model
    for backend in ('inductor', 'aot_eager'):
        try:
            compiled = torch.compile(model, backend=backend)
            if probe_input is not None:
                # torch.compile is LAZY: it returns a wrapper and compiles on
                # the first forward. Without a probe the try/except here
                # catches nothing and a backend that cannot build (inductor on
                # MPS, on this box) crashes the first training batch instead of
                # falling back -- contradicting this function's contract.
                with torch.no_grad():
                    compiled(probe_input)
            else:
                logger.warning(
                    'try_compile called without probe_input: compilation is '
                    'lazy, so backend failures will surface on the first '
                    'forward pass rather than falling back here.'
                )
            return compiled
        except Exception as e:
            logger.warning(f'torch.compile backend={backend} failed: '
                           f'{type(e).__name__}: {str(e)[:120]}; trying next')
    logger.warning('torch.compile failed for all backends; running eager')
    return model
