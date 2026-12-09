"""Test-session setup.

M5_DEVICE=cpu keeps the whole suite off the GPU: SSMGlobalBase models pick it
up through m5_baselines.device.setup_device, and here MPS is hidden from the
tests that probe torch.backends.mps directly.  Unset = previous behaviour.
"""
import os

import torch

if os.environ.get('M5_DEVICE', '').strip().lower() == 'cpu':
    torch.backends.mps.is_available = lambda: False
