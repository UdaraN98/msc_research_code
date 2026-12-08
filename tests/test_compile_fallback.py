"""
try_compile must actually fall back, not defer the failure.

torch.compile is lazy: it returns a wrapper and compiles on the first forward.
The original try/except therefore caught nothing, and its docstring claim that
compilation failures "degrade to the eager model rather than crashing
training" was false. On this machine inductor cannot build for MPS, so
`train.compile: true` would have crashed the first training batch.
"""
import pytest
import torch
import torch.nn as nn

from m5_baselines.device import try_compile


class _Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 3)

    def forward(self, x):
        return self.fc(x)


class TestTryCompile:
    def test_disabled_returns_model_untouched(self):
        n = _Net()
        assert try_compile(n, enabled=False) is n

    def test_probe_makes_the_result_usable(self):
        """Whatever backend survives, the returned model must run."""
        n = _Net()
        probe = torch.randn(2, 4)
        out = try_compile(n, enabled=True, probe_input=probe)
        with torch.no_grad():
            y = out(probe)
        assert y.shape == (2, 3)

    def test_warns_when_no_probe_given(self, caplog):
        import logging
        with caplog.at_level(logging.WARNING):
            try_compile(_Net(), enabled=True)
        assert 'lazy' in caplog.text.lower()

    def test_falls_back_when_every_backend_fails(self, monkeypatch, caplog):
        import logging
        import m5_baselines.device as dev

        def _boom(model, backend=None):
            raise RuntimeError(f'{backend} unavailable')
        monkeypatch.setattr(dev.torch, 'compile', _boom)

        n = _Net()
        with caplog.at_level(logging.WARNING):
            out = try_compile(n, enabled=True, probe_input=torch.randn(2, 4))
        assert out is n, 'must return the eager model when all backends fail'
        assert 'running eager' in caplog.text

    def test_lazy_failure_is_caught_by_the_probe(self, monkeypatch):
        """The exact regression: backend builds, then explodes on first call."""
        import m5_baselines.device as dev

        class _LazyBomb(nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner
            def forward(self, *a, **k):
                raise RuntimeError('InductorError: failed to compile')

        calls = {'n': 0}
        def _fake_compile(model, backend=None):
            calls['n'] += 1
            if backend == 'inductor':
                return _LazyBomb(model)      # builds fine, fails on use
            return model
        monkeypatch.setattr(dev.torch, 'compile', _fake_compile)

        n = _Net()
        out = try_compile(n, enabled=True, probe_input=torch.randn(2, 4))
        assert calls['n'] == 2, 'should have tried inductor then aot_eager'
        with torch.no_grad():
            assert out(torch.randn(2, 4)).shape == (2, 3)


class TestForcedDevice:
    """$M5_DEVICE overrides the cuda > mps > cpu choice; unset changes nothing."""

    def test_env_forces_cpu(self, monkeypatch):
        from m5_baselines import device
        monkeypatch.setenv('M5_DEVICE', 'cpu')
        assert device.setup_device().type == 'cpu'

    def test_unset_keeps_default_order(self, monkeypatch):
        from m5_baselines import device
        monkeypatch.delenv('M5_DEVICE', raising=False)
        want = ('cuda' if torch.cuda.is_available()
                else 'mps' if torch.backends.mps.is_available() else 'cpu')
        assert device.setup_device().type == want

    def test_unknown_value_is_loud(self, monkeypatch):
        import pytest
        from m5_baselines import device
        monkeypatch.setenv('M5_DEVICE', 'tpu')
        with pytest.raises(ValueError, match='M5_DEVICE'):
            device.setup_device()
