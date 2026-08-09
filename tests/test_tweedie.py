"""Unit tests for the Tweedie NLL loss in m5_baselines/losses.py."""
import pytest
import torch
from m5_baselines.losses import tweedie_nll, tweedie_nll_full


def _cpu_or_mps():
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


class TestTweedieGradientSign:
    """dL/dz must be strongly negative when y > 0 and z << 0."""

    def test_gradient_negative_when_y_positive_z_very_small(self):
        z = torch.tensor([-20.0], requires_grad=True)
        y = torch.tensor([5.0])
        loss = tweedie_nll(z, y, p=1.3)
        loss.backward()
        assert z.grad is not None
        assert z.grad.item() < -1e-3, (
            f"Expected strongly negative gradient, got {z.grad.item()}"
        )

    def test_gradient_positive_when_y_zero(self):
        """When y=0 the gradient should push z toward -inf (positive gradient)."""
        z = torch.tensor([0.0], requires_grad=True)
        y = torch.tensor([0.0])
        loss = tweedie_nll(z, y, p=1.3)
        loss.backward()
        assert z.grad.item() > 0


class TestTweedieNumericalStability:
    """No NaN or Inf for extreme z and large y across p values."""

    @pytest.mark.parametrize("p", [1.1, 1.5])
    def test_no_nan_inf(self, p):
        torch.manual_seed(0)
        z = torch.linspace(-30.0, 15.0, 200)
        y = torch.rand(200) * 500.0
        loss = tweedie_nll(z, y, p=p)
        assert torch.isfinite(loss), (
            f"Non-finite loss {loss.item()} for p={p}"
        )

    @pytest.mark.parametrize("p", [1.1, 1.5])
    def test_per_element_no_nan(self, p):
        z = torch.linspace(-30.0, 15.0, 50)
        y = torch.zeros(50)  # all zeros (zero-inflated case)
        per_el = tweedie_nll_full(z, y, p=p)
        assert not torch.any(torch.isnan(per_el))
        assert not torch.any(torch.isinf(per_el))


class TestTweediePLimit:
    """
    For fixed (z, y), loss ordering should differ between p close to 1 vs p close to 2.
    This exercises both branches of the formula and checks the p parameter is used.
    """

    def test_p_changes_loss_value(self):
        z = torch.tensor([0.5, -1.0, 2.0])
        y = torch.tensor([1.0,  2.0, 0.0])
        l1 = tweedie_nll(z, y, p=1.01).item()
        l2 = tweedie_nll(z, y, p=1.9).item()
        assert l1 != pytest.approx(l2, rel=1e-3), (
            "Loss should differ between p=1.01 and p=1.9"
        )

    def test_p_is_actually_used(self):
        z = torch.ones(10) * 0.3
        y = torch.ones(10) * 2.0
        losses = [tweedie_nll(z, y, p=p).item() for p in [1.1, 1.3, 1.5, 1.8]]
        assert len(set(round(l, 6) for l in losses)) > 1, (
            "Loss should vary across p values"
        )


class TestTweedieMPSSafe:
    """Run on MPS (Apple Silicon) without dtype errors."""

    def test_mps_float32_no_error(self):
        device = _cpu_or_mps()
        z = torch.linspace(-5.0, 5.0, 32, dtype=torch.float32, device=device)
        y = torch.rand(32, dtype=torch.float32, device=device) * 10.0
        loss = tweedie_nll(z, y, p=1.3)
        assert torch.isfinite(loss.cpu())

    def test_mps_backward_no_error(self):
        device = _cpu_or_mps()
        z = torch.randn(16, 28, dtype=torch.float32, device=device, requires_grad=True)
        y = torch.rand(16, 28, dtype=torch.float32, device=device)
        loss = tweedie_nll(z, y, p=1.5)
        loss.backward()
        assert z.grad is not None
        assert torch.isfinite(z.grad).all()
