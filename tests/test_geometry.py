import pytest
import torch

from geometry import FUNDAMENTAL_FORMS
from network import DisplacementMLP


class SphericalCap:
    """Fake 'network': displacement making R(x, y) = (x, y, sqrt(rad^2 - x^2 - y^2))."""

    def __init__(self, rad: float):
        self.rad = rad

    def __call__(self, xy, pattern):
        z = torch.sqrt(self.rad**2 - (xy**2).sum(dim=1))
        return torch.stack([torch.zeros_like(z), torch.zeros_like(z), z], dim=1)


@pytest.mark.parametrize("forms", FUNDAMENTAL_FORMS.values(), ids=FUNDAMENTAL_FORMS.keys())
def test_spherical_cap(forms):
    rad = 2.0
    xy = torch.tensor([[0.0, 0.0], [0.3, -0.4], [1.0, 0.5], [-0.7, 1.1]], dtype=torch.float64)
    pattern = torch.zeros(1, dtype=torch.float64)

    a, b = forms(SphericalCap(rad), xy, pattern)

    # Closed forms for a sphere of radius rad, outward unit normal:
    #   a_ab = delta_ab + x_a x_b / z^2,   b_ab = -a_ab / rad
    z = torch.sqrt(rad**2 - (xy**2).sum(dim=1))
    a_expected = torch.eye(2, dtype=torch.float64) + xy[:, :, None] * xy[:, None, :] / z[:, None, None] ** 2
    b_expected = -a_expected / rad

    torch.testing.assert_close(a, a_expected, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(b, b_expected, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("forms", FUNDAMENTAL_FORMS.values(), ids=FUNDAMENTAL_FORMS.keys())
def test_single_point(forms):
    xy = torch.tensor([0.0, 0.0], dtype=torch.float64)
    a, b = forms(SphericalCap(1.5), xy, torch.zeros(1, dtype=torch.float64))
    torch.testing.assert_close(a, torch.eye(2, dtype=torch.float64), rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(b, -torch.eye(2, dtype=torch.float64) / 1.5, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("forms", FUNDAMENTAL_FORMS.values(), ids=FUNDAMENTAL_FORMS.keys())
def test_flat_initial_network(forms):
    a, b = forms(DisplacementMLP(), torch.rand(5, 2), torch.zeros(1))
    torch.testing.assert_close(a, torch.eye(2).expand(5, 2, 2))
    torch.testing.assert_close(b, torch.zeros(5, 2, 2))


@pytest.mark.parametrize("forms", FUNDAMENTAL_FORMS.values(), ids=FUNDAMENTAL_FORMS.keys())
def test_parameter_gradient_matches_finite_difference(forms):
    torch.manual_seed(0)
    model = DisplacementMLP(zero_last_layer=False).double()
    xy = torch.rand(16, 2, dtype=torch.float64)
    pattern = torch.rand(16, 1, dtype=torch.float64)
    weights = torch.rand(16, 2, 2, dtype=torch.float64)
    params = [p for p in model.parameters()]
    direction = [torch.randn_like(p) for p in params]

    def loss():
        a, b = forms(model, xy, pattern)
        return (a * weights).sum() + (b * weights).sum()

    grads = torch.autograd.grad(loss(), params, allow_unused=True)
    directional = sum((g * d).sum() for g, d in zip(grads, direction) if g is not None)

    def shifted(eps):
        with torch.no_grad():
            for p, d in zip(params, direction):
                p.add_(eps * d)
        value = loss().item()
        with torch.no_grad():
            for p, d in zip(params, direction):
                p.sub_(eps * d)
        return value

    eps = 1e-5
    finite_difference = (shifted(eps) - shifted(-eps)) / (2 * eps)
    tolerance = 1e-6 if forms is FUNDAMENTAL_FORMS["autograd"] else 1e-4  # finite-difference forms are noisier
    assert abs(directional.item() - finite_difference) < tolerance * max(1.0, abs(finite_difference))
