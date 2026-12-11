import pytest
import torch

from neuralstitches.geometry import FUNDAMENTAL_FORMS
from neuralstitches.network import DisplacementMLP


def spherical_cap(rad: float):
    """The surface R(x, y) = (x, y, sqrt(rad^2 - x^2 - y^2))."""

    def R(xy):
        z = torch.sqrt(rad**2 - (xy**2).sum(dim=1))
        return torch.cat([xy, z[:, None]], dim=1)

    return R


@pytest.mark.parametrize("forms", FUNDAMENTAL_FORMS.values(), ids=FUNDAMENTAL_FORMS.keys())
def test_spherical_cap(forms):
    rad = 2.0
    xy = torch.tensor([[0.0, 0.0], [0.3, -0.4], [1.0, 0.5], [-0.7, 1.1]], dtype=torch.float64)

    a, b = forms(spherical_cap(rad), xy)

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
    a, b = forms(spherical_cap(1.5), xy)
    torch.testing.assert_close(a, torch.eye(2, dtype=torch.float64), rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(b, -torch.eye(2, dtype=torch.float64) / 1.5, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("forms", FUNDAMENTAL_FORMS.values(), ids=FUNDAMENTAL_FORMS.keys())
def test_flat_initial_network(forms):
    surface = DisplacementMLP().double().surface(torch.zeros(1, dtype=torch.float64))
    a, b = forms(surface, torch.rand(5, 2, dtype=torch.float64))
    torch.testing.assert_close(a, torch.eye(2, dtype=torch.float64).expand(5, 2, 2))
    torch.testing.assert_close(b, torch.zeros(5, 2, 2, dtype=torch.float64))


@pytest.mark.parametrize("forms", FUNDAMENTAL_FORMS.values(), ids=FUNDAMENTAL_FORMS.keys())
def test_parameter_gradient_matches_finite_difference(forms):
    torch.manual_seed(0)
    model = DisplacementMLP(zero_last_layer=False).double()
    xy = torch.rand(16, 2, dtype=torch.float64)
    surface = model.surface(torch.rand(1, dtype=torch.float64))
    weights = torch.rand(16, 2, 2, dtype=torch.float64)
    params = [p for p in model.parameters()]
    direction = [torch.randn_like(p) for p in params]

    def loss():
        a, b = forms(surface, xy)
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
