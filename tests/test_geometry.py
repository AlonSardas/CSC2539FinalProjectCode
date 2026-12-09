import torch

from geometry import compute_fundamental_forms
from network import DisplacementMLP


class SphericalCap:
    """Fake 'network': displacement making R(x, y) = (x, y, sqrt(rad^2 - x^2 - y^2))."""

    def __init__(self, rad: float):
        self.rad = rad

    def __call__(self, xy, pattern):
        z = torch.sqrt(self.rad**2 - (xy**2).sum(dim=1))
        return torch.stack([torch.zeros_like(z), torch.zeros_like(z), z], dim=1)


def test_spherical_cap():
    rad = 2.0
    xy = torch.tensor([[0.0, 0.0], [0.3, -0.4], [1.0, 0.5], [-0.7, 1.1]], dtype=torch.float64)
    pattern = torch.zeros(1, dtype=torch.float64)

    a, b = compute_fundamental_forms(SphericalCap(rad), xy, pattern)

    # Closed forms for a sphere of radius rad, outward unit normal:
    #   a_ab = delta_ab + x_a x_b / z^2,   b_ab = -a_ab / rad
    z = torch.sqrt(rad**2 - (xy**2).sum(dim=1))
    a_expected = torch.eye(2, dtype=torch.float64) + xy[:, :, None] * xy[:, None, :] / z[:, None, None] ** 2
    b_expected = -a_expected / rad

    torch.testing.assert_close(a, a_expected)
    torch.testing.assert_close(b, b_expected)


def test_single_point():
    xy = torch.tensor([0.0, 0.0], dtype=torch.float64)
    a, b = compute_fundamental_forms(SphericalCap(1.5), xy, torch.zeros(1, dtype=torch.float64))
    torch.testing.assert_close(a, torch.eye(2, dtype=torch.float64))
    torch.testing.assert_close(b, -torch.eye(2, dtype=torch.float64) / 1.5)


def test_flat_initial_network():
    a, b = compute_fundamental_forms(DisplacementMLP(), torch.rand(5, 2), torch.zeros(1))
    torch.testing.assert_close(a, torch.eye(2).expand(5, 2, 2))
    torch.testing.assert_close(b, torch.zeros(5, 2, 2))
