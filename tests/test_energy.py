import torch

from energy import compute_thin_shell_energy_density
from network import DisplacementMLP


def test_flat_matching_reference_has_zero_energy():
    xy = torch.rand(8, 2)
    u = compute_thin_shell_energy_density(
        DisplacementMLP(), xy, torch.zeros(1), a0=torch.eye(2), b0=torch.zeros(2, 2), h=0.1, nu=0.3
    )
    assert u.shape == (8,)
    assert torch.all(u == 0)


def test_flat_with_curved_reference():
    # flat surface (a = a0 = I, b = 0), b0 = -diag(k, k): only bending energy.
    # a0^{-1}(b - b0) = k I  ->  tr = 2k, tr(M^2) = 2k^2
    k, h, nu, young = 0.7, 0.2, 0.3, 2.0
    b0 = -k * torch.eye(2)
    u = compute_thin_shell_energy_density(
        DisplacementMLP(), torch.rand(8, 2), torch.zeros(1), torch.eye(2), b0, h, nu, young
    )
    norm_sq = young / (1 + nu) * (nu / (1 - nu) * (2 * k) ** 2 + 2 * k**2)
    expected = 0.5 * h**3 / 12 * norm_sq
    torch.testing.assert_close(u, torch.full((8,), expected), rtol=1e-5, atol=0)


def test_energy_is_differentiable_wrt_parameters():
    model = DisplacementMLP(zero_last_layer=False)
    u = compute_thin_shell_energy_density(
        model, torch.rand(8, 2), torch.zeros(1), torch.eye(2), torch.zeros(2, 2), h=0.1, nu=0.3
    )
    u.mean().backward()
    # the last bias is a rigid translation of the whole surface: no effect on the energy
    for name, p in model.named_parameters():
        assert (p.grad is None) == (name == "out.bias")
