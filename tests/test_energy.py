import torch

from energy import KnitEnergy, compute_thin_shell_energy_density, interpolate_pattern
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


def test_interpolate_pattern_bilinear_ramp():
    # value = column center x_c = i + 0.5 -> exactly linear in x between centers
    pattern = torch.arange(4).float().add(0.5).expand(3, 4).contiguous()
    xy = torch.tensor([[0.5, 1.0], [1.25, 2.0], [2.9, 0.1], [0.1, 1.0], [3.9, 1.0]])
    s = interpolate_pattern(pattern, xy)
    torch.testing.assert_close(s, torch.tensor([0.5, 1.25, 2.9, 0.5, 3.5]))  # border clamped


def test_knit_energy_constant_pattern():
    h, nu, young = 0.2, 0.3, 2.0
    energy = KnitEnergy(h, nu, young)
    pattern = torch.ones(3, 4)
    xy = torch.rand(8, 2) * torch.tensor([4.0, 3.0])
    u = energy.compute_energy_density(DisplacementMLP(), xy, pattern)
    # s = 1: a0^{-1}(b - b0) = diag(1, -1) -> tr = 0, tr(M^2) = 2
    norm_sq = young / (1 + nu) * 2
    torch.testing.assert_close(u, torch.full((8,), 0.5 * h**3 / 12 * norm_sq), rtol=1e-5, atol=0)


def test_pattern_value_is_constant_for_the_geometry():
    # surface z = s with s the model's pattern input: derivatives are taken w.r.t.
    # xy at fixed s, so the geometry is flat and the energy equals that of a flat network
    class ZFromPattern:
        def __call__(self, xy, pattern):
            zeros = torch.zeros_like(pattern[:, 0])
            return torch.stack([zeros, zeros, pattern[:, 0]], dim=1)

    pattern = torch.linspace(-1, 1, 12).reshape(3, 4)
    xy = torch.rand(8, 2) * torch.tensor([4.0, 3.0])
    energy = KnitEnergy()
    u = energy.compute_energy_density(ZFromPattern(), xy, pattern)
    u_flat = energy.compute_energy_density(DisplacementMLP(), xy, pattern)
    assert u_flat.abs().min() > 0
    torch.testing.assert_close(u, u_flat)


def test_pattern_receives_gradient():
    pattern = torch.rand(3, 4, requires_grad=True)
    model = DisplacementMLP(zero_last_layer=False)
    KnitEnergy().compute_energy_density(model, torch.rand(8, 2) * 3, pattern).mean().backward()
    assert pattern.grad is not None and pattern.grad.abs().sum() > 0


def test_interpolate_pattern_cell_size():
    pattern = torch.arange(4).float().add(0.5).expand(3, 4).contiguous()
    # cells are 2 wide: the value at x is the 1-wide result at x / 2
    xy = torch.tensor([[1.0, 1.0], [2.5, 4.0], [7.0, 0.5]])
    torch.testing.assert_close(
        interpolate_pattern(pattern, xy, (2.0, 3.0)), interpolate_pattern(pattern, xy / torch.tensor([2.0, 3.0]))
    )


def test_total_energy_scales_with_stitch_size_and_kappa():
    model, pattern = DisplacementMLP(), torch.ones(3, 4)
    xy = torch.rand(8, 2) * 3
    a = KnitEnergy(dx=1.0, dy=1.0).compute_total_energy(model, xy, pattern)
    b = KnitEnergy(dx=1.4, dy=1.2).compute_total_energy(model, xy, pattern)
    torch.testing.assert_close(b, a * 1.4 * 1.2)

    # flat sheet, constant s: bending only, so the energy is quadratic in kappa
    half = KnitEnergy(kappa=0.5).compute_total_energy(model, xy, pattern)
    full = KnitEnergy(kappa=1.0).compute_total_energy(model, xy, pattern)
    torch.testing.assert_close(half, full / 4)


def test_stretching_and_bending_terms_add_up_to_the_density():
    # flat network on a curved reference: no stretching, only bending
    energy, model, pattern = KnitEnergy(), DisplacementMLP(), torch.ones(3, 4)
    xy = torch.rand(8, 2) * 3
    stretching, bending = energy.compute_energy_terms(model, xy, pattern)
    assert torch.all(stretching == 0) and torch.all(bending > 0)
    torch.testing.assert_close(stretching + bending, energy.compute_energy_density(model, xy, pattern))
