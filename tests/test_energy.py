import torch

from neuralstitches.energy import KnitShellMaterial, compute_thin_shell_energy_density, interpolate_pattern, lookup_pattern
from neuralstitches.network import DisplacementMLP


def test_flat_matching_reference_has_zero_energy():
    xy = torch.rand(8, 2)
    u = compute_thin_shell_energy_density(
        DisplacementMLP().surface(torch.zeros(1)), xy, a0=torch.eye(2), b0=torch.zeros(2, 2), h=0.1, nu=0.3
    )
    assert u.shape == (8,)
    assert torch.all(u == 0)


def test_flat_with_curved_reference():
    # flat surface (a = a0 = I, b = 0), b0 = -diag(k, k): only bending energy.
    # a0^{-1}(b - b0) = k I  ->  tr = 2k, tr(M^2) = 2k^2
    k, h, nu, young = 0.7, 0.2, 0.3, 2.0
    b0 = -k * torch.eye(2)
    u = compute_thin_shell_energy_density(
        DisplacementMLP().surface(torch.zeros(1)), torch.rand(8, 2), torch.eye(2), b0, h, nu, young
    )
    norm_sq = young / (1 + nu) * (nu / (1 - nu) * (2 * k) ** 2 + 2 * k**2)
    expected = 0.5 * h**3 / 12 * norm_sq
    torch.testing.assert_close(u, torch.full((8,), expected), rtol=1e-5, atol=0)


def test_energy_is_differentiable_wrt_parameters():
    model = DisplacementMLP(zero_last_layer=False)
    u = compute_thin_shell_energy_density(
        model.surface(torch.zeros(1)), torch.rand(8, 2), torch.eye(2), torch.zeros(2, 2), h=0.1, nu=0.3
    )
    u.mean().backward()
    # the last bias is a rigid translation of the whole surface: no effect on the energy
    for name, p in model.named_parameters():
        assert (p.grad is None) == (name == "out.bias")


def test_lookup_pattern_returns_the_cell_value():
    pattern = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])  # (Ny = 2, Nx = 3)
    xy = torch.tensor([[0.1, 0.1], [0.9, 0.9], [1.0, 0.1], [2.5, 0.1], [0.5, 1.5], [2.9, 1.9], [-1.0, 5.0], [9.0, 0.5]])
    s = lookup_pattern(pattern, xy)
    # cell edges are sharp; points outside the domain take the nearest cell
    torch.testing.assert_close(s, torch.tensor([1.0, 1.0, 2.0, 3.0, 4.0, 6.0, 4.0, 3.0]))


def test_knit_energy_constant_pattern():
    h, nu, young = 0.2, 0.3, 2.0
    energy = KnitShellMaterial(h, nu, young)
    pattern = torch.ones(3, 4)
    xy = torch.rand(8, 2) * torch.tensor([4.0, 3.0])
    u = energy.compute_energy_density(DisplacementMLP(pattern_dim=12), xy, pattern)
    # s = 1: a0^{-1}(b - b0) = diag(1, -1) -> tr = 0, tr(M^2) = 2
    norm_sq = young / (1 + nu) * 2
    torch.testing.assert_close(u, torch.full((8,), 0.5 * h**3 / 12 * norm_sq), rtol=1e-5, atol=0)


def test_pattern_is_a_constant_network_input():
    # a network whose output depends only on the (fixed, whole) pattern, not on xy: the
    # surface is flat in xy, so the energy equals that of the zero-displacement network
    class DependsOnPatternOnly(DisplacementMLP):
        def forward(self, xy, pattern):
            z = pattern.sum().expand(xy.shape[0])
            zeros = torch.zeros_like(z)
            return torch.stack([zeros, zeros, z], dim=1)

    pattern = torch.linspace(-1, 1, 12).reshape(3, 4)
    xy = torch.rand(8, 2) * torch.tensor([4.0, 3.0])
    energy = KnitShellMaterial()
    u = energy.compute_energy_density(DependsOnPatternOnly(pattern_dim=12), xy, pattern)
    u_flat = energy.compute_energy_density(DisplacementMLP(pattern_dim=12), xy, pattern)
    assert u_flat.abs().min() > 0
    torch.testing.assert_close(u, u_flat)


def test_pattern_receives_gradient():
    pattern = torch.rand(3, 4, requires_grad=True)
    model = DisplacementMLP(pattern_dim=12, zero_last_layer=False)
    KnitShellMaterial().compute_energy_density(model, torch.rand(8, 2) * 3, pattern).mean().backward()
    assert pattern.grad is not None and pattern.grad.abs().sum() > 0


def test_lookup_pattern_cell_size():
    pattern = torch.arange(12.0).reshape(3, 4)
    # cells are 2 wide and 3 tall: the value at (x, y) is the unit-cell value at (x / 2, y / 3)
    xy = torch.tensor([[1.0, 1.0], [2.5, 4.0], [7.0, 0.5]])
    torch.testing.assert_close(
        lookup_pattern(pattern, xy, (2.0, 3.0)), lookup_pattern(pattern, xy / torch.tensor([2.0, 3.0]))
    )


def test_total_energy_scales_with_stitch_size_and_kappa():
    model, pattern = DisplacementMLP(pattern_dim=12), torch.ones(3, 4)
    xy = torch.rand(8, 2) * 3
    a = KnitShellMaterial(dx=1.0, dy=1.0).compute_total_energy(model, xy, pattern)
    b = KnitShellMaterial(dx=1.4, dy=1.2).compute_total_energy(model, xy, pattern)
    torch.testing.assert_close(b, a * 1.4 * 1.2)

    # flat sheet, constant s: bending only, so the energy is quadratic in kappa
    half = KnitShellMaterial(kappa=0.5).compute_total_energy(model, xy, pattern)
    full = KnitShellMaterial(kappa=1.0).compute_total_energy(model, xy, pattern)
    torch.testing.assert_close(half, full / 4)


def test_stretching_and_bending_terms_add_up_to_the_density():
    # flat network on a curved reference: no stretching, only bending
    energy, model, pattern = KnitShellMaterial(), DisplacementMLP(pattern_dim=12), torch.ones(3, 4)
    xy = torch.rand(8, 2) * 3
    stretching, bending = energy.compute_energy_terms(model, xy, pattern)
    assert torch.all(stretching == 0) and torch.all(bending > 0)
    torch.testing.assert_close(stretching + bending, energy.compute_energy_density(model, xy, pattern))


def test_interpolate_pattern_is_bilinear_between_cell_centers():
    # value = column center x_c = i + 0.5, linear in x between centers; clamped at the borders
    pattern = torch.arange(4).float().add(0.5).expand(3, 4).contiguous()
    xy = torch.tensor([[0.5, 1.0], [1.25, 2.0], [2.9, 0.1], [0.1, 1.0], [3.9, 1.0]])
    torch.testing.assert_close(interpolate_pattern(pattern, xy), torch.tensor([0.5, 1.25, 2.9, 0.5, 3.5]))


def test_interpolate_pattern_cell_size():
    pattern = torch.arange(12.0).reshape(3, 4)
    xy = torch.tensor([[1.0, 1.0], [2.5, 4.0], [7.0, 0.5]])
    torch.testing.assert_close(
        interpolate_pattern(pattern, xy, (2.0, 3.0)), interpolate_pattern(pattern, xy / torch.tensor([2.0, 3.0]))
    )


def test_interpolate_flag_only_changes_the_blend_near_cell_edges():
    pattern = torch.tensor([[-1.0, -1.0, 1.0, 1.0]])  # knit, knit, purl, purl
    xy = torch.tensor([[0.4, 0.5], [2.0, 0.5], [3.6, 0.5]])  # inside a block, on the knit/purl edge, inside a block
    sharp = KnitShellMaterial(dx=1.0, dy=1.0).stitch_values(pattern, xy)
    blended = KnitShellMaterial(dx=1.0, dy=1.0, interpolate=True).stitch_values(pattern, xy)
    torch.testing.assert_close(sharp, torch.tensor([-1.0, 1.0, 1.0]))
    torch.testing.assert_close(blended, torch.tensor([-1.0, 0.0, 1.0]))


def test_batched_energies_match_the_one_pattern_at_a_time_loop():
    torch.manual_seed(0)
    patterns = torch.rand(3, 4, 5, dtype=torch.float64) * 2 - 1
    material = KnitShellMaterial(kappa=1.0)
    model = DisplacementMLP(pattern_dim=20, domain_size=material.domain_size(Nx=5, Ny=4), zero_last_layer=False).double()
    xy = torch.rand(40, 2, dtype=torch.float64) * torch.tensor(material.domain_size(Nx=5, Ny=4), dtype=torch.float64)

    batched = material.compute_total_energies(model, xy, patterns)
    loop = torch.stack([material.compute_total_energy(model, xy, p) for p in patterns])
    assert batched.shape == (3,)
    assert torch.allclose(batched, loop, rtol=1e-10)

    # the gradients w.r.t. the network weights agree too
    # (the last bias, a constant offset of the surface, has no gradient: the energy only sees derivatives)
    params = list(model.parameters())
    grads = torch.autograd.grad(batched.mean(), params, retain_graph=True, allow_unused=True)
    loop_grads = torch.autograd.grad(loop.mean(), params, allow_unused=True)
    for g, lg in zip(grads, loop_grads):
        assert (g is None) == (lg is None)
        if g is not None:
            assert torch.allclose(g, lg, rtol=1e-8, atol=1e-12)


def test_measure_energy_terms_matches_the_training_energy_and_does_not_depend_on_the_chunking():
    torch.manual_seed(0)
    pattern = torch.rand(4, 5, dtype=torch.float64) * 2 - 1
    material = KnitShellMaterial(kappa=1.0)
    size = material.domain_size(Nx=5, Ny=4)
    model = DisplacementMLP(pattern_dim=20, domain_size=size, zero_last_layer=False).double()
    xy = torch.rand(50, 2, dtype=torch.float64) * torch.tensor(size, dtype=torch.float64)

    stretching, bending = material.measure_energy_terms(model, xy, pattern, chunk=7)
    assert abs(stretching + bending - material.compute_total_energy(model, xy, pattern).item()) < 1e-10
    other = material.measure_energy_terms(model, xy, pattern, chunk=13)
    assert abs(other[0] - stretching) < 1e-10 and abs(other[1] - bending) < 1e-10
