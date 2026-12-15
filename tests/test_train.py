import torch

from neuralstitches.energy import KnitShellMaterial
from neuralstitches.network import DisplacementMLP
from neuralstitches.train import train_single_pattern


def test_adam_ramp_grows_kappa_in_stages_and_snapshots_each_stage():
    pattern = torch.ones(2, 3)
    energy = KnitShellMaterial(kappa=1.0)
    model = DisplacementMLP(pattern_dim=0, domain_size=energy.domain_size(Nx=pattern.shape[1], Ny=pattern.shape[0]), zero_last_layer=False)
    snapshots = []
    _, history = train_single_pattern(pattern, energy, n_steps=6, batch_size=8, ramp=3, model=model, snapshots=snapshots, log_every=100)
    assert len(history) == 6
    assert [s["epoch"] for s in snapshots] == [0, 2, 4, 6]
    assert [round(s["kappa"], 3) for s in snapshots] == [0.333, 0.333, 0.667, 1.0]
    assert energy.kappa == 1.0  # restored


def test_adam_snapshot_every_without_a_ramp():
    pattern = torch.ones(2, 3)
    energy = KnitShellMaterial(kappa=1.0)
    model = DisplacementMLP(pattern_dim=0, domain_size=energy.domain_size(Nx=pattern.shape[1], Ny=pattern.shape[0]), zero_last_layer=False)
    snapshots = []
    train_single_pattern(pattern, energy, n_steps=6, batch_size=8, model=model, snapshots=snapshots, snapshot_every=2, log_every=100)
    assert [s["epoch"] for s in snapshots] == [0, 2, 4, 6]
    assert all(s["kappa"] == 1.0 for s in snapshots)


def test_the_tilt_penalty_sees_only_the_direction_of_the_mean_normal_not_the_curvature():
    import math

    from neuralstitches.geometry import mean_unit_normal
    from neuralstitches.train import rigid_mode_penalty

    class Bowl(torch.nn.Module):  # u = R(angle) (x, y, z_bowl) - (x, y, 0) about the x axis: a curved surface, tilted by `angle`
        def __init__(self, angle):
            super().__init__()
            self.angle = angle

        def forward(self, xy, pattern):
            x, y = xy[:, 0] - 1, xy[:, 1] - 1
            z = 0.8 * (x ** 2 + y ** 2)
            c, s = math.cos(self.angle), math.sin(self.angle)
            p = torch.stack([x, c * y - s * z, s * y + c * z], 1)
            return p - torch.stack([x, y, torch.zeros_like(x)], 1) + 0 * pattern.sum()

        def surface(self, pattern):
            return lambda xy: torch.cat([xy, torch.zeros_like(xy[:, :1])], 1) + self(xy, pattern)

    side = (torch.arange(60, dtype=torch.float64) + 0.5) / 60 * 2  # a grid symmetric about the bowl's centre (1, 1)
    xy = torch.cartesian_prod(side, side)
    pattern = torch.zeros(1, dtype=torch.float64)
    flat_bowl = Bowl(0.0)
    assert mean_unit_normal(flat_bowl.surface(pattern), xy).norm() < 0.95  # curved: the mean unit normal is clearly shorter than 1
    assert rigid_mode_penalty(flat_bowl, pattern, xy, 0.0, 1.0).item() < 1e-12  # but it faces z, so no tilt penalty
    angle = 0.3
    tilted = rigid_mode_penalty(Bowl(angle), pattern, xy, 0.0, 1.0).item()
    assert abs(tilted - 2 * (1 - math.cos(angle))) < 0.01  # |d - z|^2 = 2 (1 - cos(tilt))
