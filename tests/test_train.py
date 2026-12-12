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
