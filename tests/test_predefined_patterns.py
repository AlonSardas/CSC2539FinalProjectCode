import pytest
import torch

from neuralstitches.energy import KnitShellMaterial
from neuralstitches.predefined_patterns import train_on_predefined_patterns


def test_trains_on_several_patterns_and_reports_each_energy():
    patterns = [torch.ones(2, 3), -torch.ones(2, 3), torch.tensor([[1.0, -1.0, 1.0], [-1.0, 1.0, -1.0]])]
    energy = KnitShellMaterial(kappa=1.0)
    calls = []
    model, history = train_on_predefined_patterns(
        patterns, energy, n_steps=6, batch_size=8, snapshot_every=3, log_every=100,
        on_snapshot=lambda step, m, h: calls.append((step, len(h))),
    )
    assert len(history) == 6 and all(len(h) == 3 for h in history)
    assert calls == [(0, 0), (3, 3), (6, 6)]  # the step and the history length so far
    assert model.pattern_dim == 6


def test_the_mean_energy_goes_down():
    patterns = [torch.ones(2, 3), -torch.ones(2, 3)]
    _, history = train_on_predefined_patterns(patterns, KnitShellMaterial(kappa=1.0), n_steps=60, batch_size=32, log_every=100)
    mean = [sum(h) / len(h) for h in history]
    assert sum(mean[-10:]) < sum(mean[:10])


def test_patterns_of_different_shapes_are_refused():
    with pytest.raises(ValueError):
        train_on_predefined_patterns([torch.ones(2, 3), torch.ones(3, 3)], KnitShellMaterial(), n_steps=1)
