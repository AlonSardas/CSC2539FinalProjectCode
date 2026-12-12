import torch

from neuralstitches.energy import KnitShellMaterial
from neuralstitches.pattern_fields import sample_field_patterns
from neuralstitches.random_patterns import evaluate_energies, train_on_random_patterns


def test_trains_on_a_stream_of_patterns_and_calls_the_snapshot_hook():
    calls = []
    model, history = train_on_random_patterns(
        KnitShellMaterial(), n_steps=6, n_patterns=3, n_points=16, size=(3, 4), log_every=100, snapshot_every=3,
        on_snapshot=lambda step, m, h: calls.append((step, len(h))),
    )
    assert len(history) == 6
    assert calls == [(0, 0), (3, 3), (6, 6)]
    assert model.pattern_dim == 12


def test_the_mean_energy_goes_down():
    _, history = train_on_random_patterns(KnitShellMaterial(), n_steps=80, n_patterns=2, n_points=32, size=(3, 3), log_every=1000)
    assert sum(history[-10:]) < sum(history[:10])


def test_evaluate_energies_one_value_per_pattern_independent_of_the_chunking():
    material = KnitShellMaterial()
    patterns = sample_field_patterns(5, Ny=3, Nx=3, seed=1)
    xy = torch.rand(20, 2) * torch.tensor(material.domain_size(Nx=3, Ny=3))
    model, _ = train_on_random_patterns(material, n_steps=1, n_patterns=2, n_points=8, size=(3, 3), log_every=1000)
    a = evaluate_energies(material, model, patterns, xy, chunk=2)
    b = evaluate_energies(material, model, patterns, xy, chunk=5)
    assert len(a) == 5
    assert torch.allclose(torch.tensor(a), torch.tensor(b), rtol=1e-4)
