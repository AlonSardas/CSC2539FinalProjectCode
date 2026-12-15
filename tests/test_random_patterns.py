import torch

from neuralstitches.energy import KnitShellMaterial
from neuralstitches.pattern_fields import sample_field_patterns
from neuralstitches.random_patterns import cosine_lr, evaluate_energies, train_on_random_patterns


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


def test_cosine_lr_decays_smoothly_from_the_start_value_to_the_final_value():
    rates = [cosine_lr(step, 101, 1e-2, 1e-4) for step in range(101)]
    assert rates[0] == 1e-2 and abs(rates[-1] - 1e-4) < 1e-12
    assert abs(rates[50] - (1e-2 + 1e-4) / 2) < 1e-12  # halfway: the mean of the two
    assert all(a >= b for a, b in zip(rates, rates[1:]))  # never increases


def test_training_with_a_decaying_learning_rate_runs():
    _, history = train_on_random_patterns(KnitShellMaterial(), n_steps=5, n_patterns=2, n_points=16, size=(3, 3), lr_final=1e-4, log_every=1000)
    assert len(history) == 5


def test_fixed_patterns_replace_the_random_ones(monkeypatch):
    import neuralstitches.random_patterns as module

    def fail(*args, **kwargs):
        raise AssertionError("a random pattern was drawn")

    monkeypatch.setattr(module, "sample_field_pattern", fail)
    monkeypatch.setattr(module, "sample_snapped_pattern", fail)
    fixed = torch.tensor([[[1.0, -1.0, 0.5], [0.0, 2.0, -0.3], [1.0, 1.0, -1.0]]] * 2)
    model, history = module.train_on_random_patterns(KnitShellMaterial(), n_steps=2, n_points=16, size=(3, 3), hidden_dim=8, fixed_patterns=fixed, log_every=1)
    assert len(history) == 2


def test_the_rigid_mode_penalties_pin_shift_and_tilt_and_are_off_by_default():
    from neuralstitches.geometry import mean_unit_normal

    material = KnitShellMaterial()
    common = dict(n_steps=150, n_patterns=2, n_points=64, size=(3, 3), hidden_dim=16, log_every=1000)
    penalties = []
    _, plain_history = train_on_random_patterns(material, penalties=penalties, **common)
    _, again = train_on_random_patterns(material, **common)
    assert plain_history == again and penalties == [0.0] * 150  # weights 0: the loss is the energy alone, as before

    def rigid(model):
        torch.manual_seed(1)
        xy = torch.rand(256, 2) * torch.tensor(material.domain_size(Nx=3, Ny=3))
        pattern = torch.rand(9) * 2 - 1
        shift = model(xy, pattern).mean(0).norm().item()
        tilt = (mean_unit_normal(model.surface(pattern), xy) - torch.tensor([0.0, 0.0, 1.0])).norm().item()
        return shift, tilt

    plain, _ = train_on_random_patterns(material, **common)
    pinned, history = train_on_random_patterns(material, shift_weight=10.0, tilt_weight=10.0, spin_weight=10.0, **common)
    (shift_plain, tilt_plain), (shift_pinned, tilt_pinned) = rigid(plain), rigid(pinned)
    assert shift_pinned < 0.5 * shift_plain and tilt_pinned < tilt_plain
    assert len(history) == 150
