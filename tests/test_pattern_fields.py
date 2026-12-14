import torch

from neuralstitches.pattern_fields import PATTERN_FAMILIES, sample_field_pattern, sample_field_patterns


def test_shape_and_values_beyond_one():
    patterns = sample_field_patterns(20, Ny=10, Nx=10)
    assert patterns.shape == (20, 10, 10)
    assert patterns.abs().max() > 1.5  # not squashed into -1 ... +1
    assert ((patterns.abs() > 1.0).float().mean()) > 0.1  # a good part of the cells is beyond +-1


def test_the_first_family_is_kept_apart_from_the_new_one():
    # the tanh family is the old generator: squashed into (-1, 1), so that the benchmark and the runs made with it stay reproducible
    old = sample_field_patterns(20, seed=3, family="tanh")
    assert old.abs().max() < 1.0
    unsquashed = sample_field_patterns(20, seed=3, family="tanh", squash=False)  # the same random draws, not squashed
    assert torch.allclose(old, torch.tanh(unsquashed))
    new = sample_field_patterns(20, seed=3)  # the default is the wide family
    assert new.abs().max() > 1.5 and not torch.equal(new, old)
    assert PATTERN_FAMILIES["tanh"]["sigma_range"] == (1.0, 3.0) and PATTERN_FAMILIES["tanh"]["std_range"] == (0.8, 1.0)


def test_other_grid_sizes():
    assert sample_field_pattern(6, 14).shape == (6, 14)


def test_the_same_seed_gives_the_same_patterns_and_another_seed_differs():
    assert torch.equal(sample_field_patterns(5, seed=3), sample_field_patterns(5, seed=3))
    assert not torch.equal(sample_field_patterns(5, seed=3), sample_field_patterns(5, seed=4))


def test_patterns_are_coherent_regions_not_noise():
    # a smoothed field changes sign between neighbours much less often than independent coin flips (0.5)
    patterns = sample_field_patterns(100)
    flips = ((patterns[:, :, 1:] > 0) != (patterns[:, :, :-1] > 0)).float().mean()
    assert flips < 0.25


def test_every_pattern_has_the_drawn_mean_and_std():
    # the field is rescaled to mean 0, std 1 and then to the drawn mean and std: with a fixed range every pattern has exactly those
    patterns = sample_field_patterns(50, mean_range=(0.3, 0.3), std_range=(0.8, 0.8))
    assert torch.allclose(patterns.mean(dim=(1, 2)), torch.full((50,), 0.3), atol=1e-5)
    assert torch.allclose(patterns.std(dim=(1, 2)), torch.full((50,), 0.8), atol=1e-4)
    patterns = sample_field_patterns(300)  # the default ranges: mean in +-0.5, std in 0.3 ... 0.8
    assert patterns.mean(dim=(1, 2)).abs().max() <= 0.5 + 1e-5
    assert patterns.std(dim=(1, 2)).min() >= 0.3 - 1e-4 and patterns.std(dim=(1, 2)).max() <= 0.8 + 1e-4


def test_patterns_are_made_on_the_cpu_whatever_the_default_device():
    # on a GPU machine the default device is cuda and the generator is a CPU one: everything must stay on the CPU
    assert sample_field_patterns(2).device.type == "cpu"
    assert sample_field_pattern(5, 5).device.type == "cpu"


def test_a_snapped_pattern_is_the_field_snapped_as_the_last_step():
    from neuralstitches.pattern_fields import sample_snapped_pattern, snap

    for family in ("wide", "tanh"):
        soft = sample_field_pattern(10, 10, family, generator=torch.Generator().manual_seed(7))
        snapped = sample_snapped_pattern(10, 10, family, generator=torch.Generator().manual_seed(7))  # the same random draws
        assert set(snapped.unique().tolist()) <= {-1.0, 1.0}
        assert torch.equal(snapped, torch.where(soft >= 0, 1.0, -1.0))
    assert snap(torch.tensor([0.0, -0.0, 1e-9, -1e-9, 3.0, -3.0])).tolist() == [1.0, 1.0, 1.0, -1.0, 1.0, -1.0]  # zero counts as knit


def test_snapped_patterns_are_coherent_regions():
    generator = torch.Generator().manual_seed(0)
    from neuralstitches.pattern_fields import sample_snapped_pattern

    patterns = torch.stack([sample_snapped_pattern(10, 10, generator=generator) for _ in range(200)])
    flips = ((patterns[:, :, 1:] > 0) != (patterns[:, :, :-1] > 0)).float().mean()
    assert flips < 0.3


def test_a_fraction_of_the_patterns_is_snapped_and_the_rest_unchanged():
    plain = sample_field_patterns(10, seed=4)
    mixed = sample_field_patterns(10, seed=4, snap_fraction=0.3)
    assert torch.equal(mixed[:7], plain[:7])  # the first 7 are the same smooth fields
    assert set(mixed[7:].unique().tolist()) == {-1.0, 1.0}  # the last 3 are snapped
    assert sample_field_patterns(8, snap_fraction=0.25)[6:].abs().eq(1).all()  # 2 of 8


def test_overrides_reach_the_snapped_patterns_too():
    fine = sample_field_patterns(50, seed=2, snap_fraction=1.0, sigma_range=(0.5, 0.5))
    coarse = sample_field_patterns(50, seed=2, snap_fraction=1.0, sigma_range=(3.0, 3.0))
    flips = lambda p: ((p[:, :, 1:] > 0) != (p[:, :, :-1] > 0)).float().mean()
    assert flips(fine) > 2 * flips(coarse)
