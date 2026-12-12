import torch

from neuralstitches.pattern_fields import sample_field_pattern, sample_field_patterns


def test_shape_and_binary_values_by_default():
    patterns = sample_field_patterns(20, Ny=10, Nx=10)
    assert patterns.shape == (20, 10, 10)
    assert set(patterns.unique().tolist()) == {-1.0, 1.0}


def test_other_grid_sizes():
    assert sample_field_pattern(6, 14).shape == (6, 14)


def test_the_same_seed_gives_the_same_patterns_and_another_seed_differs():
    assert torch.equal(sample_field_patterns(5, seed=3), sample_field_patterns(5, seed=3))
    assert not torch.equal(sample_field_patterns(5, seed=3), sample_field_patterns(5, seed=4))


def test_every_pattern_has_both_stitches_in_a_reasonable_amount():
    patterns = sample_field_patterns(200, min_fraction=0.15)
    fraction = (patterns > 0).float().mean(dim=(1, 2))
    assert fraction.min() >= 0.15 and fraction.max() <= 0.85


def test_patterns_are_coherent_regions_not_noise():
    # a smoothed field changes sign between neighbours much less often than independent coin flips (0.5)
    patterns = sample_field_patterns(100, sigma_range=(1.5, 3.0))
    flips = (patterns[:, :, 1:] != patterns[:, :, :-1]).float().mean()
    assert flips < 0.25


def test_soft_patterns_have_values_in_between_and_stay_in_range():
    patterns = sample_field_patterns(50, soft_fraction=1.0)
    assert patterns.abs().max() <= 1.0
    assert ((patterns.abs() < 0.9).float().mean()) > 0.05  # some cells are in between


def test_soft_fraction_zero_is_binary_and_one_is_soft():
    assert ((sample_field_patterns(20, soft_fraction=0.0).abs() == 1).all())
    assert not ((sample_field_patterns(20, soft_fraction=1.0).abs() == 1).all())
