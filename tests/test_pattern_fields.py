import torch

from neuralstitches.pattern_fields import sample_field_pattern, sample_field_patterns


def test_shape_and_values_in_range():
    patterns = sample_field_patterns(20, Ny=10, Nx=10)
    assert patterns.shape == (20, 10, 10)
    assert patterns.abs().max() < 1.0
    assert ((patterns.abs() < 0.9).float().mean()) > 0.05  # smooth: some cells are in between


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


def test_the_mean_and_std_ranges_are_used():
    # a field with mean m and std s: tanh of it has a mean that follows m, so the pattern means spread around 0
    means = sample_field_patterns(300, mean_range=(0.3, 0.3), std_range=(0.8, 0.8)).mean(dim=(1, 2))
    assert means.mean() > 0.1
    means = sample_field_patterns(300, mean_range=(-0.3, -0.3), std_range=(0.8, 0.8)).mean(dim=(1, 2))
    assert means.mean() < -0.1


def test_patterns_are_made_on_the_cpu_whatever_the_default_device():
    # on a GPU machine the default device is cuda and the generator is a CPU one: everything must stay on the CPU
    assert sample_field_patterns(2).device.type == "cpu"
    assert sample_field_pattern(5, 5).device.type == "cpu"
