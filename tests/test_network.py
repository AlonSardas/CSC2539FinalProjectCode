import torch

from neuralstitches.network import DisplacementMLP


def test_domain_size_only_rescales_the_input():
    L = torch.tensor([4.0, 3.0])
    scaled = DisplacementMLP(zero_last_layer=False, domain_size=(4.0, 3.0))
    plain = DisplacementMLP(zero_last_layer=False)
    plain.load_state_dict(scaled.state_dict())

    xy = torch.rand(6, 2) * L
    s = torch.rand(6, 1)
    torch.testing.assert_close(scaled(xy, s), plain(xy / L, s))


def test_xy_only_network_ignores_the_pattern():
    model = DisplacementMLP(pattern_dim=0, zero_last_layer=False)
    xy = torch.rand(5, 2)
    torch.testing.assert_close(model(xy, torch.rand(12)), model(xy, torch.zeros(3)))
