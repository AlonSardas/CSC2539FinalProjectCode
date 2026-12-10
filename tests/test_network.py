import torch

from network import DisplacementMLP


def test_domain_size_only_rescales_the_input():
    L = torch.tensor([4.0, 3.0])
    scaled = DisplacementMLP(zero_last_layer=False, domain_size=(4.0, 3.0))
    plain = DisplacementMLP(zero_last_layer=False)
    plain.load_state_dict(scaled.state_dict())

    xy = torch.rand(6, 2) * L
    s = torch.rand(6, 1)
    torch.testing.assert_close(scaled(xy, s), plain(xy / L, s))
