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


def test_the_pattern_columns_start_at_zero_only_when_asked():
    default = DisplacementMLP(pattern_dim=12, zero_last_layer=False)
    zeroed = DisplacementMLP(pattern_dim=12, zero_last_layer=False, zero_pattern_columns=True)
    assert default.hidden[0].weight[:, 2:].abs().max() > 0  # the default init
    assert (zeroed.hidden[0].weight[:, 2:] == 0).all()
    assert zeroed.hidden[0].weight[:, :2].abs().max() > 0  # the x, y columns are not touched


def test_the_pattern_jacobian_is_autograds():
    torch.manual_seed(0)
    model = DisplacementMLP(pattern_dim=9, hidden_dim=16, zero_last_layer=False, domain_size=(4.2, 3.6)).double()
    xy = torch.rand(30, 2, dtype=torch.float64) * 4
    pattern = torch.rand(9, dtype=torch.float64) * 2 - 1
    expected = torch.func.jacfwd(lambda s: model(xy, s))(pattern).detach()
    assert torch.allclose(model.pattern_jacobian(xy, pattern), expected, atol=1e-12)
