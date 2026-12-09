import torch
import torch.nn as nn


class DisplacementMLP(nn.Module):
    """MLP mapping in-plane parameters (x, y) to displacements (ux, uy, uz).

    Follows the architecture of Bastek & Kochmann (2023): a standard
    feedforward network with 3 hidden layers of 50 neurons and GELU activations.
    Unlike the paper, there are no rotation outputs (thetas).
    """

    def __init__(
        self,
        in_dim: int = 2,
        out_dim: int = 3,
        hidden_dim: int = 50,
        num_hidden_layers: int = 3,
        zero_last_layer: bool = True,
    ):
        super().__init__()
        layers = []
        d = in_dim
        for _ in range(num_hidden_layers):
            layers += [nn.Linear(d, hidden_dim), nn.GELU()]
            d = hidden_dim
        self.hidden = nn.Sequential(*layers)
        self.out = nn.Linear(d, out_dim)

        if zero_last_layer:
            # Initial output is exactly zero everywhere -> flat configuration.
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        """xy: (N, 2) -> displacements (N, 3)."""
        return self.out(self.hidden(xy))
