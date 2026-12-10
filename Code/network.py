import torch
import torch.nn as nn


class DisplacementMLP(nn.Module):
    """MLP mapping in-plane parameters (x, y) and a stitch pattern to displacements (ux, uy, uz).

    Follows the architecture of Bastek & Kochmann (2023): a standard
    feedforward network with 3 hidden layers of 50 neurons and GELU activations.
    Unlike the paper, there are no rotation outputs (thetas).

    The pattern (values in [-1, 1]) is an extra input of size `pattern_dim`
    (1 for a per-point stitch value, Nx*Ny for the whole flattened pattern).
    It is just concatenated to (x, y); the geometry only differentiates w.r.t. (x, y).

    `domain_size` = (Lx, Ly): xy is divided by it inside the network so the MLP sees
    inputs of order 1. Derivatives w.r.t. the original xy are unaffected (chain rule).
    """

    def __init__(
        self,
        pattern_dim: int = 1,
        out_dim: int = 3,
        hidden_dim: int = 50,
        num_hidden_layers: int = 3,
        zero_last_layer: bool = True,
        domain_size: tuple[float, float] = (1.0, 1.0),
    ):
        super().__init__()
        self.register_buffer("domain_size", torch.tensor(domain_size), persistent=False)
        layers = []
        d = 2 + pattern_dim
        for _ in range(num_hidden_layers):
            layers += [nn.Linear(d, hidden_dim), nn.GELU()]
            d = hidden_dim
        self.hidden = nn.Sequential(*layers)
        self.out = nn.Linear(d, out_dim)

        if zero_last_layer:
            # Initial output is exactly zero everywhere -> flat configuration.
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

    def forward(self, xy: torch.Tensor, pattern: torch.Tensor) -> torch.Tensor:
        """xy: (N, 2), pattern: (N, pattern_dim) or (pattern_dim,) -> displacements (N, 3)."""
        if pattern.dim() == 1:
            pattern = pattern.expand(xy.shape[0], -1)
        return self.out(self.hidden(torch.cat([xy / self.domain_size, pattern], dim=1)))
