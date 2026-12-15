import math

import torch
import torch.nn as nn


class DisplacementMLP(nn.Module):
    """MLP mapping in-plane parameters (x, y) and a stitch pattern to displacements (ux, uy, uz).

    Follows the architecture of Bastek & Kochmann (2023): a standard
    feedforward network with 3 hidden layers of 50 neurons and GELU activations.
    Unlike the paper, there are no rotation outputs (thetas).

    The stitch pattern (any real values; the training patterns reach beyond +-1) is the whole flattened Ny x Nx array, a fixed
    input of size `pattern_dim` = Nx * Ny that is the same at every point. It is
    concatenated to (x, y), so derivatives w.r.t. (x, y) are the full derivatives.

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
        zero_pattern_columns: bool = False,
        domain_size: tuple[float, float] = (1.0, 1.0),
    ):
        super().__init__()
        self.pattern_dim = pattern_dim
        self.register_buffer("domain_size", torch.tensor(domain_size), persistent=False)
        linears = []
        layers = []
        d = 2 + pattern_dim
        for _ in range(num_hidden_layers):
            linears.append(nn.Linear(d, hidden_dim))
            layers += [linears[-1], nn.GELU()]
            d = hidden_dim
        self.hidden = nn.Sequential(*layers)
        self.out = nn.Linear(d, out_dim)

        if pattern_dim > 0:
            # The x, y columns get the (x, y)-only init (fan_in = 2) instead of the default 1/sqrt(fan_in)
            # that a long pattern vector would shrink; the pattern columns keep the default init, or start at zero
            # with zero_pattern_columns (the way the networks made before 2026-12-13 started).
            with torch.no_grad():
                linears[0].weight[:, :2] *= ((2 + pattern_dim) / 2) ** 0.5
                if zero_pattern_columns:
                    linears[0].weight[:, 2:] = 0.0

        if zero_last_layer:
            # Initial output is exactly zero everywhere -> flat configuration.
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

    def forward(self, xy: torch.Tensor, pattern: torch.Tensor) -> torch.Tensor:
        """xy: (N, 2), pattern: (pattern_dim,) fixed pattern (or (N, pattern_dim)) -> displacements (N, 3)."""
        inputs = xy / self.domain_size
        if self.pattern_dim > 0:  # pattern_dim = 0: an (x, y)-only network, the pattern argument is ignored
            if pattern.dim() == 1:
                pattern = pattern.expand(xy.shape[0], -1)
            inputs = torch.cat([inputs, pattern], dim=1)
        return self.out(self.hidden(inputs))

    def pattern_jacobian(self, xy: torch.Tensor, pattern: torch.Tensor) -> torch.Tensor:
        """d forward(xy, pattern) / d pattern at every point: (N, 3, pattern_dim), for a fixed pattern (pattern_dim,).

        The chain rule written out layer by layer, starting from the output: each point carries a (3 x width) matrix,
        A <- (A * gelu'(z)) W for every hidden layer, and the pattern columns of the first layer's W end it. With 3 outputs
        and many pattern inputs this is far cheaper than autograd's Jacobian (one backward pass per output row) or a
        forward-mode one (a tangent per pattern entry).
        """
        with torch.no_grad():
            h = torch.cat([xy / self.domain_size, pattern.expand(xy.shape[0], -1)], dim=1)
            linears, slopes = [], []
            for layer in self.hidden:
                if isinstance(layer, nn.Linear):
                    z = layer(h)
                    linears.append(layer)
                else:
                    assert isinstance(layer, nn.GELU) and layer.approximate == "none"
                    slopes.append(0.5 * (1 + torch.erf(z / math.sqrt(2))) + z * torch.exp(-0.5 * z * z) / math.sqrt(2 * math.pi))
                    h = layer(z)
            A = self.out.weight.expand(xy.shape[0], -1, -1)
            for layer, slope in zip(linears[::-1], slopes[::-1]):
                A = torch.matmul(A * slope[:, None, :], layer.weight)
            return A[:, :, 2:]

    def surface(self, pattern: torch.Tensor):
        """The surface R(x, y) = (x, y, 0) + u(x, y) as a function of xy only, where
        u = (ux, uy, uz) is the displacement this network predicts. The fixed pattern (any
        shape, used flattened) is bound here, so R depends on xy alone."""
        pattern = pattern.flatten()

        def R(xy: torch.Tensor) -> torch.Tensor:
            flat = torch.cat([xy, torch.zeros_like(xy[:, :1])], dim=1)
            return flat + self(xy, pattern)

        return R
