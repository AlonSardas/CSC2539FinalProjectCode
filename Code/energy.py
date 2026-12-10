import torch

from geometry import FUNDAMENTAL_FORMS, compute_fundamental_forms


def elastic_norm_sq(M: torch.Tensor, nu: float, young: float = 1.0) -> torch.Tensor:
    """Squared elastic norm ||M||_e^2 of (..., 2, 2) tensors M = a0^{-1} (.).

    ||M||_e^2 = Y / (1 + nu) * [ nu / (1 - nu) * tr(M)^2 + tr(M M) ]
    """
    tr = M[..., 0, 0] + M[..., 1, 1]
    tr_sq = torch.einsum("...ab,...ba->...", M, M)
    return young / (1 + nu) * (nu / (1 - nu) * tr**2 + tr_sq)


def compute_thin_shell_energy_terms(
    model,
    xy: torch.Tensor,
    pattern: torch.Tensor,
    a0: torch.Tensor,
    b0: torch.Tensor,
    h: float,
    nu: float,
    young: float = 1.0,
    forms=compute_fundamental_forms,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The stretching and bending parts of the thin-shell (FvK) energy density per unit
    reference area, i.e. the two terms of the integrand of

        U = int 1/2 [ h/4   ||a0^{-1} (a - a0)||_e^2
                    + h^3/12 ||a0^{-1} (b - b0)||_e^2 ] dA

    evaluated at each point.

    Args:
        model, pattern: see compute_fundamental_forms.
        xy: (N, 2) points.
        a0, b0: reference forms, (N, 2, 2) or (2, 2) (broadcast to all points).
        h: thickness.  nu: Poisson ratio.  young: Young's modulus.
        forms: function computing the fundamental forms (see geometry.FUNDAMENTAL_FORMS).

    Returns:
        (stretching, bending): two (N,) tensors.
    """
    a, b = forms(model, xy, pattern)
    a0 = a0.expand_as(a)
    b0 = b0.expand_as(b)

    stretching = torch.linalg.solve(a0, a - a0)
    bending = torch.linalg.solve(a0, b - b0)

    return (
        0.5 * h / 4 * elastic_norm_sq(stretching, nu, young),
        0.5 * h**3 / 12 * elastic_norm_sq(bending, nu, young),
    )


def compute_thin_shell_energy_density(*args, **kwargs) -> torch.Tensor:
    """Energy density at each point: stretching + bending, shape (N,). Arguments as in
    compute_thin_shell_energy_terms."""
    stretching, bending = compute_thin_shell_energy_terms(*args, **kwargs)
    return stretching + bending


def interpolate_pattern(
    pattern: torch.Tensor, xy: torch.Tensor, cell_size: tuple[float, float] = (1.0, 1.0)
) -> torch.Tensor:
    """Bilinearly interpolate the stitch pattern at the points xy.

    pattern: (Ny, Nx) values, one per cell (rows = y, columns = x). Cell (j, i)
        covers [i*dx, (i+1)*dx] x [j*dy, (j+1)*dy], with (dx, dy) = cell_size, and its
        value sits at the cell center. Outside the cell centers the values are clamped
        to the border.
    xy: (N, 2) points in [0, Nx*dx] x [0, Ny*dy]. Treated as constants: no gradient
        flows to xy, only to the pattern.

    Returns: (N,) interpolated values.
    """
    Ny, Nx = pattern.shape
    xy = xy.detach()
    dx, dy = cell_size
    xy_normalized = torch.stack([2 * xy[:, 0] / (Nx * dx) - 1, 2 * xy[:, 1] / (Ny * dy) - 1], dim=-1)
    # grid_sample expects 4D inputs: image (batch, channels, H, W) and sampling
    # locations (batch, H_out, W_out, 2) in [-1, 1]. We use one image, one channel,
    # and a single row of N locations, hence the [None, None] and out[0, 0, 0].
    out = torch.nn.functional.grid_sample(
        pattern[None, None],
        xy_normalized[None, None],
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )
    return out[0, 0, 0]


class KnitEnergy:
    """Thin-shell energy of a knit/purl sheet: stores the material properties.

    The reference metric is a0 = I and the preferred principal curvatures are
    (kappa_x, kappa_y) = kappa * (s, -s), i.e. b0 = -kappa * diag(s, -s), where
    s(x, y) in [-1, 1] is the interpolated stitch pattern (s = -1: knit, s = 1: purl).
    A stitch is dx by dy in size.
    """

    def __init__(
        self,
        h: float = 0.5,
        nu: float = 0.4,
        young: float = 1.0,
        dx: float = 1.4,
        dy: float = 1.2,
        kappa: float = 1.0,
        derivatives: str = "autograd",
    ):
        self.h = h
        self.nu = nu
        self.young = young
        self.dx = dx
        self.dy = dy
        self.kappa = kappa
        self.forms = FUNDAMENTAL_FORMS[derivatives]  # "autograd" or "finite_difference"

    def domain_size(self, pattern: torch.Tensor) -> tuple[float, float]:
        """(Lx, Ly) = (Nx * dx, Ny * dy) for a (Ny, Nx) pattern."""
        Ny, Nx = pattern.shape
        return Nx * self.dx, Ny * self.dy

    def compute_energy_terms(
        self, model, xy: torch.Tensor, pattern: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Stretching and bending energy density at the points xy, two (N,) tensors.

        pattern: (Ny, Nx) stitch grid. The model receives the interpolated
        pattern value at each point as its pattern input, shape (N, 1).
        """
        s = interpolate_pattern(pattern, xy, (self.dx, self.dy))
        a0 = torch.eye(2, dtype=xy.dtype, device=xy.device)
        b0 = -self.kappa * torch.diag_embed(torch.stack([s, -s], dim=1))
        return compute_thin_shell_energy_terms(
            model, xy, s[:, None], a0, b0, self.h, self.nu, self.young, self.forms
        )

    def compute_energy_density(
        self, model, xy: torch.Tensor, pattern: torch.Tensor
    ) -> torch.Tensor:
        """Energy density (stretching + bending) at the points xy, shape (N,)."""
        stretching, bending = self.compute_energy_terms(model, xy, pattern)
        return stretching + bending

    def compute_total_energy(self, model, xy: torch.Tensor, pattern: torch.Tensor) -> torch.Tensor:
        """Total energy over [0, Lx] x [0, Ly], from uniformly distributed points xy (N, 2).

        pattern: (Ny, Nx) stitch grid.
        """
        Lx, Ly = self.domain_size(pattern)
        density = self.compute_energy_density(model, xy, pattern)
        # true: area_param * mean(density * sqrt(det a0)); a0 = I gives sqrt(det a0) = 1,
        # so it is just Lx * Ly * mean(density)
        return Lx * Ly * density.mean()
