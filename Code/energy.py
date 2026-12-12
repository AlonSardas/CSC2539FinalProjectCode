import torch

from neuralstitches.geometry import FUNDAMENTAL_FORMS, compute_fundamental_forms


def elastic_norm_sq(M: torch.Tensor, nu: float, young: float = 1.0) -> torch.Tensor:
    """Squared elastic norm ||M||_e^2 of (..., 2, 2) tensors M = a0^{-1} (.).

    ||M||_e^2 = Y / (1 + nu) * [ nu / (1 - nu) * tr(M)^2 + tr(M M) ]
    """
    tr = M[..., 0, 0] + M[..., 1, 1]
    tr_sq = torch.einsum("...ab,...ba->...", M, M)
    return young / (1 + nu) * (nu / (1 - nu) * tr**2 + tr_sq)


def compute_thin_shell_energy_terms(
    R,
    xy: torch.Tensor,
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
        R: the surface, a function mapping (N, 2) points to (N, 3) positions.
        xy: (N, 2) points.
        a0, b0: reference forms, (N, 2, 2) or (2, 2) (broadcast to all points).
        h: thickness.  nu: Poisson ratio.  young: Young's modulus.
        forms: function computing the fundamental forms (see geometry.FUNDAMENTAL_FORMS).

    Returns:
        (stretching, bending): two (N,) tensors.
    """
    a, b = forms(R, xy)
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


def lookup_pattern(
    pattern: torch.Tensor, xy: torch.Tensor, cell_size: tuple[float, float] = (1.0, 1.0)
) -> torch.Tensor:
    """The stitch value of the cell containing each point: piecewise constant, no blending.

    pattern: (Ny, Nx) values, one per cell (rows = y, columns = x). Cell (j, i) covers
        [i*dx, (i+1)*dx] x [j*dy, (j+1)*dy], with (dx, dy) = cell_size. Points outside the
        domain take the value of the nearest cell.
    xy: (N, 2) points. Treated as constants: no gradient flows to xy, only to the pattern.

    Returns: (N,) values.
    """
    Ny, Nx = pattern.shape
    dx, dy = cell_size
    xy = xy.detach()
    i = (xy[:, 0] / dx).floor().long().clamp(0, Nx - 1)
    j = (xy[:, 1] / dy).floor().long().clamp(0, Ny - 1)
    return pattern[j, i]


def interpolate_pattern(
    pattern: torch.Tensor, xy: torch.Tensor, cell_size: tuple[float, float] = (1.0, 1.0)
) -> torch.Tensor:
    """Bilinearly interpolate the stitch pattern at the points xy.

    pattern: (Ny, Nx) values, one per cell (rows = y, columns = x). Cell (j, i) covers
        [i*dx, (i+1)*dx] x [j*dy, (j+1)*dy], with (dx, dy) = cell_size, and its value sits at
        the cell center. Outside the cell centers the values are clamped to the border.
    xy: (N, 2) points. Treated as constants: no gradient flows to xy, only to the pattern.

    Returns: (N,) values.
    """
    Ny, Nx = pattern.shape
    dx, dy = cell_size
    xy = xy.detach()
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


class KnitShellMaterial:
    """The effective thin-shell material of a knit/purl sheet (not tied to any one pattern), with its energy.

    The reference metric is a0 = I and the preferred second fundamental form is
    b0 = -kappa * diag(s, -s), where s(x, y) in [-1, 1] is the stitch pattern (s = 1: knit,
    s = -1: purl): the value of the cell containing the point, or with interpolate=True blended
    bilinearly between cell centers.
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
        interpolate: bool = False,
    ):
        self.h = h
        self.nu = nu
        self.young = young
        self.dx = dx
        self.dy = dy
        self.kappa = kappa
        self.interpolate = interpolate
        self.forms = FUNDAMENTAL_FORMS[derivatives]  # "autograd" or "finite_difference"

    def domain_size(self, Nx: int, Ny: int) -> tuple[float, float]:
        """(Lx, Ly) = (Nx * dx, Ny * dy) for Nx stitches across and Ny stitches up."""
        return Nx * self.dx, Ny * self.dy

    def stitch_values(self, pattern: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
        """The stitch value s at each point, shape (N,): per cell, or interpolated."""
        sample = interpolate_pattern if self.interpolate else lookup_pattern
        return sample(pattern, xy, (self.dx, self.dy))

    def compute_energy_terms(
        self, model, xy: torch.Tensor, pattern: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Stretching and bending energy density at the points xy, two (N,) tensors.

        pattern: (Ny, Nx) stitch grid. The model receives the whole flattened pattern
        (the same at every point); b0 uses the stitch value of the cell containing each point.
        """
        s = self.stitch_values(pattern, xy)
        a0 = torch.eye(2, dtype=xy.dtype, device=xy.device)
        R = model.surface(pattern)
        return compute_thin_shell_energy_terms(R, xy, a0, self.preferred_form(s), self.h, self.nu, self.young, self.forms)

    def preferred_form(self, s: torch.Tensor) -> torch.Tensor:
        """The preferred second fundamental form b0 = -kappa * diag(s, -s) for stitch values s (N,): (N, 2, 2)."""
        return -self.kappa * torch.diag_embed(torch.stack([s, -s], dim=1))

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
        Lx, Ly = self.domain_size(Nx=pattern.shape[1], Ny=pattern.shape[0])
        density = self.compute_energy_density(model, xy, pattern)
        # true: area_param * mean(density * sqrt(det a0)); a0 = I gives sqrt(det a0) = 1,
        # so it is just Lx * Ly * mean(density)
        return Lx * Ly * density.mean()

    def measure_energy_terms(self, model, xy: torch.Tensor, pattern: torch.Tensor, chunk: int = 1024) -> tuple[float, float]:
        """The total stretching and bending energy of the model on one pattern, as plain numbers (no gradient).

        Like compute_total_energy, from the points xy, but only for reporting: the points are processed
        `chunk` at a time, so many points do not need much memory at once. Returns (stretching, bending).
        """
        Lx, Ly = self.domain_size(Nx=pattern.shape[1], Ny=pattern.shape[0])
        terms = [torch.cat(t) for t in zip(*[
            [x.detach() for x in self.compute_energy_terms(model, c, pattern)] for c in xy.split(chunk)
        ])]
        stretching, bending = ((Lx * Ly * t.mean()).item() for t in terms)
        return stretching, bending

    def compute_total_energies(self, model, xy: torch.Tensor, patterns: torch.Tensor) -> torch.Tensor:
        """The total energy of each of several patterns at the same points xy, in one pass.

        patterns: (B, Ny, Nx) stitch grids. xy: (n, 2) points shared by all patterns.
        Each (point, pattern) pair is one row of a single (B * n)-row evaluation, so this is the
        same as calling compute_total_energy for each pattern (with the same points), but with
        one forward and backward pass. Returns (B,) energies.
        """
        B, Ny, Nx = patterns.shape
        n = xy.shape[0]
        s = torch.stack([self.stitch_values(pattern, xy) for pattern in patterns]).reshape(-1)  # (B * n,)
        xy_all = xy.detach().repeat(B, 1)  # block b holds the points of pattern b
        patterns_all = patterns.flatten(1).repeat_interleave(n, dim=0)  # (B * n, Ny * Nx), the same order

        def R(points: torch.Tensor) -> torch.Tensor:
            return torch.cat([points, torch.zeros_like(points[:, :1])], dim=1) + model(points, patterns_all)

        a0 = torch.eye(2, dtype=xy.dtype, device=xy.device)
        stretching, bending = compute_thin_shell_energy_terms(
            R, xy_all, a0, self.preferred_form(s), self.h, self.nu, self.young, self.forms
        )
        Lx, Ly = self.domain_size(Nx=Nx, Ny=Ny)
        return Lx * Ly * (stretching + bending).reshape(B, n).mean(dim=1)

