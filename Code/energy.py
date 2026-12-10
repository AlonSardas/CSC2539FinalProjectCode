import torch

from geometry import compute_fundamental_forms


def elastic_norm_sq(M: torch.Tensor, nu: float, young: float = 1.0) -> torch.Tensor:
    """Squared elastic norm ||M||_e^2 of (..., 2, 2) tensors M = a0^{-1} (.).

    ||M||_e^2 = Y / (1 + nu) * [ nu / (1 - nu) * tr(M)^2 + tr(M M) ]
    """
    tr = M[..., 0, 0] + M[..., 1, 1]
    tr_sq = torch.einsum("...ab,...ba->...", M, M)
    return young / (1 + nu) * (nu / (1 - nu) * tr**2 + tr_sq)


def compute_thin_shell_energy_density(
    model,
    xy: torch.Tensor,
    pattern: torch.Tensor,
    a0: torch.Tensor,
    b0: torch.Tensor,
    h: float,
    nu: float,
    young: float = 1.0,
) -> torch.Tensor:
    """Thin-shell (FvK) energy density per unit reference area, the integrand of

        U = int 1/2 [ h/4   ||a0^{-1} (a - a0)||_e^2
                    + h^3/12 ||a0^{-1} (b - b0)||_e^2 ] dA

    evaluated at each point.

    Args:
        model, pattern: see compute_fundamental_forms.
        xy: (N, 2) points.
        a0, b0: reference forms, (N, 2, 2) or (2, 2) (broadcast to all points).
        h: thickness.  nu: Poisson ratio.  young: Young's modulus.

    Returns:
        (N,) energy density.
    """
    a, b = compute_fundamental_forms(model, xy, pattern)
    a0 = a0.expand_as(a)
    b0 = b0.expand_as(b)

    stretching = torch.linalg.solve(a0, a - a0)
    bending = torch.linalg.solve(a0, b - b0)

    return 0.5 * (
        h / 4 * elastic_norm_sq(stretching, nu, young)
        + h**3 / 12 * elastic_norm_sq(bending, nu, young)
    )
