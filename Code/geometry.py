import torch


def _grad(f: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
    """d f_i / d xy_i for per-point scalars f of shape (N,). Returns (N, 2).

    Points are independent, so grad of the sum gives each point's own gradient.
    create_graph=True keeps the result differentiable (needed for training).
    If f does not depend on xy, the gradient is zero.
    """
    if not f.requires_grad:
        return torch.zeros_like(xy)
    g = torch.autograd.grad(f.sum(), xy, create_graph=True, allow_unused=True)[0]
    return torch.zeros_like(xy) if g is None else g


def _vjp(f: torch.Tensor, xy: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """sum_i weights_ni * d f_ni / d xy_n for f, weights of shape (N, 3). Returns (N, 2).

    One backward call contracts the three components of f with the weights.
    If f does not depend on xy, the result is zero.
    """
    if not f.requires_grad:
        return torch.zeros_like(xy)
    g = torch.autograd.grad(f, xy, grad_outputs=weights, create_graph=True, allow_unused=True)[0]
    return torch.zeros_like(xy) if g is None else g


def compute_fundamental_forms(R, xy: torch.Tensor):
    """First and second fundamental forms of the surface R at the points xy.

    a_{ab} = d_a R . d_b R
    b_{ab} = N_hat . d_a d_b R,   N = d_1 R x d_2 R,   N_hat = N / |N|

    Args:
        R: the surface, a function mapping (N, 2) points to (N, 3) positions.
        xy: (N, 2) points. A (2,) point is also accepted.

    Returns:
        a, b: tensors of shape (N, 2, 2) ((2, 2) for a single point).
    """
    single = xy.dim() == 1
    if single:
        xy = xy[None]
    if not xy.requires_grad:
        xy = xy.detach().requires_grad_(True)

    position = R(xy)  # (N, 3)

    # dR[n, i, al] = d_al R_i
    dR = torch.stack([_grad(position[:, i], xy) for i in range(3)], dim=1)  # (N, 3, 2)

    a = torch.einsum("nia,nib->nab", dR, dR)

    N = torch.cross(dR[:, :, 0], dR[:, :, 1], dim=1)  # (N, 3)
    N_hat = N / N.norm(dim=1, keepdim=True)

    # b[n, al, be] = N_hat . d_al d_be R: contract with N_hat inside the backward call
    b = torch.stack([_vjp(dR[:, :, al], xy, N_hat) for al in range(2)], dim=1)

    if single:
        return a[0], b[0]
    return a, b


def mean_unit_normal(R, xy: torch.Tensor) -> torch.Tensor:
    """Mean over the points xy of the unit normal N_hat = d_1 R x d_2 R / |.| of the surface R, shape (3,)."""
    if not xy.requires_grad:
        xy = xy.detach().requires_grad_(True)
    position = R(xy)
    dR = torch.stack([_grad(position[:, i], xy) for i in range(3)], dim=1)  # (N, 3, 2)
    N = torch.cross(dR[:, :, 0], dR[:, :, 1], dim=1)
    return (N / N.norm(dim=1, keepdim=True)).mean(0)


def compute_fundamental_forms_fd(R, xy: torch.Tensor, delta: float = 3e-4):
    """Same as compute_fundamental_forms, with central finite differences of R.

    R is evaluated on a 3 x 3 stencil of step delta around each point, in one batched call.
    Accurate to about 1e-8 in float64 (the error is ~ delta^2 until rounding noise
    ~ 1e-16 / delta^2 takes over); do not use in float32. Gradients w.r.t. whatever R
    depends on come from the ordinary backward pass through the stencil evaluations.
    """
    single = xy.dim() == 1
    if single:
        xy = xy[None]
    n = xy.shape[0]

    offsets = [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)]
    shifts = torch.tensor(offsets, dtype=xy.dtype, device=xy.device) * delta  # (9, 2)
    xy_all = (xy[None] + shifts[:, None]).reshape(9 * n, 2)
    position = R(xy_all).reshape(9, n, 3)

    def at(i, j):
        return position[offsets.index((i, j))]

    R_x = (at(1, 0) - at(-1, 0)) / (2 * delta)  # (n, 3)
    R_y = (at(0, 1) - at(0, -1)) / (2 * delta)
    R_xx = (at(1, 0) - 2 * at(0, 0) + at(-1, 0)) / delta**2
    R_yy = (at(0, 1) - 2 * at(0, 0) + at(0, -1)) / delta**2
    R_xy = (at(1, 1) - at(1, -1) - at(-1, 1) + at(-1, -1)) / (4 * delta**2)

    dR = torch.stack([R_x, R_y], dim=2)  # (n, 3, 2)
    a = torch.einsum("nia,nib->nab", dR, dR)

    N = torch.cross(R_x, R_y, dim=1)
    N_hat = N / N.norm(dim=1, keepdim=True)
    b = torch.stack(
        [
            torch.stack([(N_hat * R_xx).sum(1), (N_hat * R_xy).sum(1)], dim=1),
            torch.stack([(N_hat * R_xy).sum(1), (N_hat * R_yy).sum(1)], dim=1),
        ],
        dim=1,
    )

    if single:
        return a[0], b[0]
    return a, b


FUNDAMENTAL_FORMS = {
    "autograd": compute_fundamental_forms,
    "finite_difference": compute_fundamental_forms_fd,
}
