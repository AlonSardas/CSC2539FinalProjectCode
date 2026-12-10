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


def surface(model, xy: torch.Tensor, pattern: torch.Tensor) -> torch.Tensor:
    """R(x, y) = (x, y, 0) + u(x, y; pattern), shape (N, 3).

    The flat reference configuration is the plane z = 0 and the network
    predicts the displacement u = (ux, uy, uz).
    """
    flat = torch.cat([xy, torch.zeros_like(xy[:, :1])], dim=1)
    return flat + model(xy, pattern)


def compute_fundamental_forms(model, xy: torch.Tensor, pattern: torch.Tensor):
    """First and second fundamental forms of the surface R at the points xy.

    a_{ab} = d_a R . d_b R
    b_{ab} = N_hat . d_a d_b R,   N = d_1 R x d_2 R,   N_hat = N / |N|

    Args:
        model: maps ((N, 2) parameters, pattern) to (N, 3) displacements.
        xy: (N, 2) points. A (2,) point is also accepted.
        pattern: stitch pattern input of the model, (N, k) or (k,). All derivatives
            are w.r.t. xy only; the pattern is held fixed (but stays differentiable,
            so it can be optimized outside).

    Returns:
        a, b: tensors of shape (N, 2, 2) ((2, 2) for a single point).
    """
    single = xy.dim() == 1
    if single:
        xy = xy[None]
    if not xy.requires_grad:
        xy = xy.detach().requires_grad_(True)

    R = surface(model, xy, pattern)  # (N, 3)

    # dR[n, i, al] = d_al R_i
    dR = torch.stack([_grad(R[:, i], xy) for i in range(3)], dim=1)  # (N, 3, 2)

    a = torch.einsum("nia,nib->nab", dR, dR)

    N = torch.cross(dR[:, :, 0], dR[:, :, 1], dim=1)  # (N, 3)
    N_hat = N / N.norm(dim=1, keepdim=True)

    # b[n, al, be] = N_hat . d_al d_be R: contract with N_hat inside the backward call
    b = torch.stack([_vjp(dR[:, :, al], xy, N_hat) for al in range(2)], dim=1)

    if single:
        return a[0], b[0]
    return a, b


def compute_fundamental_forms_fd(model, xy: torch.Tensor, pattern: torch.Tensor, delta: float = 3e-4):
    """Same as compute_fundamental_forms, with central finite differences of the network.

    The displacement u is evaluated on a 3 x 3 stencil of step delta around each point,
    in one batched call; the (exactly known) flat part of R is added analytically. The
    pattern input is the same at all stencil points. Accurate to about 1e-8 in float64 (error ~ delta^2 until rounding noise ~ 1e-16/delta^2 takes over);
    do not use in float32. Gradients w.r.t. the network parameters come from the
    ordinary backward pass through the stencil evaluations.
    """
    single = xy.dim() == 1
    if single:
        xy = xy[None]
    n = xy.shape[0]

    offsets = [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)]
    shifts = torch.tensor(offsets, dtype=xy.dtype, device=xy.device) * delta  # (9, 2)
    xy_all = (xy[None] + shifts[:, None]).reshape(9 * n, 2)
    pattern_all = pattern.repeat(9, 1) if pattern.dim() == 2 else pattern
    u = model(xy_all, pattern_all).reshape(9, n, 3)

    def at(i, j):
        return u[offsets.index((i, j))]

    du_x = (at(1, 0) - at(-1, 0)) / (2 * delta)
    du_y = (at(0, 1) - at(0, -1)) / (2 * delta)
    ddu_xx = (at(1, 0) - 2 * at(0, 0) + at(-1, 0)) / delta**2
    ddu_yy = (at(0, 1) - 2 * at(0, 0) + at(0, -1)) / delta**2
    ddu_xy = (at(1, 1) - at(1, -1) - at(-1, 1) + at(-1, -1)) / (4 * delta**2)

    zero = torch.zeros(n, 1, dtype=xy.dtype, device=xy.device)
    one = torch.ones(n, 1, dtype=xy.dtype, device=xy.device)
    R_x = torch.cat([one, zero, zero], dim=1) + du_x  # (n, 3)
    R_y = torch.cat([zero, one, zero], dim=1) + du_y

    dR = torch.stack([R_x, R_y], dim=2)  # (n, 3, 2)
    a = torch.einsum("nia,nib->nab", dR, dR)

    N = torch.cross(R_x, R_y, dim=1)
    N_hat = N / N.norm(dim=1, keepdim=True)
    b = torch.stack(
        [
            torch.stack([(N_hat * ddu_xx).sum(1), (N_hat * ddu_xy).sum(1)], dim=1),
            torch.stack([(N_hat * ddu_xy).sum(1), (N_hat * ddu_yy).sum(1)], dim=1),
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
