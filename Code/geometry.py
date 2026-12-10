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

    # ddR[n, i, al, be] = d_al d_be R_i
    ddR = torch.stack(
        [torch.stack([_grad(dR[:, i, al], xy) for al in range(2)], dim=1) for i in range(3)],
        dim=1,
    )  # (N, 3, 2, 2)

    a = torch.einsum("nia,nib->nab", dR, dR)

    N = torch.cross(dR[:, :, 0], dR[:, :, 1], dim=1)  # (N, 3)
    N_hat = N / N.norm(dim=1, keepdim=True)
    b = torch.einsum("ni,niab->nab", N_hat, ddR)

    if single:
        return a[0], b[0]
    return a, b
