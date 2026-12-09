import torch

from network import DisplacementMLP


def sample_points(n: int, lo=(0.0, 0.0), hi=(1.0, 1.0), seed: int = 0) -> torch.Tensor:
    """Sobol collocation points in the rectangular (x, y) domain, shape (n, 2)."""
    engine = torch.quasirandom.SobolEngine(dimension=2, scramble=True, seed=seed)
    u = engine.draw(n)
    lo = torch.tensor(lo)
    hi = torch.tensor(hi)
    return lo + u * (hi - lo)


def energy(model: DisplacementMLP, xy: torch.Tensor) -> torch.Tensor:
    """Total potential energy (scalar) to be minimized.

    PLACEHOLDER: the energy is not written yet. It should use autograd on
    model(xy) w.r.t. xy to get the needed derivatives, so xy has
    requires_grad=True when it is called. Free (Neumann) boundaries need no
    explicit term; they arise naturally from minimizing the energy.
    """
    raise NotImplementedError("energy functional not implemented yet")


def train(
    n_points: int = 4096,
    max_iter: int = 2000,
    lr: float = 1.0,
    device: str = "cpu",
):
    model = DisplacementMLP(zero_last_layer=True).to(device)
    xy = sample_points(n_points).to(device).requires_grad_(True)

    # As in Bastek & Kochmann (2023): PyTorch L-BFGS with Strong-Wolfe line search.
    optimizer = torch.optim.LBFGS(
        model.parameters(),
        lr=lr,
        max_iter=max_iter,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-9,
        tolerance_change=1e-12,
    )

    history = []

    def closure():
        optimizer.zero_grad()
        loss = energy(model, xy)
        loss.backward()
        history.append(loss.item())
        return loss

    optimizer.step(closure)
    return model, history


if __name__ == "__main__":
    train()
