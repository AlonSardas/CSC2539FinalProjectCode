import time

import torch

from energy import KnitEnergy
from network import DisplacementMLP


def sample_points(n: int, lo=(0.0, 0.0), hi=(1.0, 1.0), seed: int = 0) -> torch.Tensor:
    """Sobol collocation points in the rectangular (x, y) domain, shape (n, 2)."""
    engine = torch.quasirandom.SobolEngine(dimension=2, scramble=True, seed=seed)
    u = engine.draw(n, dtype=torch.get_default_dtype())
    lo = torch.tensor(lo)
    hi = torch.tensor(hi)
    return lo + u * (hi - lo)


def _log(name: str, i: int, n: int, energy: float, start: float) -> None:
    elapsed = time.perf_counter() - start
    eta = elapsed / i * (n - i)
    print(f"{name} {i}/{n}  energy {energy:.6g}  elapsed {elapsed:.0f}s  eta {eta:.0f}s", flush=True)


def train_lbfgs(
    pattern: torch.Tensor,
    knit_energy: KnitEnergy,
    n_epochs: int = 100,
    n_points: int = 2**11,
    lr: float = 1.0,
    seed: int = 0,
    zero_last_layer: bool = True,
    log_every: int = 1,
):
    """Minimize the total energy with L-BFGS (Strong-Wolfe line search).

    One epoch is one optimizer.step, i.e. up to max_iter = 20 L-BFGS iterations.
    Returns the trained model and the energy at the start of each epoch.
    """
    domain = knit_energy.domain_size(pattern)
    torch.manual_seed(seed)
    model = DisplacementMLP(domain_size=domain, zero_last_layer=zero_last_layer)
    xy = sample_points(n_points, hi=domain, seed=seed)

    # As in Bastek & Kochmann (2023): PyTorch L-BFGS with Strong-Wolfe line search.
    optimizer = torch.optim.LBFGS(
        model.parameters(),
        lr=lr,
        max_iter=20,
        tolerance_grad=1e-20,
        tolerance_change=1e-20,
        line_search_fn="strong_wolfe",
    )

    def closure():
        optimizer.zero_grad()
        loss = knit_energy.compute_total_energy(model, xy, pattern)
        loss.backward()
        return loss

    history = []
    start = time.perf_counter()
    for epoch in range(n_epochs):
        history.append(optimizer.step(closure).item())
        if (epoch + 1) % log_every == 0 or epoch + 1 == n_epochs:
            _log("epoch", epoch + 1, n_epochs, history[-1], start)
    return model, history


def train_adam(
    pattern: torch.Tensor,
    knit_energy: KnitEnergy,
    n_steps: int = 3000,
    batch_size: int = 512,
    lr: float = 1e-3,
    seed: int = 0,
    zero_last_layer: bool = True,
    log_every: int = 100,
):
    """Minimize the total energy with Adam, using a fresh batch of Sobol points each step.

    Returns the trained model and the (batch) energy at each step.
    """
    domain = knit_energy.domain_size(pattern)
    torch.manual_seed(seed)
    model = DisplacementMLP(domain_size=domain, zero_last_layer=zero_last_layer)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # successive draws continue the same scrambled Sobol sequence: no point is repeated
    engine = torch.quasirandom.SobolEngine(dimension=2, scramble=True, seed=seed)
    size = torch.tensor(domain, dtype=torch.get_default_dtype())

    history = []
    start = time.perf_counter()
    for step in range(n_steps):
        xy = engine.draw(batch_size, dtype=torch.get_default_dtype()) * size
        optimizer.zero_grad()
        loss = knit_energy.compute_total_energy(model, xy, pattern)
        loss.backward()
        optimizer.step()
        history.append(loss.item())
        if (step + 1) % log_every == 0 or step + 1 == n_steps:
            _log("step", step + 1, n_steps, history[-1], start)
    return model, history
