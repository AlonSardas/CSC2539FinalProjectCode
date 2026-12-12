import time

import torch

from .energy import KnitEnergy
from .network import DisplacementMLP
from .train import _log


def train_on_predefined_patterns(
    patterns: list[torch.Tensor],
    knit_energy: KnitEnergy,
    n_steps: int = 3000,
    batch_size: int = 512,
    lr: float = 1e-2,
    seed: int = 0,
    xy_init_scale: float = 10.0,
    log_every: int = 100,
    model: DisplacementMLP | None = None,
    snapshots: list | None = None,
    snapshot_every: int = 0,
):
    """Train one network on several fixed stitch patterns at once with Adam.

    The network takes (x, y) and the whole flattened pattern. Each step draws `batch_size` fresh
    Sobol points for every pattern, computes each pattern's total energy and minimizes their mean,
    so all patterns pull on the same weights. All patterns must have the same (Ny, Nx) shape.

    A ready-made model can be given (default: a new network whose first-layer weights of the
    x, y inputs are multiplied by `xy_init_scale`). With snapshot_every > 0 a copy of the weights
    is appended to `snapshots` at the start and every that many steps, as
    {"epoch", "kappa", "state_dict"}.
    Returns the trained model and the history: one list of per-pattern energies for each step.
    """
    if len({tuple(p.shape) for p in patterns}) != 1:
        raise ValueError("all patterns must have the same shape")
    domain = knit_energy.domain_size(patterns[0])
    torch.manual_seed(seed)
    if model is None:
        model = DisplacementMLP(pattern_dim=patterns[0].numel(), domain_size=domain, zero_last_layer=False)
        with torch.no_grad():
            model.hidden[0].weight[:, :2] *= xy_init_scale  # first-layer weights of the x, y inputs
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # successive draws continue the same scrambled Sobol sequence: no point is repeated
    engine = torch.quasirandom.SobolEngine(dimension=2, scramble=True, seed=seed)
    size = torch.tensor(domain, dtype=torch.get_default_dtype())
    n_patterns = len(patterns)

    def snapshot(epoch: int) -> None:
        snapshots.append({"epoch": epoch, "kappa": knit_energy.kappa, "state_dict": {k: v.clone() for k, v in model.state_dict().items()}})

    history = []
    start = time.perf_counter()
    if snapshots is not None and snapshot_every:
        snapshot(0)
    for step in range(n_steps):
        points = engine.draw(n_patterns * batch_size, dtype=torch.get_default_dtype()).to(size.device) * size
        optimizer.zero_grad()
        energies = torch.stack([
            knit_energy.compute_total_energy(model, xy, pattern)
            for xy, pattern in zip(points.split(batch_size), patterns)
        ])
        energies.mean().backward()
        optimizer.step()
        history.append(energies.tolist())
        if (step + 1) % log_every == 0 or step + 1 == n_steps:
            _log("step", step + 1, n_steps, sum(history[-1]) / n_patterns, start)
        if snapshots is not None and snapshot_every and (step + 1) % snapshot_every == 0:
            snapshot(step + 1)
    return model, history
