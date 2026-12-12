import time

import torch

from neuralstitches.energy import KnitShellMaterial
from neuralstitches.network import DisplacementMLP
from neuralstitches.utils.ioutils import log_progress


def train_on_predefined_patterns(
    patterns: list[torch.Tensor],
    knit_energy: KnitShellMaterial,
    n_steps: int = 3000,
    batch_size: int = 512,
    lr: float = 1e-2,
    seed: int = 0,
    xy_init_scale: float = 10.0,
    log_every: int = 100,
    model: DisplacementMLP | None = None,
    on_snapshot=None,
    snapshot_every: int = 0,
):
    """Train one network on several fixed stitch patterns at once with Adam.

    The network takes (x, y) and the whole flattened pattern. Each step draws `batch_size` fresh
    Sobol points for every pattern, computes each pattern's total energy and minimizes their mean,
    so all patterns pull on the same weights. All patterns must have the same (Ny, Nx) shape.

    A ready-made model can be given (default: a new network whose first-layer weights of the
    x, y inputs are multiplied by `xy_init_scale`). With snapshot_every > 0, on_snapshot(step, model,
    history) is called at the start and every that many steps (the caller decides what to save).
    Returns the trained model and the history: one list of per-pattern energies for each step.
    """
    if len({tuple(p.shape) for p in patterns}) != 1:
        raise ValueError("all patterns must have the same shape")
    domain = knit_energy.domain_size(Nx=patterns[0].shape[1], Ny=patterns[0].shape[0])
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

    history = []
    start = time.perf_counter()
    if on_snapshot and snapshot_every:
        on_snapshot(0, model, history)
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
            log_progress("step", step + 1, n_steps, sum(history[-1]) / n_patterns, start)
        if on_snapshot and snapshot_every and (step + 1) % snapshot_every == 0:
            on_snapshot(step + 1, model, history)
    return model, history
