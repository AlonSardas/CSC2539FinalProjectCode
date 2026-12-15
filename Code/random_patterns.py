import math
import time

import torch

from neuralstitches.energy import KnitShellMaterial
from neuralstitches.network import DisplacementMLP
from neuralstitches.pattern_fields import DEFAULT_FAMILY, sample_field_pattern, sample_snapped_pattern, snapped_count
from neuralstitches.train import rigid_mode_penalty
from neuralstitches.utils.ioutils import log_progress


def cosine_lr(step: int, n_steps: int, lr: float, lr_final: float) -> float:
    """The learning rate at `step` (0 .. n_steps - 1): a cosine decay from lr to lr_final over the run."""
    fraction = step / max(n_steps - 1, 1)
    return lr_final + 0.5 * (lr - lr_final) * (1 + math.cos(math.pi * fraction))


def train_on_random_patterns(
    knit_energy: KnitShellMaterial,
    n_steps: int = 20000,
    n_patterns: int = 8,
    n_points: int = 4096,
    lr: float = 1e-2,
    lr_final: float | None = None,
    seed: int = 0,
    size: tuple[int, int] = (10, 10),
    xy_init_scale: float = 10.0,
    hidden_dim: int = 128,
    pattern_family: str = DEFAULT_FAMILY,
    snap_fraction: float = 0.25,
    zero_pattern_columns: bool = False,
    fixed_patterns: torch.Tensor | None = None,
    log_every: int = 100,
    model: DisplacementMLP | None = None,
    on_snapshot=None,
    snapshot_every: int = 0,
    shift_weight: float = 0.0,
    tilt_weight: float = 0.0,
    spin_weight: float = 0.0,
    penalties: list | None = None,
):
    """Train one network on a stream of random patterns (see pattern_fields) with Adam.

    Every step draws n_patterns new patterns of size = (Ny, Nx) and n_points Sobol points that all the
    patterns share, and takes one step on the mean of their energies, so the network never sees the same
    pattern twice. A ready-made model can be given (default: a new network whose first-layer weights of
    the x, y inputs are multiplied by `xy_init_scale`, hidden layers of hidden_dim units; the patterns are of pattern_family, a snap_fraction of each batch snapped to +-1, see pattern_fields; fixed_patterns, a tensor (n, Ny, Nx), replaces the random patterns by those, in every step). With snapshot_every > 0, on_snapshot(step, model,
    history) is called at the start and every that many steps.
    The learning rate is constant (lr), or with lr_final it decays smoothly from lr to lr_final over the run (cosine).
    The energy cannot see rigid motions of the sheet; shift_weight, tilt_weight and spin_weight add train.rigid_mode_penalty
    (mean displacement, mean unit normal - z, spin about the sheet center), averaged over the batch, to the loss (default 0: none).
    The penalty of each step is appended to `penalties`, when a list is given.
    Returns the trained model and the history: the mean energy of the batch at each step (without the penalty).
    """
    Ny, Nx = size
    domain = knit_energy.domain_size(Nx=Nx, Ny=Ny)
    torch.manual_seed(seed)
    if model is None:
        model = DisplacementMLP(pattern_dim=Ny * Nx, domain_size=domain, hidden_dim=hidden_dim, zero_pattern_columns=zero_pattern_columns, zero_last_layer=False)
        with torch.no_grad():
            model.hidden[0].weight[:, :2] *= xy_init_scale  # first-layer weights of the x, y inputs
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # successive draws continue the same scrambled Sobol sequence; the patterns come from their own generator
    engine = torch.quasirandom.SobolEngine(dimension=2, scramble=True, seed=seed)
    generator = torch.Generator().manual_seed(seed)
    domain_size = torch.tensor(domain, dtype=torch.get_default_dtype())
    device = domain_size.device

    history = []
    start = time.perf_counter()
    if on_snapshot and snapshot_every:
        on_snapshot(0, model, history)
    for step in range(n_steps):
        if fixed_patterns is not None:  # an overfitting test: always the same patterns (all of them in every step)
            patterns = fixed_patterns
        else:
            k = snapped_count(n_patterns, snap_fraction)  # exactly this many of the batch are snapped to +-1 (2 of 8 by default)
            patterns = torch.stack(
                [sample_field_pattern(Ny, Nx, pattern_family, generator=generator) for _ in range(n_patterns - k)]
                + [sample_snapped_pattern(Ny, Nx, pattern_family, generator=generator) for _ in range(k)]
            )
        patterns = patterns.to(device=device, dtype=torch.get_default_dtype())
        xy = engine.draw(n_points, dtype=torch.get_default_dtype()).to(device) * domain_size
        if lr_final is not None:
            for group in optimizer.param_groups:
                group["lr"] = cosine_lr(step, n_steps, lr, lr_final)
        optimizer.zero_grad()
        loss = knit_energy.compute_total_energies(model, xy, patterns).mean()
        penalty = loss.new_zeros(())
        if shift_weight or tilt_weight or spin_weight:
            center = (domain[0] / 2, domain[1] / 2)
            penalty = torch.stack([rigid_mode_penalty(model, p, xy, shift_weight, tilt_weight, spin_weight, center) for p in patterns]).mean()
        (loss + penalty).backward()
        optimizer.step()
        history.append(loss.item())
        if penalties is not None:
            penalties.append(penalty.item())
        if (step + 1) % log_every == 0 or step + 1 == n_steps:
            log_progress("step", step + 1, n_steps, history[-1], start)
        if on_snapshot and snapshot_every and (step + 1) % snapshot_every == 0:
            on_snapshot(step + 1, model, history)
    return model, history


def evaluate_energies(
    knit_energy: KnitShellMaterial, model: DisplacementMLP, patterns: torch.Tensor, xy: torch.Tensor, chunk: int = 4
) -> list[float]:
    """The energy of the model on each pattern (B, Ny, Nx) at the shared points xy, a few patterns at a time."""
    energies = []
    for block in patterns.split(chunk):
        energies += knit_energy.compute_total_energies(model, xy, block).detach().tolist()
    return energies
