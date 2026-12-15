import time

import torch

from neuralstitches.energy import KnitShellMaterial
from neuralstitches.geometry import mean_unit_normal
from neuralstitches.network import DisplacementMLP
from neuralstitches.utils.ioutils import log_progress


def sample_points(n: int, lo=(0.0, 0.0), hi=(1.0, 1.0), seed: int = 0) -> torch.Tensor:
    """Sobol collocation points in the rectangular (x, y) domain, shape (n, 2)."""
    engine = torch.quasirandom.SobolEngine(dimension=2, scramble=True, seed=seed)
    device = torch.get_default_device()
    u = engine.draw(n, dtype=torch.get_default_dtype()).to(device)
    lo = torch.tensor(lo)
    hi = torch.tensor(hi)
    return lo + u * (hi - lo)



def _lbfgs_epochs(model, knit_energy, xy, pattern, n_epochs, lr, log_name, epoch_offset=0, total_epochs=None, start=None, log_every=1, snapshot_every=0, snapshots=None):
    """Run n_epochs of L-BFGS (Strong-Wolfe) from the current weights, with a fresh optimizer."""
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

    total_epochs = total_epochs or n_epochs
    start = start or time.perf_counter()
    history = []
    if snapshot_every and epoch_offset == 0:  # the initial network, epoch 0
        snapshots.append({"epoch": 0, "state_dict": {k: v.clone() for k, v in model.state_dict().items()}})
    for epoch in range(n_epochs):
        history.append(optimizer.step(closure).item())
        done = epoch_offset + epoch + 1
        if done % log_every == 0 or done == total_epochs:
            log_progress(log_name, done, total_epochs, history[-1], start)
        if snapshot_every and done % snapshot_every == 0:
            snapshots.append({"epoch": done, "state_dict": {k: v.clone() for k, v in model.state_dict().items()}})
    return history


def train_lbfgs(
    pattern: torch.Tensor,
    knit_energy: KnitShellMaterial,
    n_epochs: int = 100,
    n_points: int = 2**11,
    lr: float = 1.0,
    seed: int = 0,
    zero_last_layer: bool = True,
    log_every: int = 1,
    model: DisplacementMLP | None = None,
    snapshot_every: int = 0,
    snapshots: list | None = None,
):
    """Minimize the total energy with L-BFGS (Strong-Wolfe line search).

    One epoch is one optimizer.step, i.e. up to max_iter = 20 L-BFGS iterations.
    A ready-made model can be given (default: a new network taking the whole pattern).
    With snapshot_every > 0, a copy of the weights at the start (epoch 0) and after every that
    many epochs is appended to the list `snapshots` as {"epoch", "state_dict"}.
    Returns the trained model and the energy at the start of each epoch.
    """
    domain = knit_energy.domain_size(Nx=pattern.shape[1], Ny=pattern.shape[0])
    torch.manual_seed(seed)
    model = model or DisplacementMLP(pattern_dim=pattern.numel(), domain_size=domain, zero_last_layer=zero_last_layer)
    xy = sample_points(n_points, hi=domain, seed=seed)
    history = _lbfgs_epochs(
        model, knit_energy, xy, pattern, n_epochs, lr, "epoch", log_every=log_every,
        snapshot_every=snapshot_every, snapshots=snapshots,
    )
    return model, history


def train_lbfgs_continuation(
    pattern: torch.Tensor,
    knit_energy: KnitShellMaterial,
    n_epochs: int = 100,
    n_steps: int = 10,
    n_points: int = 2**11,
    lr: float = 1.0,
    seed: int = 0,
    zero_last_layer: bool = True,
    settle_epochs: int | None = None,
):
    """L-BFGS with continuation in kappa: kappa grows in n_steps equal steps up to the value of
    knit_energy.kappa, and each step continues from the previous step's weights.

    n_epochs is split evenly over the steps, except that the last step runs settle_epochs
    (default: the same as the others) to settle at the final kappa. Returns the trained model, the energy
    history (each epoch at its own kappa), the kappa of each epoch, and per-step records
    {kappa, energy, stretching, bending, state_dict} on the training points.
    """
    final_kappa = knit_energy.kappa
    epochs_per_step = n_epochs // n_steps
    step_epochs = [epochs_per_step] * (n_steps - 1) + [settle_epochs or epochs_per_step]
    domain = knit_energy.domain_size(Nx=pattern.shape[1], Ny=pattern.shape[0])
    torch.manual_seed(seed)
    model = DisplacementMLP(pattern_dim=pattern.numel(), domain_size=domain, zero_last_layer=zero_last_layer)
    xy = sample_points(n_points, hi=domain, seed=seed)
    Lx, Ly = domain

    history, kappas, steps = [], [], []
    start = time.perf_counter()
    for k in range(1, n_steps + 1):
        knit_energy.kappa = final_kappa * k / n_steps
        history += _lbfgs_epochs(
            model, knit_energy, xy, pattern, step_epochs[k - 1], lr, f"epoch (kappa {knit_energy.kappa:.2f})",
            epoch_offset=len(history), total_epochs=sum(step_epochs), start=start,
        )
        kappas += [knit_energy.kappa] * step_epochs[k - 1]
        terms = [torch.cat(t) for t in zip(*[
            [x.detach() for x in knit_energy.compute_energy_terms(model, c, pattern)] for c in xy.split(1024)
        ])]
        stretching, bending = [(Lx * Ly * t.mean()).item() for t in terms]
        steps.append({
            "kappa": knit_energy.kappa, "energy": stretching + bending,
            "stretching": stretching, "bending": bending,
            "state_dict": {k_: v.clone() for k_, v in model.state_dict().items()},
        })
        print(f"step {k}/{n_steps} kappa {knit_energy.kappa:.2f}: stretching {stretching:.4g} bending {bending:.4g}", flush=True)
    knit_energy.kappa = final_kappa
    return model, history, kappas, steps


def rigid_mode_penalty(
    model, pattern, xy, shift_weight: float, tilt_weight: float, spin_weight: float = 0.0, center=(0.0, 0.0)
) -> torch.Tensor:
    """Weak penalty on the rigid motions the energy cannot see, evaluated at the points xy.

    shift_weight * |mean displacement|^2 pins the translation; tilt_weight * |d - z|^2, with d the mean unit normal
    divided by its length, pins the tilt (the flat sheet has normal z); spin_weight * |mean((x - cx) uy - (y - cy) ux)|^2
    pins the spin about z (the center (cx, cy) is the sheet center).
    A rigid motion brings each term to zero, so none of them favours one shape over another. The mean unit normal is
    shorter than 1 on a curved surface; |mean unit normal - z|^2 without the division could only reach zero for a flat one.
    """
    penalty = xy.new_zeros(())
    if shift_weight:
        penalty = penalty + shift_weight * model(xy, pattern.flatten()).mean(0).pow(2).sum()
    if spin_weight:
        # mean of (position relative to the center) x (displacement): largest when they are perpendicular (a swirl), 0 when parallel
        u = model(xy, pattern.flatten())
        c = xy - xy.new_tensor(center)
        penalty = penalty + spin_weight * (c[:, 0] * u[:, 1] - c[:, 1] * u[:, 0]).mean().pow(2)
    if tilt_weight:
        z = torch.tensor([0.0, 0.0, 1.0], dtype=xy.dtype, device=xy.device)
        n = mean_unit_normal(model.surface(pattern), xy)
        penalty = penalty + tilt_weight * (n / (n.norm() + 1e-12) - z).pow(2).sum()
    return penalty


def train_single_pattern(
    pattern: torch.Tensor,
    knit_energy: KnitShellMaterial,
    n_steps: int = 3000,
    batch_size: int = 512,
    lr: float = 1e-3,
    seed: int = 0,
    zero_last_layer: bool = True,
    log_every: int = 100,
    model: DisplacementMLP | None = None,
    ramp: int = 0,
    settle_steps: int | None = None,
    snapshots: list | None = None,
    snapshot_every: int = 0,
    shift_weight: float = 0.0,
    tilt_weight: float = 0.0,
    spin_weight: float = 0.0,
):
    """Minimize the total energy with Adam, using a fresh batch of Sobol points each step.

    A ready-made model can be given (default: a new network taking the whole pattern).
    With ramp = R > 0, kappa grows in R equal stages up to the value of knit_energy.kappa, the
    weights and the Adam state carrying on: n_steps are split evenly over the stages, and the last
    stage runs settle_steps (default: as long as the others). A copy of the weights is appended to
    `snapshots` at the start and at the end of every stage, as {"epoch", "kappa", "state_dict"}.
    Without a ramp, snapshot_every > 0 gives a snapshot at the start and every that many steps.
    shift_weight, tilt_weight and spin_weight add the weak rigid-mode penalties of `rigid_mode_penalty` to the loss.
    Returns the trained model and the (batch) energy at each step, at that step's kappa.
    """
    domain = knit_energy.domain_size(Nx=pattern.shape[1], Ny=pattern.shape[0])
    torch.manual_seed(seed)
    model = model or DisplacementMLP(pattern_dim=pattern.numel(), domain_size=domain, zero_last_layer=zero_last_layer)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # successive draws continue the same scrambled Sobol sequence: no point is repeated
    engine = torch.quasirandom.SobolEngine(dimension=2, scramble=True, seed=seed)
    size = torch.tensor(domain, dtype=torch.get_default_dtype())

    final_kappa = knit_energy.kappa
    stages = max(ramp, 1)
    stage_steps = n_steps // stages if ramp else n_steps
    total_steps = stage_steps * (stages - 1) + (settle_steps or stage_steps) if ramp else n_steps

    def stage_kappa(stage: int) -> float:
        return final_kappa * (stage + 1) / stages

    def snapshot(epoch: int, stage: int) -> None:
        snapshots.append({"epoch": epoch, "kappa": stage_kappa(stage), "state_dict": {k: v.clone() for k, v in model.state_dict().items()}})

    history = []
    start = time.perf_counter()
    if snapshots is not None and (ramp or snapshot_every):
        snapshot(0, 0)
    for step in range(total_steps):
        stage = min(step // stage_steps, stages - 1)
        knit_energy.kappa = stage_kappa(stage) if ramp else final_kappa
        xy = engine.draw(batch_size, dtype=torch.get_default_dtype()).to(size.device) * size
        optimizer.zero_grad()
        loss = knit_energy.compute_total_energy(model, xy, pattern)
        (loss + rigid_mode_penalty(model, pattern, xy, shift_weight, tilt_weight, spin_weight, (domain[0] / 2, domain[1] / 2))).backward()
        optimizer.step()
        history.append(loss.item())
        if (step + 1) % log_every == 0 or step + 1 == total_steps:
            log_progress("step" + (f" (kappa {knit_energy.kappa:.2f})" if ramp else ""), step + 1, total_steps, history[-1], start)
        if snapshots is not None:
            if ramp and (step + 1 == total_steps or (step + 1) % stage_steps == 0 and stage < stages - 1):
                snapshot(step + 1, stage)
            elif not ramp and snapshot_every and (step + 1) % snapshot_every == 0:
                snapshot(step + 1, 0)
    knit_energy.kappa = final_kappa
    return model, history
