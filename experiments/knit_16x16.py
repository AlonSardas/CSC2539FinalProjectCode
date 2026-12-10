import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
sys.path.insert(0, str(ROOT / "Code"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from energy import KnitEnergy, interpolate_pattern  # noqa: E402
from geometry import compute_fundamental_forms, surface  # noqa: E402
from network import DisplacementMLP  # noqa: E402
from train import sample_points, train_adam, train_lbfgs  # noqa: E402


torch.set_default_dtype(torch.float64)
torch.set_num_threads(4)  # many small ops: more threads is slower


def brick_pattern(nx: int = 16, ny: int = 16, brick_w: int = 4, brick_h: int = 2) -> torch.Tensor:
    """(ny, nx) pattern of +-1 bricks: rows of brick_w x brick_h blocks, alternating
    in value and shifted by half a brick on every other row."""
    j = torch.arange(ny)[:, None]
    i = torch.arange(nx)[None, :]
    row = j // brick_h
    brick = (i + (row % 2) * (brick_w // 2)) // brick_w
    return 1.0 - 2.0 * ((brick + row) % 2).to(torch.get_default_dtype())


def summarize(model, knit_energy, pattern, history, final_energy):
    """Scalar diagnostics of the final configuration, on a 32 x 32 grid of points."""
    Lx, Ly = knit_energy.domain_size(pattern)
    g = torch.linspace(0.5 / 32, 1 - 0.5 / 32, 32)
    gx, gy = torch.meshgrid(g * Lx, g * Ly, indexing="xy")
    xy = torch.stack([gx.flatten(), gy.flatten()], dim=1)
    s = interpolate_pattern(pattern, xy, (knit_energy.dx, knit_energy.dy))
    a, b = compute_fundamental_forms(model, xy, s[:, None])
    stretch = torch.linalg.eigvalsh(a.detach()).sqrt()  # principal stretches, 1 = unstretched
    R = surface(model, xy, s[:, None]).detach()
    density = knit_energy.compute_energy_density(model, xy, pattern).detach()
    return {
        "energy_start": history[0],
        "energy_last": history[-1],
        "energy_fresh_points": final_energy,
        "flat_sheet_energy": (Lx * Ly * knit_energy.compute_energy_density(
            DisplacementMLP(domain_size=(Lx, Ly), zero_last_layer=True), xy, pattern
        ).detach().mean()).item(),
        "stretch_min": stretch.min().item(),
        "stretch_median": stretch.median().item(),
        "stretch_max": stretch.max().item(),
        "abs_b_max": b.detach().abs().max().item(),
        "target_abs_b": knit_energy.kappa,
        "density_mean": density.mean().item(),
        "density_max": density.max().item(),
        "z_range": [R[:, 2].min().item(), R[:, 2].max().item()],
        "xy_extent": [(R[:, i].max() - R[:, i].min()).item() for i in range(2)],
    }


def main(args):
    pattern = brick_pattern(args.size, args.size)
    knit_energy = KnitEnergy(kappa=args.kappa)
    Lx, Ly = knit_energy.domain_size(pattern)

    print(f"pattern {tuple(pattern.shape)}, domain {Lx:.1f} x {Ly:.1f}, kappa {args.kappa}, optimizer {args.optimizer}", flush=True)
    if args.optimizer == "adam":
        lr = args.lr or 1e-3
        model, history = train_adam(
            pattern, knit_energy, n_steps=args.steps, batch_size=args.batch, lr=lr, zero_last_layer=False
        )
        x_label = "step"
    else:
        lr = args.lr or 1.0
        model, history = train_lbfgs(
            pattern, knit_energy, n_epochs=args.epochs, n_points=args.points, lr=lr, zero_last_layer=False
        )
        x_label = "epoch"

    print("training done; evaluating on fresh points", flush=True)
    # final energy on a fresh, larger set of points (in chunks to limit memory)
    xy = sample_points(2**15, hi=(Lx, Ly), seed=1)
    density = torch.cat(
        [knit_energy.compute_energy_density(model, c, pattern).detach() for c in xy.split(2**10)]
    )
    final_energy = (Lx * Ly * density.mean()).item()
    print(f"energy: start {history[0]:.6g}, last {x_label} {history[-1]:.6g}, fresh points {final_energy:.6g}")

    print("computing diagnostics and figure", flush=True)
    # final surface on a regular grid
    n = 96
    gx, gy = torch.meshgrid(torch.linspace(0, Lx, n), torch.linspace(0, Ly, n), indexing="xy")
    grid_xy = torch.stack([gx.flatten(), gy.flatten()], dim=1)
    with torch.no_grad():
        s = interpolate_pattern(pattern, grid_xy, (knit_energy.dx, knit_energy.dy))
        R = surface(model, grid_xy, s[:, None]).reshape(n, n, 3).numpy()
    colors = plt.cm.coolwarm((s.reshape(n, n).numpy() + 1) / 2)

    fig = plt.figure(figsize=(15, 4.5))
    ax = fig.add_subplot(1, 3, 1)
    ax.imshow(pattern, origin="lower", extent=(0, Lx, 0, Ly), cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_title("stitch pattern s")

    ax = fig.add_subplot(1, 3, 2)
    ax.semilogy(history, alpha=0.4 if args.optimizer == "adam" else 1.0)
    if args.optimizer == "adam":  # noisy batch energy: also show a moving average
        window = min(50, len(history))
        ax.semilogy(np.arange(window - 1, len(history)), np.convolve(history, np.ones(window) / window, "valid"))
    ax.set_xlabel(x_label)
    ax.set_ylabel("energy")
    ax.set_title(f"energy vs {x_label}")

    ax = fig.add_subplot(1, 3, 3, projection="3d")
    ax.plot_surface(R[..., 0], R[..., 1], R[..., 2], facecolors=colors, linewidth=0, antialiased=True)
    ax.set_box_aspect(np.maximum(np.ptp(R.reshape(-1, 3), axis=0), 1e-3))
    ax.set_title(f"final surface, energy = {final_energy:.4g}")

    fig.tight_layout()
    run = f"steps{args.steps}_batch{args.batch}" if args.optimizer == "adam" else f"epochs{args.epochs}_points{args.points}"
    name = f"knit_{args.size}x{args.size}_kappa{args.kappa:g}_{args.optimizer}_{run}_lr{lr:g}"
    fig_path = PROJECT / "Figures" / "Tests" / f"{name}.png"
    result_path = PROJECT / "Results" / "Tests" / f"{name}.pt"
    for path in (fig_path, result_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150)
    torch.save({"state_dict": model.state_dict(), "history": history}, result_path)
    summary = {"args": vars(args), **summarize(model, knit_energy, pattern, history, final_energy)}
    summary_path = result_path.with_suffix(".json")
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    for path in (fig_path, result_path, summary_path):
        print("saved", path.relative_to(PROJECT))
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=16, help="stitches per side")
    parser.add_argument("--kappa", type=float, default=1.0, help="scale of the preferred curvature")
    parser.add_argument("--optimizer", choices=["lbfgs", "adam"], default="lbfgs")
    parser.add_argument("--lr", type=float, default=None, help="default: 1 (lbfgs), 1e-3 (adam)")
    parser.add_argument("--epochs", type=int, default=100, help="lbfgs")
    parser.add_argument("--points", type=int, default=2**11, help="lbfgs: fixed collocation points")
    parser.add_argument("--steps", type=int, default=3000, help="adam")
    parser.add_argument("--batch", type=int, default=512, help="adam: fresh points per step")
    main(parser.parse_args())
