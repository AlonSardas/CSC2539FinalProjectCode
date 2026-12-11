import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
sys.path.insert(0, str(ROOT / "Code"))

import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from energy import KnitEnergy  # noqa: E402
from geometry import compute_fundamental_forms  # noqa: E402
from network import DisplacementMLP  # noqa: E402
from patterns import load_knit_pattern  # noqa: E402
from plotting import plot_energy_maps, plot_result  # noqa: E402
from train import sample_points, train_adam, train_lbfgs, train_lbfgs_continuation  # noqa: E402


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
    surface = model.surface(pattern)
    a, b = compute_fundamental_forms(surface, xy)
    stretch = torch.linalg.eigvalsh(a.detach()).sqrt()  # principal stretches, 1 = unstretched
    R = surface(xy).detach()
    density = knit_energy.compute_energy_density(model, xy, pattern).detach()
    return {
        "energy_start": history[0],
        "energy_last": history[-1],
        "energy_fresh_points": final_energy,
        "flat_sheet_energy": (Lx * Ly * knit_energy.compute_energy_density(
            DisplacementMLP(pattern_dim=model.pattern_dim, domain_size=(Lx, Ly), zero_last_layer=True), xy, pattern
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
    if args.pattern_file:
        pattern = load_knit_pattern(args.pattern_file)
        tag = Path(args.pattern_file).stem
    else:
        pattern = brick_pattern(args.size, args.size)
        tag = f"{args.size}x{args.size}"
    knit_energy = KnitEnergy(kappa=args.kappa, derivatives=args.derivatives, interpolate=args.interpolate)
    Lx, Ly = knit_energy.domain_size(pattern)

    print(f"pattern {tuple(pattern.shape)}, domain {Lx:.1f} x {Ly:.1f}, kappa {args.kappa}, optimizer {args.optimizer}", flush=True)
    kappas, steps = None, None
    torch.manual_seed(0)
    model0 = DisplacementMLP(pattern_dim=0 if args.xy_only else pattern.numel(), domain_size=(Lx, Ly), zero_last_layer=False)
    if args.optimizer == "adam":
        lr = args.lr or 1e-3
        model, history = train_adam(
            pattern, knit_energy, n_steps=args.steps, batch_size=args.batch, lr=lr, zero_last_layer=False, model=model0
        )
        x_label = "step"
    elif args.continuation:
        lr = args.lr or 1.0
        model, history, kappas, steps = train_lbfgs_continuation(
            pattern, knit_energy, n_epochs=args.epochs, n_steps=args.continuation, n_points=args.points, lr=lr, zero_last_layer=False,
            settle_epochs=args.settle_epochs
        )
        x_label = "epoch"
    else:
        lr = args.lr or 1.0
        model, history = train_lbfgs(
            pattern, knit_energy, n_epochs=args.epochs, n_points=args.points, lr=lr, zero_last_layer=False, model=model0
        )
        x_label = "epoch"

    print("training done; evaluating on fresh points", flush=True)
    # final energy on a fresh, larger set of points (in chunks to limit memory)
    xy = sample_points(2**15, hi=(Lx, Ly), seed=1)
    terms = [torch.cat(t) for t in zip(*[
        [x.detach() for x in knit_energy.compute_energy_terms(model, c, pattern)] for c in xy.split(2**10)
    ])]
    final_energy = (Lx * Ly * (terms[0] + terms[1]).mean()).item()
    final_stretching, final_bending = [(Lx * Ly * t.mean()).item() for t in terms]
    print(f"energy: start {history[0]:.6g}, last {x_label} {history[-1]:.6g}, fresh points {final_energy:.6g} (stretching {final_stretching:.3g}, bending {final_bending:.3g})")

    print("computing diagnostics and figure", flush=True)
    fig = plot_result(model, knit_energy, pattern, history, x_label, final_energy)
    maps_fig = plot_energy_maps(model, knit_energy, pattern)

    run = f"steps{args.steps}_batch{args.batch}" if args.optimizer == "adam" else f"epochs{args.epochs}_points{args.points}"
    deriv = ("_xyonly" if args.xy_only else "") + ("_interp" if args.interpolate else "") + ("" if args.derivatives == "autograd" else "_fd") + (f"_cont{args.continuation}" if args.continuation else "")
    name = f"knit_{tag}_kappa{args.kappa:g}_{args.optimizer}_{run}_lr{lr:g}{deriv}"
    fig_path = PROJECT / "Figures" / "Tests" / f"{name}.png"
    result_path = PROJECT / "Results" / "Tests" / f"{name}.pt"
    for path in (fig_path, result_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150)
    maps_path = fig_path.with_name(fig_path.stem + "_energy_maps.png")
    maps_fig.savefig(maps_path, dpi=150)
    material = {k: getattr(knit_energy, k) for k in ("h", "nu", "young", "dx", "dy", "kappa", "interpolate")}
    config = {"pattern": pattern, "pattern_dim": model.pattern_dim, "material": material, "x_label": x_label, "final_energy": final_energy, "args": vars(args)}
    torch.save({"state_dict": model.state_dict(), "history": history, "config": config, "kappas": kappas, "steps": steps}, result_path)
    summary = {"args": vars(args), **summarize(model, knit_energy, pattern, history, final_energy), "energy_stretching_fresh": final_stretching, "energy_bending_fresh": final_bending, "energy_history": history, "kappa_per_epoch": kappas, "continuation_steps": None if steps is None else [{k: v for k, v in st.items() if k != "state_dict"} for st in steps]}
    summary_path = result_path.with_suffix(".json")
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "energy_history"}, indent=2))
    for path in (fig_path, result_path, summary_path):
        print("saved", path.relative_to(PROJECT))
    if args.show:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pattern-file", default=None, help="K/P pattern file (one patch, tiling header ignored)")
    parser.add_argument("--size", type=int, default=16, help="brick pattern: stitches per side (if no --pattern-file)")
    parser.add_argument("--show", action="store_true", help="open the interactive figure at the end")
    parser.add_argument("--derivatives", choices=["autograd", "finite_difference"], default="autograd")
    parser.add_argument("--kappa", type=float, default=1.0, help="scale of the preferred curvature")
    parser.add_argument("--optimizer", choices=["lbfgs", "adam"], default="lbfgs")
    parser.add_argument("--lr", type=float, default=None, help="default: 1 (lbfgs), 1e-3 (adam)")
    parser.add_argument("--continuation", type=int, default=0, help="lbfgs: ramp kappa in this many steps (epochs are split evenly)")
    parser.add_argument("--settle-epochs", type=int, default=20, help="continuation: epochs of the last step")
    parser.add_argument("--interpolate", action="store_true", help="blend the preferred curvature bilinearly between cell centers (default: per-cell values)")
    parser.add_argument("--xy-only", action="store_true", help="network takes only (x, y), not the pattern")
    parser.add_argument("--epochs", type=int, default=100, help="lbfgs")
    parser.add_argument("--points", type=int, default=2**11, help="lbfgs: fixed collocation points")
    parser.add_argument("--steps", type=int, default=3000, help="adam")
    parser.add_argument("--batch", type=int, default=512, help="adam: fresh points per step")
    main(parser.parse_args())
