import argparse
import copy
import json
import os
from pathlib import Path

import torch

from neuralstitches.energy import KnitShellMaterial
from neuralstitches.geometry import compute_fundamental_forms
from neuralstitches.network import DisplacementMLP
from neuralstitches.patterns import load_knit_pattern
from neuralstitches.train import sample_points, train_single_pattern, train_lbfgs, train_lbfgs_continuation


def cpu_state(state_dict):
    """A copy of a state dict on the CPU, so a result saved on a GPU loads anywhere."""
    return {k: v.detach().cpu() for k, v in state_dict.items()}


def brick_pattern(nx: int = 16, ny: int = 16, brick_w: int = 4, brick_h: int = 2) -> torch.Tensor:
    """(ny, nx) pattern of +-1 bricks: rows of brick_w x brick_h blocks, alternating
    in value and shifted by half a brick on every other row."""
    j = torch.arange(ny)[:, None]
    i = torch.arange(nx)[None, :]
    row = j // brick_h
    brick = (i + (row % 2) * (brick_w // 2)) // brick_w
    return 1.0 - 2.0 * ((brick + row) % 2).to(torch.get_default_dtype())


def energy_terms(knit_energy, model, pattern, points, chunk=1024):
    """Total stretching and bending energy of the model, from the given uniform points (in chunks)."""
    Lx, Ly = knit_energy.domain_size(Nx=pattern.shape[1], Ny=pattern.shape[0])
    terms = [torch.cat(t) for t in zip(*[
        [x.detach() for x in knit_energy.compute_energy_terms(model, c, pattern)] for c in points.split(chunk)
    ])]
    return [(Lx * Ly * t.mean()).item() for t in terms]


def summarize(model, knit_energy, pattern, history, final_energy):
    """Scalar diagnostics of the final configuration, on a 32 x 32 grid of points."""
    Lx, Ly = knit_energy.domain_size(Nx=pattern.shape[1], Ny=pattern.shape[0])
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
    torch.set_default_dtype(getattr(torch, args.dtype))
    torch.set_default_device(args.device)
    if args.device == "cpu":
        torch.set_num_threads(4)  # many small ops: more threads is slower
    print(f"device {args.device}, dtype {args.dtype}", flush=True)
    if args.pattern_file:
        pattern = load_knit_pattern(args.pattern_file)
        tag = Path(args.pattern_file).stem
    else:
        pattern = brick_pattern(args.size, args.size)
        tag = f"{args.size}x{args.size}"
    knit_energy = KnitShellMaterial(kappa=args.kappa, derivatives=args.derivatives, interpolate=args.interpolate)
    Lx, Ly = knit_energy.domain_size(Nx=pattern.shape[1], Ny=pattern.shape[0])

    print(f"pattern {tuple(pattern.shape)}, domain {Lx:.1f} x {Ly:.1f}, kappa {args.kappa}, optimizer {args.optimizer}", flush=True)
    kappas, steps, snapshots = None, None, None
    torch.manual_seed(args.seed)
    model0 = DisplacementMLP(pattern_dim=0 if args.xy_only else pattern.numel(), domain_size=(Lx, Ly), zero_last_layer=False)
    if args.xy_init_scale != 1:
        with torch.no_grad():
            model0.hidden[0].weight[:, :2] *= args.xy_init_scale  # the first-layer weights of the x, y inputs
    if args.optimizer == "adam":
        lr = args.lr or 1e-3
        snapshots = [] if args.continuation or args.snapshot_every else None
        model, history = train_single_pattern(
            pattern, knit_energy, n_steps=args.steps, batch_size=args.batch, lr=lr, zero_last_layer=False, model=model0,
            ramp=args.continuation, settle_steps=args.settle_epochs, snapshots=snapshots, snapshot_every=args.snapshot_every, seed=args.seed,
            shift_weight=args.shift_weight, tilt_weight=args.tilt_weight, spin_weight=args.spin_weight,
        )
        x_label = "step"
    elif args.continuation:
        lr = args.lr or 1.0
        model, history, kappas, steps = train_lbfgs_continuation(
            pattern, knit_energy, n_epochs=args.epochs, n_steps=args.continuation, n_points=args.points, lr=lr, zero_last_layer=False,
            settle_epochs=args.settle_epochs, seed=args.seed
        )
        x_label = "epoch"
    else:
        lr = args.lr or 1.0
        snapshots = [] if args.snapshot_every else None
        model, history = train_lbfgs(
            pattern, knit_energy, n_epochs=args.epochs, n_points=args.points, lr=lr, zero_last_layer=False, model=model0,
            snapshot_every=args.snapshot_every, snapshots=snapshots, seed=args.seed,
        )
        x_label = "epoch"

    print("training done; evaluating on fresh points", flush=True)
    # final energy on a fresh, larger set of points (in chunks to limit memory)
    xy = sample_points(2**15, hi=(Lx, Ly), seed=1)
    eval_xy = sample_points(2**15, hi=(Lx, Ly), seed=1)
    final_stretching, final_bending = energy_terms(knit_energy, model, pattern, eval_xy)
    final_energy = final_stretching + final_bending
    print(f"energy: start {history[0]:.6g}, last {x_label} {history[-1]:.6g}, fresh points {final_energy:.6g} (stretching {final_stretching:.3g}, bending {final_bending:.3g})")

    if snapshots:  # energy of the network after every snapshot_every epochs, on the same fresh points
        probe = copy.deepcopy(model)
        final_kappa = knit_energy.kappa
        for snap in snapshots:
            probe.load_state_dict(snap["state_dict"])
            knit_energy.kappa = snap.get("kappa", final_kappa)  # ramp snapshots: energy at their own kappa
            snap["stretching"], snap["bending"] = energy_terms(knit_energy, probe, pattern, eval_xy)
            snap["energy"] = snap["stretching"] + snap["bending"]
            print(f"snapshot epoch {snap['epoch']}: energy {snap['energy']:.4f}" + (f" (kappa {snap['kappa']:.2f})" if "kappa" in snap else ""), flush=True)
        knit_energy.kappa = final_kappa

    print("computing diagnostics", flush=True)

    run = f"steps{args.steps}_batch{args.batch}" if args.optimizer == "adam" else f"epochs{args.epochs}_points{args.points}"
    deriv = ("_xyonly" if args.xy_only else "") + ("_interp" if args.interpolate else "") + ("_float32" if args.dtype == "float32" else "") + (f"_snap{args.snapshot_every}" if args.snapshot_every else "") + (f"_pin{args.shift_weight:g}-{args.tilt_weight:g}-{args.spin_weight:g}" if args.shift_weight or args.tilt_weight or args.spin_weight else "") + (f"_xyscale{args.xy_init_scale:g}" if args.xy_init_scale != 1 else "") + (f"_seed{args.seed}" if args.seed else "") + ("" if args.derivatives == "autograd" else "_fd") + (f"_cont{args.continuation}" if args.continuation else "")
    name = f"knit_{tag}_kappa{args.kappa:g}_{args.optimizer}_{run}_lr{lr:g}{deriv}"
    results_dir = Path(os.environ.get("KNIT_RESULTS", "../Results/Tests"))
    result_path = results_dir / f"{name}.pt"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    material = {k: getattr(knit_energy, k) for k in ("h", "nu", "young", "dx", "dy", "kappa", "interpolate")}
    config = {"pattern": pattern.cpu(), "pattern_dim": model.pattern_dim, "material": material, "x_label": x_label, "final_energy": final_energy, "args": vars(args)}
    for record in (steps or []) + (snapshots or []):
        record["state_dict"] = cpu_state(record["state_dict"])
    torch.save({"state_dict": cpu_state(model.state_dict()), "history": history, "config": config, "kappas": kappas, "steps": steps, "snapshots": snapshots}, result_path)
    summary = {"args": vars(args), **summarize(model, knit_energy, pattern, history, final_energy), "energy_stretching_fresh": final_stretching, "energy_bending_fresh": final_bending, "energy_history": history, "kappa_per_epoch": kappas, "snapshots": None if snapshots is None else [{k: v for k, v in sn.items() if k != "state_dict"} for sn in snapshots], "continuation_steps": None if steps is None else [{k: v for k, v in st.items() if k != "state_dict"} for st in steps]}
    summary_path = result_path.with_suffix(".json")
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "energy_history"}, indent=2))
    for path in (result_path, summary_path):
        print("saved", path)
    if args.device.startswith("cuda"):
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pattern-file", default=None, help="K/P pattern file (one patch, tiling header ignored)")
    parser.add_argument("--size", type=int, default=16, help="brick pattern: stitches per side (if no --pattern-file)")
    parser.add_argument("--derivatives", choices=["autograd", "finite_difference"], default="autograd")
    parser.add_argument("--kappa", type=float, default=1.0, help="scale of the preferred curvature")
    parser.add_argument("--optimizer", choices=["lbfgs", "adam"], default="lbfgs")
    parser.add_argument("--lr", type=float, default=None, help="default: 1 (lbfgs), 1e-3 (adam)")
    parser.add_argument("--continuation", type=int, default=0, help="ramp kappa in this many stages (the epochs or steps are split evenly)")
    parser.add_argument("--settle-epochs", type=int, default=None, help="continuation: epochs (lbfgs) or steps (adam) of the last stage, default as the others")
    parser.add_argument("--interpolate", action="store_true", help="blend the preferred curvature bilinearly between cell centers (default: per-cell values)")
    parser.add_argument("--snapshot-every", type=int, default=0, help="save the network (and its energy) every this many epochs (lbfgs) or steps (adam)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="cpu or cuda (default: cuda if available)")
    parser.add_argument("--dtype", choices=["float64", "float32"], default="float64")
    parser.add_argument("--seed", type=int, default=0, help="random seed of the network initialization and the Sobol points")
    parser.add_argument("--shift-weight", type=float, default=0.0, help="Adam: weight of the penalty on the mean displacement (pins translation)")
    parser.add_argument("--tilt-weight", type=float, default=0.0, help="Adam: weight of the penalty on the mean unit normal minus z (pins rotation)")
    parser.add_argument("--spin-weight", type=float, default=0.0, help="Adam: weight of the penalty on the mean spin about z (pins in-plane rotation)")
    parser.add_argument("--xy-init-scale", type=float, default=1.0, help="extra factor on the initial first-layer weights of the x, y inputs (pattern network)")
    parser.add_argument("--xy-only", action="store_true", help="network takes only (x, y), not the pattern")
    parser.add_argument("--epochs", type=int, default=100, help="lbfgs")
    parser.add_argument("--points", type=int, default=2**11, help="lbfgs: fixed collocation points")
    parser.add_argument("--steps", type=int, default=3000, help="adam")
    parser.add_argument("--batch", type=int, default=512, help="adam: fresh points per step")
    main(parser.parse_args())
