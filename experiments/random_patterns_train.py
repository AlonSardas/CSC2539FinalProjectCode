"""Train one network on a stream of random patterns (see neuralstitches.pattern_fields) and save snapshots.

Evaluation is a separate step: random_patterns_evaluate.py measures a saved run on a benchmark.

Every run creates its own folder  <results-dir>/<yr_mon_day_HH_MM_SS>/  with
  config.json                 what was run
  log.txt                     the printed log
  snapshots/step_NNNNN.pt     the network every --snapshot-every steps, and at the last step
  history.json                the mean batch energy at every step
  final_model.pt              the final weights

  python experiments/random_patterns_train.py --steps 20000
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import torch

from neuralstitches.energy import KnitShellMaterial
from neuralstitches.experiment_tools import cpu_state
from neuralstitches.utils.ioutils import Tee
from neuralstitches.pattern_fields import DEFAULT_FAMILY, PATTERN_FAMILIES
from neuralstitches.random_patterns import train_on_random_patterns


def main(args):
    run_dir = Path(args.results_dir) / datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
    (run_dir / "snapshots").mkdir(parents=True)
    sys.stdout = Tee(sys.__stdout__, open(run_dir / "log.txt", "w"))
    print(f"run folder {run_dir}", flush=True)

    torch.set_num_threads(args.threads)  # the random patterns are tiny CPU operations: many threads make each step ~15x slower on a shared machine
    torch.set_default_dtype(getattr(torch, args.dtype))
    torch.set_default_device(args.device)
    material = KnitShellMaterial(kappa=args.kappa)
    Lx, Ly = material.domain_size(Nx=args.size, Ny=args.size)
    print(f"device {args.device}, dtype {args.dtype}, {args.patterns_per_step} random patterns of {args.size}x{args.size} per step, "
          f"{args.points} shared points, domain {Lx:.1f} x {Ly:.1f}", flush=True)
    (run_dir / "config.json").write_text(json.dumps({"args": vars(args)}, indent=2))

    def on_snapshot(step, model, history):
        torch.save({"epoch": step, "kappa": material.kappa, "state_dict": cpu_state(model.state_dict())}, run_dir / "snapshots" / f"step_{step:05d}.pt")
        (run_dir / "history.json").write_text(json.dumps(history))
        print(f"snapshot step {step}", flush=True)

    fixed_patterns = torch.load(Path(args.fixed_patterns) / "patterns.pt").cpu() if args.fixed_patterns else None  # (n, Ny, Nx)
    if fixed_patterns is not None:
        print(f"training only on the {len(fixed_patterns)} patterns of {args.fixed_patterns}", flush=True)
    penalties = []  # the rigid-mode penalty of every step (all 0 without the weights)
    model, history = train_on_random_patterns(
        material, n_steps=args.steps, n_patterns=args.patterns_per_step, n_points=args.points, lr=args.lr, lr_final=args.lr_final, seed=args.seed,
        size=(args.size, args.size), xy_init_scale=args.xy_init_scale, hidden_dim=args.hidden_dim, pattern_family=args.pattern_family, snap_fraction=args.snap_fraction, zero_pattern_columns=args.zero_pattern_columns, fixed_patterns=fixed_patterns, snapshot_every=args.snapshot_every, on_snapshot=on_snapshot,
        shift_weight=args.shift_weight, tilt_weight=args.tilt_weight, spin_weight=args.spin_weight, penalties=penalties,
    )
    if not args.snapshot_every or args.steps % args.snapshot_every:
        on_snapshot(args.steps, model, history)  # the last step is always saved
    (run_dir / "history.json").write_text(json.dumps(history))
    if args.shift_weight or args.tilt_weight or args.spin_weight:
        (run_dir / "penalties.json").write_text(json.dumps(penalties))
    torch.save(cpu_state(model.state_dict()), run_dir / "final_model.pt")
    print("saved", run_dir)
    if args.device.startswith("cuda"):
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="../Results/Runs", help="the run folder is created inside this one")
    parser.add_argument("--size", type=int, default=10, help="stitches per side")
    parser.add_argument("--kappa", type=float, default=1.0)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--patterns-per-step", type=int, default=8, help="new random patterns in every step")
    parser.add_argument("--points", type=int, default=4096, help="Sobol points per step, shared by the patterns")
    parser.add_argument("--lr", type=float, default=1e-2, help="the learning rate at the start")
    parser.add_argument("--lr-final", type=float, default=1e-4, help="the learning rate at the end: it decays smoothly (cosine) from --lr to this; pass the same value as --lr for a constant one")
    parser.add_argument("--xy-init-scale", type=float, default=10.0, help="extra factor on the initial first-layer weights of the x, y inputs")
    parser.add_argument("--hidden-dim", type=int, default=128, help="units per hidden layer (the first of the three hidden layers needs at least as many as the pattern has values, 100, to see all of the pattern)")
    parser.add_argument("--pattern-family", choices=sorted(PATTERN_FAMILIES), default=DEFAULT_FAMILY, help="the kind of random patterns to train on (see neuralstitches.pattern_fields); runs made before 2026-12-13 used tanh")
    parser.add_argument("--snap-fraction", type=float, default=0.25, help="the share of every batch of patterns that is snapped to knit / purl (+1 / -1): 0.25 is 2 of 8; 0 for none")
    parser.add_argument("--zero-pattern-columns", action="store_true", help="start the first-layer weights of the pattern inputs at zero (the networks made before 2026-12-13 did)")
    parser.add_argument("--fixed-patterns", default=None, help="a benchmark folder: train only on its evaluation patterns (all of them in every step), an overfitting test of what the network can reach")
    parser.add_argument("--shift-weight", type=float, default=0.0, help="weight of the penalty on the mean displacement (pins translation); 0: none")
    parser.add_argument("--tilt-weight", type=float, default=0.0, help="weight of the penalty on the direction of the mean unit normal minus z (pins the tilt); 0: none")
    parser.add_argument("--spin-weight", type=float, default=0.0, help="weight of the penalty on the mean spin about z around the sheet center; 0: none")
    parser.add_argument("--snapshot-every", type=int, default=1000)
    parser.add_argument("--threads", type=int, default=1, help="torch CPU threads (the pattern generation is tiny: 1 is fastest)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=["float64", "float32"], default="float32")
    parser.add_argument("--seed", type=int, default=0, help="seed of the training patterns and points (keep it away from a benchmark's seed)")
    main(parser.parse_args())
