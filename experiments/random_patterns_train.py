"""Train one network on a stream of random patterns and compare it with xy-only networks on evaluation patterns.

Evaluation patterns (generated with a separate seed) are never trained on. For each one an xy-only network is trained on that
pattern alone: its energy is the reference. At every snapshot the big network's energy on the evaluation
patterns is compared with it: gap = (network - reference) / reference.

Every run creates its own folder  <results-dir>/<yr_mon_day_HH_MM_SS>/  with
  config.json, eval_patterns.pt     what was run, the evaluation patterns
  log.txt                     the printed log
  snapshots/step_NNNNN.pt     the network every --snapshot-every steps (with the evaluation energies and gaps)
  history.json                the mean batch energy at every step
  final.json                  the final energies, references and gaps
The reference energies are computed once and kept in  <results-dir>/baselines_*.pt  for the next runs.

  python experiments/random_patterns_train.py --steps 20000 --snapshot-every 1000
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import torch

from neuralstitches.energy import KnitShellMaterial
from neuralstitches.network import DisplacementMLP
from neuralstitches.pattern_fields import sample_field_patterns
from neuralstitches.random_patterns import evaluate_energies, train_on_random_patterns
from neuralstitches.train import sample_points, train_adam
from predefined_train import Tee
from run_knit import cpu_state


def xy_only_references(material, patterns, eval_xy, args, cache):
    """The energy of an xy-only network trained on each pattern alone, on the points eval_xy (cached)."""
    if cache.exists():
        print("reference energies from", cache, flush=True)
        return torch.load(cache)["energies"]
    Ny, Nx = patterns.shape[1:]
    domain = material.domain_size(Nx=Nx, Ny=Ny)
    energies = []
    for k, pattern in enumerate(patterns):
        model = DisplacementMLP(pattern_dim=0, domain_size=domain, zero_last_layer=False)
        train_adam(pattern, material, n_steps=args.baseline_steps, batch_size=512, lr=0.01, seed=k, zero_last_layer=False,
                   model=model, log_every=10**9)
        energies.append(evaluate_energies(material, model, pattern[None], eval_xy)[0])
        print(f"reference {k}: xy-only energy {energies[-1]:.4f}", flush=True)
    torch.save({"energies": energies}, cache)
    return energies


def main(args):
    run_dir = Path(args.results_dir) / datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
    (run_dir / "snapshots").mkdir(parents=True)
    sys.stdout = Tee(sys.__stdout__, open(run_dir / "log.txt", "w"))
    print(f"run folder {run_dir}", flush=True)

    torch.set_default_dtype(getattr(torch, args.dtype))
    torch.set_default_device(args.device)
    material = KnitShellMaterial(kappa=args.kappa)
    Lx, Ly = material.domain_size(Nx=args.size, Ny=args.size)
    eval_patterns = sample_field_patterns(args.n_eval, Ny=args.size, Nx=args.size, seed=args.eval_seed).to(args.device)
    eval_xy = sample_points(args.eval_points, hi=(Lx, Ly), seed=1)
    print(f"device {args.device}, dtype {args.dtype}, {args.n_eval} evaluation patterns (seed {args.eval_seed}), domain {Lx:.1f} x {Ly:.1f}", flush=True)
    (run_dir / "config.json").write_text(json.dumps({"args": vars(args)}, indent=2))
    torch.save(eval_patterns.cpu(), run_dir / "eval_patterns.pt")

    cache = Path(args.results_dir) / f"baselines_seed{args.eval_seed}_n{args.n_eval}_size{args.size}_steps{args.baseline_steps}_kappa{args.kappa:g}_pts{args.eval_points}_{args.dtype}.pt"
    reference = xy_only_references(material, eval_patterns, eval_xy, args, cache)

    def gaps_of(energies):
        return [(e - r) / r for e, r in zip(energies, reference)]

    def on_snapshot(step, model, history):
        energies = evaluate_energies(material, model, eval_patterns, eval_xy)
        gaps = gaps_of(energies)
        torch.save({"epoch": step, "kappa": material.kappa, "state_dict": cpu_state(model.state_dict()), "energies": energies, "gaps": gaps},
                   run_dir / "snapshots" / f"step_{step:05d}.pt")
        (run_dir / "history.json").write_text(json.dumps(history))
        print(f"snapshot step {step}: mean gap {100 * sum(gaps) / len(gaps):.1f}%  per pattern {[round(100 * g, 1) for g in gaps]}", flush=True)

    model, history = train_on_random_patterns(
        material, n_steps=args.steps, n_patterns=args.patterns_per_step, n_points=args.points, lr=args.lr, seed=args.seed,
        size=(args.size, args.size), xy_init_scale=args.xy_init_scale, snapshot_every=args.snapshot_every, on_snapshot=on_snapshot,
    )
    energies = evaluate_energies(material, model, eval_patterns, eval_xy)
    gaps = gaps_of(energies)
    print(f"final: mean gap {100 * sum(gaps) / len(gaps):.1f}%  energies {[round(e, 3) for e in energies]}  references {[round(r, 3) for r in reference]}", flush=True)
    (run_dir / "history.json").write_text(json.dumps(history))
    torch.save(cpu_state(model.state_dict()), run_dir / "final_model.pt")
    (run_dir / "final.json").write_text(json.dumps({"args": vars(args), "energies": energies, "references": reference, "gaps": gaps}, indent=2))
    print("saved", run_dir)
    if args.device.startswith("cuda"):
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="../Results/Runs", help="the run folder is created inside this one")
    parser.add_argument("--kappa", type=float, default=1.0)
    parser.add_argument("--size", type=int, default=10, help="stitches per side")
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--patterns-per-step", type=int, default=8, help="new random patterns in every step")
    parser.add_argument("--points", type=int, default=4096, help="Sobol points per step, shared by the patterns")
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--xy-init-scale", type=float, default=10.0, help="extra factor on the initial first-layer weights of the x, y inputs")
    parser.add_argument("--n-eval", type=int, default=10, help="number of evaluation patterns")
    parser.add_argument("--eval-seed", type=int, default=10000, help="seed of the evaluation patterns (keep away from --seed)")
    parser.add_argument("--baseline-steps", type=int, default=1500, help="Adam steps of each xy-only reference network")
    parser.add_argument("--snapshot-every", type=int, default=1000)
    parser.add_argument("--eval-points", type=int, default=2**13, help="shared points for the evaluation energies")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=["float64", "float32"], default="float32")
    parser.add_argument("--seed", type=int, default=0)
    main(parser.parse_args())
