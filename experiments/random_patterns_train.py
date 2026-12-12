"""Train one network on a stream of random patterns and compare it with a benchmark.

The benchmark (made once by random_patterns_benchmark.py) has evaluation patterns that are never trained on,
and for each the energy of an xy-only network trained on that pattern alone. At every snapshot the big
network's energy on those patterns is compared with it: gap = (network - reference) / reference.

Every run creates its own folder  <results-dir>/<yr_mon_day_HH_MM_SS>/  with
  config.json                 what was run and which benchmark
  log.txt                     the printed log
  snapshots/step_NNNNN.pt     the network every --snapshot-every steps (with the evaluation energies and gaps)
  history.json                the mean batch energy at every step
  final.json                  the final energies, references and gaps

  python experiments/random_patterns_train.py --benchmark ../Results/Benchmarks/<name> --steps 20000
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import torch

from neuralstitches.energy import KnitShellMaterial
from neuralstitches.random_patterns import evaluate_energies, train_on_random_patterns
from neuralstitches.train import sample_points
from predefined_train import Tee
from run_knit import cpu_state


def main(args):
    bench_dir = Path(args.benchmark)
    bench = json.loads((bench_dir / "config.json").read_text())["args"]
    run_dir = Path(args.results_dir) / datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
    (run_dir / "snapshots").mkdir(parents=True)
    sys.stdout = Tee(sys.__stdout__, open(run_dir / "log.txt", "w"))
    print(f"run folder {run_dir}", flush=True)

    torch.set_default_dtype(getattr(torch, args.dtype))
    torch.set_default_device(args.device)
    size = bench["size"]
    material = KnitShellMaterial(kappa=bench["kappa"])
    Lx, Ly = material.domain_size(Nx=size, Ny=size)
    eval_patterns = torch.load(bench_dir / "patterns.pt").to(args.device)
    reference = json.loads((bench_dir / "references.json").read_text())["energies"]
    eval_xy = sample_points(bench["eval_points"], hi=(Lx, Ly), seed=bench["eval_points_seed"])  # where the references were measured
    print(f"device {args.device}, dtype {args.dtype}, benchmark {bench_dir.name}: {len(reference)} evaluation patterns, domain {Lx:.1f} x {Ly:.1f}", flush=True)
    (run_dir / "config.json").write_text(json.dumps({"args": vars(args), "benchmark": bench}, indent=2))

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
        size=(size, size), xy_init_scale=args.xy_init_scale, snapshot_every=args.snapshot_every, on_snapshot=on_snapshot,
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
    parser.add_argument("--benchmark", required=True, help="a folder made by random_patterns_benchmark.py")
    parser.add_argument("--results-dir", default="../Results/Runs", help="the run folder is created inside this one")
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--patterns-per-step", type=int, default=8, help="new random patterns in every step")
    parser.add_argument("--points", type=int, default=4096, help="Sobol points per step, shared by the patterns")
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--xy-init-scale", type=float, default=10.0, help="extra factor on the initial first-layer weights of the x, y inputs")
    parser.add_argument("--snapshot-every", type=int, default=1000)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=["float64", "float32"], default="float32")
    parser.add_argument("--seed", type=int, default=0, help="seed of the training patterns and points (keep it away from the benchmark seed)")
    main(parser.parse_args())
