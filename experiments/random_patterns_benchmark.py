"""Make a benchmark for the random-patterns training: evaluation patterns and the best energy for each.

The evaluation patterns are generated with their own seed (see neuralstitches.pattern_fields) and are never
trained on. For each one an xy-only network is trained on that pattern alone; its energy is the reference
that random_patterns_train.py compares the big network against. The benchmark is made once and reused.

Creates  <results-dir>/<name>/  with
  config.json         the settings (size, kappa, number of patterns, seeds, the points the energies are measured at)
  patterns.pt         the evaluation patterns, shape (n, Ny, Nx); patterns.json is the same values, readable anywhere
  references.json     the xy-only energy of each pattern, and the energy of the flat sheet (where the training starts)
  histories.json      the energy of every training step of each xy-only network (for the plot)
  models/xy_only_K.pt the xy-only network of pattern K
  log.txt             the printed log

  python experiments/random_patterns_benchmark.py --n 10 --seed 10000
"""
import argparse
import json
import sys
from pathlib import Path

import torch

from neuralstitches.energy import KnitShellMaterial
from neuralstitches.experiment_tools import cpu_state
from neuralstitches.utils.ioutils import Tee
from neuralstitches.network import DisplacementMLP
from neuralstitches.pattern_fields import DEFAULT_FAMILY, PATTERN_FAMILIES, sample_field_patterns
from neuralstitches.random_patterns import evaluate_energies
from neuralstitches.train import sample_points, train_single_pattern


def main(args):
    name = args.name or f"fields_{'' if args.pattern_family == 'tanh' else args.pattern_family + '_'}{args.size}x{args.size}_n{args.n}{'' if args.snap_fraction == 0 else '_snap' + str(round(args.snap_fraction * args.n))}_seed{args.seed}_kappa{args.kappa:g}_steps{args.steps}_pts{args.batch}"
    bench_dir = Path(args.results_dir) / name
    if bench_dir.exists():
        sys.exit(f"{bench_dir} exists already: the benchmark is made once; pick another --name or remove it")
    (bench_dir / "models").mkdir(parents=True)
    sys.stdout = Tee(sys.__stdout__, open(bench_dir / "log.txt", "w"))
    print(f"benchmark folder {bench_dir}", flush=True)

    torch.set_default_dtype(getattr(torch, args.dtype))
    torch.set_default_device(args.device)
    material = KnitShellMaterial(kappa=args.kappa)
    Lx, Ly = material.domain_size(Nx=args.size, Ny=args.size)
    patterns = sample_field_patterns(args.n, Ny=args.size, Nx=args.size, seed=args.seed, family=args.pattern_family, snap_fraction=args.snap_fraction).to(args.device)
    eval_xy = sample_points(args.eval_points, hi=(Lx, Ly), seed=args.eval_points_seed)
    (bench_dir / "config.json").write_text(json.dumps({"args": vars(args), "name": name}, indent=2))
    torch.save(patterns.cpu(), bench_dir / "patterns.pt")
    (bench_dir / "patterns.json").write_text(json.dumps({"seed": args.seed, "patterns": patterns.cpu().tolist()}))  # readable copy, shape (n, Ny, Nx)

    flat_model = DisplacementMLP(pattern_dim=0, domain_size=(Lx, Ly), zero_last_layer=True)  # zero displacement: the flat sheet
    flat_energies = evaluate_energies(material, flat_model, patterns, eval_xy)
    print("flat-sheet energy per pattern:", [round(e, 4) for e in flat_energies], flush=True)
    references, histories = [], []
    for k, pattern in enumerate(patterns):
        model = DisplacementMLP(pattern_dim=0, domain_size=(Lx, Ly), zero_last_layer=False)
        _, history = train_single_pattern(pattern, material, n_steps=args.steps, batch_size=args.batch, lr=args.lr, seed=k, zero_last_layer=False, model=model, log_every=500)
        histories.append(history)
        references.append(evaluate_energies(material, model, pattern[None], eval_xy)[0])
        torch.save(cpu_state(model.state_dict()), bench_dir / "models" / f"xy_only_{k}.pt")
        print(f"pattern {k}: xy-only energy {references[-1]:.4f}", flush=True)
    (bench_dir / "references.json").write_text(json.dumps({"energies": references, "flat_energies": flat_energies}, indent=2))
    (bench_dir / "histories.json").write_text(json.dumps(histories))
    print("saved", bench_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="../Results/Benchmarks")
    parser.add_argument("--name", default=None, help="folder name (default: from the settings)")
    parser.add_argument("--n", type=int, default=10, help="number of evaluation patterns")
    parser.add_argument("--seed", type=int, default=10000, help="seed of the evaluation patterns (keep it away from the training seed)")
    parser.add_argument("--pattern-family", choices=sorted(PATTERN_FAMILIES), default=DEFAULT_FAMILY, help="the kind of random patterns (see neuralstitches.pattern_fields); the benchmark made on 2026-12-12 is tanh")
    parser.add_argument("--snap-fraction", type=float, default=0.3, help="the share of the evaluation patterns that is snapped to +-1 (the last ones: 0.3 of 10 is 3)")
    parser.add_argument("--size", type=int, default=10, help="stitches per side")
    parser.add_argument("--kappa", type=float, default=1.0)
    parser.add_argument("--steps", type=int, default=3000, help="Adam steps of each xy-only reference network")
    parser.add_argument("--batch", type=int, default=2**14, help="fresh points per step of each reference network")
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--eval-points", type=int, default=2**14, help="points the energies are measured at, shared by all")
    parser.add_argument("--eval-points-seed", type=int, default=1, help="seed of those points")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=["float64", "float32"], default="float32")
    main(parser.parse_args())
