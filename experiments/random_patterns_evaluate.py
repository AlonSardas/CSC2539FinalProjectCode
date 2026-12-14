"""Evaluate a run of random_patterns_train.py on a benchmark from random_patterns_benchmark.py.

For every snapshot of the run the network's energy on each evaluation pattern of the benchmark is measured, at the
benchmark's points, and compared with the benchmark's reference: gap = (network - reference) / reference.
Writes  <run folder>/evaluation_<benchmark name>.json  and prints the gaps.

  python experiments/random_patterns_evaluate.py ../Results/Runs/<timestamp> --benchmark ../Results/Benchmarks/<name>
"""
import argparse
import json
import sys
from pathlib import Path

import torch

from neuralstitches.energy import KnitShellMaterial
from neuralstitches.network import DisplacementMLP
from neuralstitches.random_patterns import evaluate_energies
from neuralstitches.train import sample_points


def main(args):
    run_dir, bench_dir = Path(args.run_dir), Path(args.benchmark)
    run = json.loads((run_dir / "config.json").read_text())["args"]
    bench = json.loads((bench_dir / "config.json").read_text())["args"]
    if (run["size"], run["kappa"]) != (bench["size"], bench["kappa"]):
        sys.exit(f"the run is {run['size']}x{run['size']} with kappa {run['kappa']:g}, the benchmark {bench['size']}x{bench['size']} with kappa {bench['kappa']:g}")

    torch.set_default_dtype(getattr(torch, args.dtype))
    torch.set_default_device(args.device)
    size = run["size"]
    material = KnitShellMaterial(kappa=run["kappa"])
    Lx, Ly = material.domain_size(Nx=size, Ny=size)
    patterns = torch.load(bench_dir / "patterns.pt").to(args.device)
    reference = json.loads((bench_dir / "references.json").read_text())["energies"]
    eval_xy = sample_points(bench["eval_points"], hi=(Lx, Ly), seed=bench["eval_points_seed"])  # where the references were measured
    paths = sorted((run_dir / "snapshots").glob("step_*.pt"))
    width = torch.load(paths[0])["state_dict"]["hidden.0.weight"].shape[0]  # runs differ in their hidden width
    model = DisplacementMLP(pattern_dim=size * size, domain_size=(Lx, Ly), hidden_dim=width, zero_last_layer=False)

    results = []
    for path in paths:
        snapshot = torch.load(path)
        model.load_state_dict(snapshot["state_dict"])
        energies = evaluate_energies(material, model, patterns, eval_xy)
        gaps = [(e - r) / r for e, r in zip(energies, reference)]
        results.append({"step": snapshot["epoch"], "energies": energies, "gaps": gaps, "mean_gap": sum(gaps) / len(gaps)})
        print(f"step {snapshot['epoch']}: mean gap {100 * results[-1]['mean_gap']:.1f}%  per pattern {[round(100 * g, 1) for g in gaps]}", flush=True)
    out = run_dir / f"evaluation_{bench_dir.name}.json"
    out.write_text(json.dumps({"benchmark": bench_dir.name, "references": reference, "snapshots": results}, indent=2))
    print("saved", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", help="a folder made by random_patterns_train.py")
    parser.add_argument("--benchmark", required=True, help="a folder made by random_patterns_benchmark.py")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=["float64", "float32"], default="float32")
    main(parser.parse_args())
