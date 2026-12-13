"""Compare, on benchmark patterns, the surface of the big network (trained on random patterns) with the xy-only reference.

  python experiments/random_patterns_compare_view.py ../Results/Runs/<timestamp> --benchmark ../Results/Benchmarks/<name> [--patterns 0 1 2 3]

Top row: the big network of the run on each chosen benchmark pattern; the slider steps through the run's snapshots.
Bottom row: the xy-only network of the benchmark, trained on that pattern alone (one surface). Every surface is rigidly
aligned to the flat sheet. The titles show the pattern index and the energies; needs the evaluation made by
random_patterns_evaluate.py for the energies of the big network (without it they are left out).
"""
import argparse
import json
from pathlib import Path

import torch

from neuralstitches.energy import KnitShellMaterial
from neuralstitches.snapshot_panels import surface_panel
from neuralstitches.utils.pyvistautils import show_surface_snapshots

parser = argparse.ArgumentParser()
parser.add_argument("run_dir")
parser.add_argument("--benchmark", required=True, help="the folder made by random_patterns_benchmark.py")
parser.add_argument("--patterns", type=int, nargs="+", default=[0, 1, 2, 3], help="benchmark pattern indices")
parser.add_argument("--per-cell", type=int, default=4, help="surface resolution per stitch")
parser.add_argument("--png", default=None, help="write a screenshot instead of opening a window")
parser.add_argument("--snapshot", type=int, default=-1, help="with --png: which snapshot of the run (default: the last)")
args = parser.parse_args()

run_dir, bench_dir = Path(args.run_dir), Path(args.benchmark)
run = json.loads((run_dir / "config.json").read_text())["args"]
material = KnitShellMaterial(kappa=run["kappa"])
patterns = torch.load(bench_dir / "patterns.pt")
references = json.loads((bench_dir / "references.json").read_text())["energies"]
evaluation_file = run_dir / f"evaluation_{bench_dir.name}.json"
evaluation = json.loads(evaluation_file.read_text())["snapshots"] if evaluation_file.exists() else None
snapshots = [torch.load(f) for f in sorted((run_dir / "snapshots").glob("step_*.pt"))]

big, small = [], []
for k in args.patterns:
    titles = []
    for index, snap in enumerate(snapshots):
        energy = f"   energy {evaluation[index]['energies'][k]:.3f}" if evaluation else ""
        titles.append(f"pattern {k}: big network\nstep {snap['epoch']}{energy}   (xy-only {references[k]:.3f})")
    big.append(surface_panel(material, patterns[k], patterns[k].numel(), [snap["state_dict"] for snap in snapshots], titles, args.per_cell))
    reference = torch.load(bench_dir / "models" / f"xy_only_{k}.pt")
    small.append(surface_panel(material, patterns[k], 0, [reference], [f"pattern {k}: xy-only reference\nenergy {references[k]:.3f}"], args.per_cell))

show_surface_snapshots(big + small, png=args.png, snapshot=args.snapshot, columns=len(args.patterns))
