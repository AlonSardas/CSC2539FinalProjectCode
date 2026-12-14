"""Show a benchmark made by random_patterns_benchmark.py: its evaluation patterns, and with --surfaces the surfaces of its reference networks.

  python experiments/random_patterns_benchmark_view.py ../Results/Benchmarks/<name> [--surfaces] [--patterns 0 1 2] [--png out.png]

Patterns (default): one window with every evaluation pattern, all on one colour scale, symmetric around 0 and set by the largest absolute
value of the patterns (red high, blue low; the scale is printed). The title of each pattern is its index (the same index as in
references.json and in the evaluations), the energy of the xy-only reference network, and the energy of the flat sheet.
--surfaces: the surface of every xy-only reference network (each trained on its pattern alone), rigidly aligned to the flat sheet.
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from neuralstitches.energy import KnitShellMaterial
from neuralstitches.snapshot_panels import surface_panel
from neuralstitches.utils.pyvistautils import show_surface_snapshots

parser = argparse.ArgumentParser()
parser.add_argument("benchmark")
parser.add_argument("--surfaces", action="store_true", help="show the reference surfaces instead of the patterns")
parser.add_argument("--patterns", type=int, nargs="+", default=None, help="with --surfaces: the pattern indices to show (default: all)")
parser.add_argument("--per-cell", type=int, default=4, help="with --surfaces: surface resolution per stitch")
parser.add_argument("--columns", type=int, default=5)
parser.add_argument("--png", default=None, help="write a screenshot instead of opening a window")
args = parser.parse_args()

bench_dir = Path(args.benchmark)
config = json.loads((bench_dir / "config.json").read_text())["args"]
patterns = torch.load(bench_dir / "patterns.pt").cpu()  # (n, Ny, Nx)
references = json.loads((bench_dir / "references.json").read_text())
indices = list(range(len(patterns))) if args.patterns is None else args.patterns
titles = {k: f"{k}: xy-only {references['energies'][k]:.3f}, flat {references['flat_energies'][k]:.3f}" for k in indices}

if args.surfaces:
    material = KnitShellMaterial(kappa=config["kappa"])
    panels = [
        surface_panel(material, patterns[k], 0, [torch.load(bench_dir / "models" / f"xy_only_{k}.pt")], [f"pattern {k}: xy-only reference\nenergy {references['energies'][k]:.3f}"], args.per_cell)
        for k in indices
    ]
    show_surface_snapshots(panels, png=args.png, snapshot=0, columns=min(args.columns, len(indices)))
else:
    limit = float(patterns[indices].abs().max())
    print(f"colour scale for every pattern: -{limit:.2f} (blue) ... +{limit:.2f} (red)")
    columns = min(args.columns, len(indices))
    rows = -(-len(indices) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(2.6 * columns, 2.6 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for k, ax in zip(indices, axes.flat):
        ax.imshow(patterns[k], origin="lower", cmap="coolwarm", vmin=-limit, vmax=limit)  # row 0 is y = 0, as in the surface plots
        ax.set_title(titles[k], fontsize=8)
    fig.tight_layout()
    if args.png:
        fig.savefig(args.png, dpi=120)
        print("saved", args.png)
    else:
        plt.show()
