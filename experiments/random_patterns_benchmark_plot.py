"""Plot the training of the xy-only reference networks of a benchmark: energy against step, linear axes.

  python experiments/random_patterns_benchmark_plot.py ../Results/Benchmarks/<name> [--png out.png]

One curve per evaluation pattern (the energy on each step's random batch, so noisy). The dotted lines are the
flat-sheet energies, where the training starts; the crosses are the final reference energies on the fixed points.
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("benchmark")
parser.add_argument("--png", default=None, help="write a screenshot instead of opening a window")
args = parser.parse_args()

bench = Path(args.benchmark)
histories = json.loads((bench / "histories.json").read_text())
references = json.loads((bench / "references.json").read_text())

fig, ax = plt.subplots(figsize=(9, 5.5))
for k, history in enumerate(histories):
    line, = ax.plot(range(1, len(history) + 1), history, linewidth=0.7, alpha=0.85, label=f"pattern {k}")
    ax.axhline(references["flat_energies"][k], color=line.get_color(), linestyle=":", linewidth=0.8)
    ax.plot([len(history)], [references["energies"][k]], "x", color=line.get_color(), markersize=7)
ax.set_xlabel("training step")
ax.set_ylabel("energy")
ax.legend(ncol=2, fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
if args.png:
    fig.savefig(args.png, dpi=120)
    print("saved", args.png)
else:
    plt.show()
