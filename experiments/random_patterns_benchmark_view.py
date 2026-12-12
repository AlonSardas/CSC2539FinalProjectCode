"""Show the evaluation patterns saved in a benchmark made by random_patterns_benchmark.py.

  python experiments/random_patterns_benchmark_view.py ../Results/Benchmarks/<name> [--png out.png]

Red is knit (+1), blue is purl (-1), white is 0. The number above each pattern is its index in the benchmark
(the same index as in references.json and in the evaluations).
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("benchmark")
parser.add_argument("--columns", type=int, default=5)
parser.add_argument("--png", default=None, help="write a screenshot instead of opening a window")
args = parser.parse_args()

patterns = json.loads((Path(args.benchmark) / "patterns.json").read_text())["patterns"]  # (n, Ny, Nx)
columns = min(args.columns, len(patterns))
rows = -(-len(patterns) // columns)
fig, axes = plt.subplots(rows, columns, figsize=(2.2 * columns, 2.4 * rows), squeeze=False)
for ax in axes.flat:
    ax.axis("off")
for k, (ax, pattern) in enumerate(zip(axes.flat, patterns)):
    ax.imshow(pattern, origin="lower", cmap="coolwarm", vmin=-1, vmax=1)  # row 0 is y = 0, as in the surface plots
    ax.set_title(str(k), fontsize=9)
fig.tight_layout()
if args.png:
    fig.savefig(args.png, dpi=120)
    print("saved", args.png)
else:
    plt.show()
