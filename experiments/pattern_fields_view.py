"""Show random smooth-field patterns (neuralstitches.pattern_fields) in a window, only the patterns.

  python experiments/pattern_fields_view.py [--n 10] [--columns 5] [--seed 0]

Red is knit (+1), blue is purl (-1), white is 0.
"""
import argparse

import matplotlib.pyplot as plt

from neuralstitches.pattern_fields import sample_field_patterns

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=10, help="number of patterns")
parser.add_argument("--columns", type=int, default=5)
parser.add_argument("--size", type=int, default=10, help="stitches per side")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--png", default=None, help="write a screenshot instead of opening a window")
args = parser.parse_args()

patterns = sample_field_patterns(args.n, Ny=args.size, Nx=args.size, seed=args.seed)
columns = min(args.columns, args.n)
rows = -(-args.n // columns)
fig, axes = plt.subplots(rows, columns, figsize=(2.2 * columns, 2.2 * rows), squeeze=False)
for ax in axes.flat:
    ax.axis("off")
for ax, pattern in zip(axes.flat, patterns):
    ax.imshow(pattern, origin="lower", cmap="coolwarm", vmin=-1, vmax=1)  # row 0 is y = 0, as in the surface plots
fig.tight_layout()
if args.png:
    fig.savefig(args.png, dpi=120)
    print("saved", args.png)
else:
    plt.show()
