"""Show a grid of random smooth-field patterns (neuralstitches.pattern_fields) in a window.

  python experiments/pattern_fields_view.py --soft-fraction 1.0 --n 12 --seed 0
  python experiments/pattern_fields_view.py --soft-fraction 0.0     (exactly knit / purl)

Red is knit (+1), blue is purl (-1), white is 0; the title is the fraction of knit cells.
"""
import argparse

import matplotlib.pyplot as plt

from neuralstitches.pattern_fields import sample_field_patterns

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=12, help="number of patterns")
parser.add_argument("--columns", type=int, default=6)
parser.add_argument("--size", type=int, default=10, help="stitches per side")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--soft-fraction", type=float, default=1.0, help="fraction of the patterns with a soft threshold (values in between)")
parser.add_argument("--png", default=None, help="write a screenshot instead of opening a window")
args = parser.parse_args()

patterns = sample_field_patterns(args.n, Ny=args.size, Nx=args.size, seed=args.seed, soft_fraction=args.soft_fraction)
columns = min(args.columns, args.n)
rows = -(-args.n // columns)
fig, axes = plt.subplots(rows, columns, figsize=(2.2 * columns, 2.4 * rows), squeeze=False)
for ax in axes.flat:
    ax.axis("off")
for ax, pattern in zip(axes.flat, patterns):
    image = ax.imshow(pattern, origin="lower", cmap="coolwarm", vmin=-1, vmax=1)  # row 0 is y = 0, as in the surface plots
    ax.set_title(f"knit {(pattern > 0).float().mean():.2f}   in between {((pattern.abs() < 0.9).float().mean()):.2f}", fontsize=8)
fig.colorbar(image, ax=axes, shrink=0.6, label="stitch value s")
fig.suptitle(f"random field patterns, soft fraction {args.soft_fraction:g}, seed {args.seed}")
if args.png:
    fig.savefig(args.png, dpi=120)
    print("saved", args.png)
else:
    plt.show()
