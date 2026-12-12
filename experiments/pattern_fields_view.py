"""Show a grid of random smooth-field patterns (neuralstitches.pattern_fields) in a window.

  python experiments/pattern_fields_view.py                         5 hard-threshold patterns (top) and 5 smooth ones (bottom)
  python experiments/pattern_fields_view.py --soft-fraction 0.5     one grid, that fraction of the patterns smooth
  python experiments/pattern_fields_view.py --soft-fraction 0       one grid, exactly knit / purl

Red is knit (+1), blue is purl (-1), white is 0; the title is the fraction of knit cells.
"""
import argparse

import matplotlib.pyplot as plt

from neuralstitches.pattern_fields import sample_field_patterns

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=None, help="number of patterns (default: 5 per row in the comparison, 12 with --soft-fraction)")
parser.add_argument("--columns", type=int, default=6, help="panels per row (with --soft-fraction)")
parser.add_argument("--size", type=int, default=10, help="stitches per side")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--soft-fraction", type=float, default=None, help="one grid with this fraction of smooth patterns (values in between); default: hard row above smooth row")
parser.add_argument("--png", default=None, help="write a screenshot instead of opening a window")
args = parser.parse_args()

if args.soft_fraction is None:  # hard row above smooth row
    n = args.n or 5
    patterns = list(sample_field_patterns(n, Ny=args.size, Nx=args.size, seed=args.seed, soft_fraction=0.0)) \
        + list(sample_field_patterns(n, Ny=args.size, Nx=args.size, seed=args.seed + 1, soft_fraction=1.0))
    columns, title = n, f"top: hard threshold, bottom: smooth fields (seed {args.seed})"
else:
    n = args.n or 12
    patterns = list(sample_field_patterns(n, Ny=args.size, Nx=args.size, seed=args.seed, soft_fraction=args.soft_fraction))
    columns, title = min(args.columns, n), f"random field patterns, soft fraction {args.soft_fraction:g}, seed {args.seed}"
rows = -(-len(patterns) // columns)
fig, axes = plt.subplots(rows, columns, figsize=(2.2 * columns, 2.4 * rows), squeeze=False)
for ax in axes.flat:
    ax.axis("off")
for ax, pattern in zip(axes.flat, patterns):
    image = ax.imshow(pattern, origin="lower", cmap="coolwarm", vmin=-1, vmax=1)  # row 0 is y = 0, as in the surface plots
    ax.set_title(f"knit {(pattern > 0).float().mean():.2f}   in between {((pattern.abs() < 0.9).float().mean()):.2f}", fontsize=8)
fig.colorbar(image, ax=axes, shrink=0.6, label="stitch value s")
fig.suptitle(title)
if args.png:
    fig.savefig(args.png, dpi=120)
    print("saved", args.png)
else:
    plt.show()
