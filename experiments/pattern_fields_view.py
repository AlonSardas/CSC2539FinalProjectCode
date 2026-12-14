"""Show random smooth-field patterns (neuralstitches.pattern_fields) in a window, only the patterns.

  python experiments/pattern_fields_view.py [--n 10] [--columns 5] [--seed S]

Red is high (knit side), blue is low (purl side), white is 0. All the patterns share one colour scale, symmetric around 0,
set by the largest absolute value of all the patterns shown (or by --limit); the scale is printed, not drawn.
"""
import argparse
import secrets

import matplotlib.pyplot as plt

from neuralstitches.pattern_fields import DEFAULT_FAMILY, PATTERN_FAMILIES, sample_field_patterns

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=10, help="number of patterns")
parser.add_argument("--columns", type=int, default=5)
parser.add_argument("--size", type=int, default=10, help="stitches per side")
parser.add_argument("--seed", type=int, default=None, help="default: random patterns every time (the seed used is printed, pass it to see them again)")
parser.add_argument("--family", choices=sorted(PATTERN_FAMILIES), default=DEFAULT_FAMILY, help="tanh: the first family, values in (-1, 1); wide: the default, values beyond +-1")
parser.add_argument("--snap-fraction", type=float, default=0.3, help="the share of the patterns that is snapped to +-1: the last ones (0.3 of 10 is 3)")
parser.add_argument("--limit", type=float, default=None, help="colour scale +-limit for every pattern (default: the largest absolute value of all the patterns)")
parser.add_argument("--png", default=None, help="write a screenshot instead of opening a window")
args = parser.parse_args()

if args.seed is None:
    args.seed = secrets.randbelow(2**31)
    print(f"random patterns, seed {args.seed} (python experiments/pattern_fields_view.py --seed {args.seed} shows them again)")
patterns = sample_field_patterns(args.n, Ny=args.size, Nx=args.size, seed=args.seed, family=args.family, snap_fraction=args.snap_fraction)
limit = args.limit or float(patterns.abs().max())
print(f"patterns 1 to {args.n - round(args.snap_fraction * args.n)} are smooth fields, the last {round(args.snap_fraction * args.n)} are snapped to +1 / -1")
print(f"colour scale for every pattern: -{limit:.2f} (blue) ... +{limit:.2f} (red)")
columns = min(args.columns, args.n)
rows = -(-args.n // columns)
fig, axes = plt.subplots(rows, columns, figsize=(2.2 * columns, 2.2 * rows), squeeze=False)
for ax in axes.flat:
    ax.axis("off")
for ax, pattern in zip(axes.flat, patterns):
    ax.imshow(pattern, origin="lower", cmap="coolwarm", vmin=-limit, vmax=limit)  # row 0 is y = 0, as in the surface plots
fig.tight_layout()
if args.png:
    fig.savefig(args.png, dpi=120)
    print("saved", args.png)
else:
    plt.show()
