"""Report figure: 8 patterns from the training generator, as one training batch makes them (the last 2 snapped to +-1), 4 x 2.

  python report_figures/generated_patterns.py [--seed 0] [--square-cells]

Writes generated_patterns.pdf and .png to Figures/Report next to the Code folder. All the
patterns share one colour scale, symmetric around 0, with one colour bar. A cell is drawn at the stitch size (1.4 x 1.2).
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from neuralstitches.energy import KnitShellMaterial
from neuralstitches.pattern_fields import DEFAULT_FAMILY, PATTERN_FAMILIES, sample_field_patterns, snapped_count

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--seed", type=int, default=0, help="the generator's seed (default %(default)s)")
parser.add_argument("--family", choices=sorted(PATTERN_FAMILIES), default=DEFAULT_FAMILY)
parser.add_argument("--snap-fraction", type=float, default=0.25, help="as in training: 0.25 of 8 is 2 snapped patterns")
parser.add_argument("--size", type=int, default=10, help="stitches per side")
parser.add_argument("--square-cells", action="store_true", help="draw every stitch as a square instead of at the stitch size")
args = parser.parse_args()

n, columns = 8, 4
patterns = sample_field_patterns(n, Ny=args.size, Nx=args.size, seed=args.seed, family=args.family, snap_fraction=args.snap_fraction).numpy()
limit = float(abs(patterns).max())
material = KnitShellMaterial()
width, height = (args.size, args.size) if args.square_cells else material.domain_size(Nx=args.size, Ny=args.size)

fig, axes = plt.subplots(n // columns, columns, figsize=(7.0, 3.4), layout="constrained")
for ax, pattern in zip(axes.flat, patterns):
    image = ax.imshow(pattern, origin="lower", cmap="coolwarm", vmin=-limit, vmax=limit, extent=(0, width, 0, height))  # row 0 is y = 0
    ax.set_xticks([])
    ax.set_yticks([])
fig.colorbar(image, ax=axes, shrink=0.9, label="stitch value")

out = Path(__file__).resolve().parents[2] / "Figures" / "Report"  # outside the repo, next to Report/
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "generated_patterns.pdf")
fig.savefig(out / "generated_patterns.png", dpi=200)
k = snapped_count(n, args.snap_fraction)
print(f"saved {out / 'generated_patterns.pdf'}; {n - k} smooth, the last {k} snapped; colour scale -{limit:.2f} ... +{limit:.2f}")
