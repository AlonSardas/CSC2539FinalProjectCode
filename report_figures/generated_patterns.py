"""Report figure: 8 patterns from the training generator, as one training batch makes them (the last 2 snapped to +-1), 4 x 2.

  python report_figures/generated_patterns.py [--seed 1] [--width column|text] [--font-size 8] [--square-cells]

Writes generated_patterns.pdf and .png to Figures/Report next to the Code folder, and the 8 patterns themselves to
Results/ReportFigures/generated_patterns/patterns.npy (8, Ny, Nx), row 0 at the bottom. Their ground truth (relaxed
surfaces and energies, next to that file):
  python experiments/relax_patterns.py ../Results/ReportFigures/generated_patterns/patterns.npy --run ../Results/Runs/2026_12_15_00_09_47

All the patterns share one colour scale,
symmetric around 0, with one horizontal colour bar above them. A cell is drawn at the stitch size (1.4 x 1.2), so the
patterns have their physical proportions.

The figure is made at its final size in the report (the CVPR template: one column is 3.28 in, the whole text 6.875 in),
in the report's font (Times: pdflatex's `times` package uses URW Nimbus Roman, the same font here). Include it unscaled,
  \\includegraphics{generated_patterns.pdf}   (or width=\\linewidth, which is the same size),
and the text in it has exactly --font-size points on the page.
"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from neuralstitches.energy import KnitShellMaterial
from neuralstitches.pattern_fields import DEFAULT_FAMILY, PATTERN_FAMILIES, sample_field_patterns, snapped_count

WIDTHS = {"column": (6.875 - 0.3125) / 2, "text": 6.875}  # inches: cvpr.sty's \textwidth and \columnsep
PT = 1 / 72  # inches

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--seed", type=int, default=1, help="the generator's seed (default %(default)s)")
parser.add_argument("--family", choices=sorted(PATTERN_FAMILIES), default=DEFAULT_FAMILY)
parser.add_argument("--snap-fraction", type=float, default=0.25, help="as in training: 0.25 of 8 is 2 snapped patterns")
parser.add_argument("--size", type=int, default=10, help="stitches per side")
parser.add_argument("--width", choices=sorted(WIDTHS), default="column", help="one column of the report or the whole text width (figure*)")
parser.add_argument("--font-size", type=float, default=8, help="points on the page (the template: captions 9, subcaptions 8)")
parser.add_argument("--square-cells", action="store_true", help="draw every stitch as a square instead of at the stitch size")
args = parser.parse_args()

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Nimbus Roman"], "mathtext.fontset": "stix", "font.size": args.font_size,
    "pdf.fonttype": 42,  # embed the font itself, not Type 3 outlines
})

n, columns = 8, 4
rows = n // columns
patterns = sample_field_patterns(n, Ny=args.size, Nx=args.size, seed=args.seed, family=args.family, snap_fraction=args.snap_fraction).numpy()
limit = float(abs(patterns).max())
Lx, Ly = (args.size, args.size) if args.square_cells else KnitShellMaterial().domain_size(Nx=args.size, Ny=args.size)

# the layout in inches, from the bottom up: margin, the panels, a gap, the colour bar, its tick labels and its label
margin, gap, bar = 1 * PT, 3 * PT, 5 * PT
above_bar = (2 + 2) * PT + 2 * 1.2 * args.font_size * PT + 2 * PT  # tick + pad, tick labels and label, labelpad
W = WIDTHS[args.width]
panel_w = (W - 2 * margin - (columns - 1) * gap) / columns
panel_h = panel_w * Ly / Lx  # the physical proportions of the sheet
grid_h = rows * panel_h + (rows - 1) * gap
H = margin + grid_h + gap + bar + above_bar

fig = plt.figure(figsize=(W, H))
for i, pattern in enumerate(patterns):
    row, column = divmod(i, columns)
    left = margin + column * (panel_w + gap)
    bottom = margin + (rows - 1 - row) * (panel_h + gap)
    ax = fig.add_axes((left / W, bottom / H, panel_w / W, panel_h / H))
    image = ax.imshow(pattern, origin="lower", cmap="coolwarm", vmin=-limit, vmax=limit, extent=(0, Lx, 0, Ly), aspect="equal")  # row 0 is y = 0
    ax.set_xticks([])
    ax.set_yticks([])
cax = fig.add_axes((margin / W, (margin + grid_h + gap) / H, (W - 2 * margin) / W, bar / H))
colorbar = fig.colorbar(image, cax=cax, orientation="horizontal")
cax.xaxis.set_ticks_position("top")
cax.xaxis.set_label_position("top")
cax.tick_params(length=2, pad=2)
colorbar.set_label("stitch value", labelpad=2)

out = Path(__file__).resolve().parents[2] / "Figures" / "Report"  # outside the repo, next to Report/
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "generated_patterns.pdf")  # no bbox_inches="tight": it would change the size
fig.savefig(out / "generated_patterns.png", dpi=300)
data = Path(__file__).resolve().parents[2] / "Results" / "ReportFigures" / "generated_patterns"  # outside the repo
data.mkdir(parents=True, exist_ok=True)
np.save(data / "patterns.npy", patterns)
k = snapped_count(n, args.snap_fraction)
print(f"saved {out / 'generated_patterns.pdf'}: {W:.3f} x {H:.3f} in, text {args.font_size:g} pt; seed {args.seed}, "
      f"{n - k} smooth, the last {k} snapped; colour scale -{limit:.2f} ... +{limit:.2f}")
