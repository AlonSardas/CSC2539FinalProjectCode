"""Report figure: one column of the pattern Jacobian, dz/ds of the stitch STITCH (outlined), over the sheet.

  python report_figures/jacobian_column.py

J is evaluated at PATTERN (the zero pattern, the backward app's start) at the vertices of the backward app's grid (refine
REFINE), for the network RUN. Writes jacobian_column.pdf and .png to Figures/Report next to the Code folder, at its final
size in the report (half a column of the CVPR template), in the report's font (Nimbus Roman) at FONT_SIZE points. The
heat map's box has the height and bottom of jacobian_singular_values.py's (AXES_HEIGHT, AXES_BOTTOM), so the two panels
line up side by side; at the sheet's aspect that box fits the half column only without tick numbers and axis labels.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from neuralstitches.app.mesh import grid_mesh
from neuralstitches.app.network_surface import load_network
from neuralstitches.energy import KnitShellMaterial

PROJECT = Path(__file__).resolve().parents[2]
RUN = PROJECT / "Results" / "Runs" / "2026_12_15_00_09_47"  # the network of the report
STITCH = (4, 4)  # (column x, row y), from 0, row 0 at the bottom
PATTERN = np.zeros((10, 10))  # J is evaluated here
REFINE = 2  # the backward app's grid
WIDTH = 1.6  # inches: half a column of cvpr.sty
HEIGHT = 1.4  # inches
FONT_SIZE = 7.5  # points on the page
AXES_BOTTOM = 0.33  # inches: as in jacobian_singular_values.py
AXES_HEIGHT = 0.9  # inches: as in jacobian_singular_values.py
LEFT = 0.02  # inches from the left edge to the heat map
BAR_GAP, BAR_WIDTH = 0.05, 0.06  # inches: the colour bar, right of the heat map
OUT = PROJECT / "Figures" / "Report"  # outside the repo

model = load_network(RUN)
material = KnitShellMaterial()
Ny, Nx = PATTERN.shape
mesh = grid_mesh((Nx, Ny), (material.dx, material.dy), REFINE)
xy = torch.as_tensor(mesh.parameters, dtype=torch.float64)
J = model.pattern_jacobian(xy, torch.as_tensor(PATTERN, dtype=torch.float64).flatten()).reshape(len(xy), 3, PATTERN.size)
x, y = STITCH
column = J[:, 2, y * Nx + x].detach().numpy()  # the pattern is flattened row by row
vmax = float(np.abs(column).max())

plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman"], "mathtext.fontset": "stix", "font.size": FONT_SIZE,
                     "pdf.fonttype": 42, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
fig = plt.figure(figsize=(WIDTH, HEIGHT))
map_width = AXES_HEIGHT * Nx * material.dx / (Ny * material.dy)  # the sheet's aspect
ax = fig.add_axes([LEFT / WIDTH, AXES_BOTTOM / HEIGHT, map_width / WIDTH, AXES_HEIGHT / HEIGHT])
cax = fig.add_axes([(LEFT + map_width + BAR_GAP) / WIDTH, AXES_BOTTOM / HEIGHT, BAR_WIDTH / WIDTH, AXES_HEIGHT / HEIGHT])
shading = ax.tripcolor(mesh.parameters[:, 0], mesh.parameters[:, 1], mesh.faces, column, cmap="coolwarm", vmin=-vmax, vmax=vmax, shading="gouraud")
ax.add_patch(plt.Rectangle((x * material.dx, y * material.dy), material.dx, material.dy, fill=False, edgecolor="black", linewidth=0.8))
ax.set(xlim=(0, Nx * material.dx), ylim=(0, Ny * material.dy), xticks=[], yticks=[])
bar = fig.colorbar(shading, cax=cax)
bar.set_label(r"$dz/ds$", labelpad=2)
bar.ax.tick_params(length=2, pad=2, width=0.6)
bar.outline.set_linewidth(0.6)
OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "jacobian_column.pdf")  # no bbox_inches="tight": it would change the size
fig.savefig(OUT / "jacobian_column.png", dpi=300)
print(f"run {RUN.name}, refine {REFINE}, zero pattern, stitch x={x} y={y}: dz/ds from {column.min():.4f} to {column.max():.4f}")
print(f"saved {OUT / 'jacobian_column.pdf'}: {WIDTH:.3f} x {HEIGHT:.3f} in, text {FONT_SIZE} pt")
