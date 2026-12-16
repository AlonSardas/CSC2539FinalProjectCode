"""Heatmap of one stitch's column of the pattern Jacobian: how the predicted surface moves, d surface / d v[y, x], over the sheet.

The column is taken at a base pattern (the flat zero pattern unless --pattern is given) and at the vertices of the backward
app's grid. The outlined cell is the stitch. Shows the plot only, saves nothing.

  python experiments/stitch_jacobian_heatmap.py --x 4 --y 4 [--component z] [--vmax 0.5] [--pattern PATTERN.npy] [--run RUN] [--refine 2]

x is the column and y the row of the stitch, counted from 0; row 0 is at the bottom, as in the apps.
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import torch

from neuralstitches.app.common import DEFAULT_RUN
from neuralstitches.app.mesh import grid_mesh
from neuralstitches.app.network_surface import load_network
from neuralstitches.energy import KnitShellMaterial

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--x", type=int, required=True, help="column of the stitch, from 0")
parser.add_argument("--y", type=int, required=True, help="row of the stitch, from 0 (bottom)")
parser.add_argument("--component", choices=("x", "y", "z"), default="z", help="which coordinate of the surface (default %(default)s)")
parser.add_argument("--vmax", type=float, default=None, help="the colour scale runs from -vmax to +vmax (default: the largest |value|)")
parser.add_argument("--pattern", default=None, help="base pattern .npy, (Ny, Nx) (default: flat zero pattern)")
parser.add_argument("--run", default=str(DEFAULT_RUN), help="the run folder of the network (default: the apps' network)")
parser.add_argument("--refine", type=int, default=2, help="every stitch becomes refine x refine quads (default %(default)s, the backward app's)")
args = parser.parse_args()

model = load_network(args.run)
material = KnitShellMaterial()
pattern = np.load(args.pattern).astype(np.float64) if args.pattern else np.zeros((10, 10))
Ny, Nx = pattern.shape
assert 0 <= args.x < Nx and 0 <= args.y < Ny, f"the stitch must be within the {Nx} x {Ny} pattern"
mesh = grid_mesh((Nx, Ny), (material.dx, material.dy), args.refine)
xy = torch.as_tensor(mesh.parameters, dtype=torch.float64)

J = model.pattern_jacobian(xy, torch.as_tensor(pattern, dtype=torch.float64).flatten()).reshape(len(xy), 3, pattern.size)
column = J[:, "xyz".index(args.component), args.y * Nx + args.x].detach().numpy()  # the pattern is flattened row by row
vmax = args.vmax if args.vmax is not None else float(np.abs(column).max())
print(f"d{args.component}/dv[{args.y}, {args.x}]: min {column.min():.4f}, max {column.max():.4f}; colour scale +-{vmax:.4f}")

figure, ax = plt.subplots(figsize=(6, 5.5))
shading = ax.tripcolor(mesh.parameters[:, 0], mesh.parameters[:, 1], mesh.faces,
                       column, cmap="coolwarm", vmin=-vmax, vmax=vmax, shading="gouraud")
ax.add_patch(plt.Rectangle((args.x * material.dx, args.y * material.dy), material.dx, material.dy, fill=False, edgecolor="black", linewidth=1.5))
ax.set_xticks(np.arange(Nx + 1) * material.dx, minor=True)
ax.set_yticks(np.arange(Ny + 1) * material.dy, minor=True)
ax.grid(which="minor", color="grey", linewidth=0.3)
ax.set_aspect("equal")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_title(f"d{args.component} / dv  for the stitch x={args.x}, y={args.y}")
figure.colorbar(shading, ax=ax, label=f"d{args.component} / dv")
plt.show()
