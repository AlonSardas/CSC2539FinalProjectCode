"""Surfaces at the training snapshots, side by side, with their energies.

python experiments/view_snapshots.py <result.pt> [--png out.png]
Each surface is rigidly aligned to the flat sheet (translation and rotation only, which
change neither the shape nor the energy), so the snapshots can be compared directly.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Code"))

import numpy as np  # noqa: E402
import pyvista as pv  # noqa: E402
import torch  # noqa: E402

from energy import KnitEnergy  # noqa: E402
from network import DisplacementMLP  # noqa: E402

torch.set_default_dtype(torch.float64)

parser = argparse.ArgumentParser()
parser.add_argument("result", help="a .pt file written by run_knit.py with --snapshot-every")
parser.add_argument("--per-cell", type=int, default=4, help="surface resolution per stitch")
parser.add_argument("--columns", type=int, default=5)
parser.add_argument("--png", default=None, help="write a screenshot instead of opening a window")
args = parser.parse_args()

saved = torch.load(args.result, map_location="cpu")
snapshots = saved["snapshots"]
if not snapshots:
    sys.exit("no snapshots in this result: run run_knit.py with --snapshot-every N")
config = saved["config"]
knit_energy = KnitEnergy(**config["material"])
pattern = config["pattern"]
Ny, Nx = pattern.shape
Lx, Ly = knit_energy.domain_size(pattern)
nx, ny = Nx * args.per_cell, Ny * args.per_cell
gx, gy = torch.meshgrid(torch.linspace(0, Lx, nx), torch.linspace(0, Ly, ny), indexing="xy")
grid_xy = torch.stack([gx.flatten(), gy.flatten()], dim=1)
stitch = knit_energy.stitch_values(pattern, grid_xy).numpy()
flat = np.concatenate([grid_xy.numpy(), np.zeros((len(grid_xy), 1))], axis=1)

model = DisplacementMLP(pattern_dim=config["pattern_dim"], domain_size=(Lx, Ly))
rows = -(-len(snapshots) // args.columns)
plotter = pv.Plotter(shape=(rows, args.columns), off_screen=args.png is not None, window_size=(1700, 420 * rows))
for k, snap in enumerate(snapshots):
    model.load_state_dict(snap["state_dict"])
    with torch.no_grad():
        points = model.surface(pattern)(grid_xy).numpy()
    # rigid alignment (Kabsch) of the surface onto the flat sheet
    P, F = points - points.mean(0), flat - flat.mean(0)
    U, _, Vt = np.linalg.svd(P.T @ F)
    rotation = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    aligned = P @ rotation
    mesh = pv.StructuredGrid(aligned[:, 0].reshape(ny, nx), aligned[:, 1].reshape(ny, nx), aligned[:, 2].reshape(ny, nx))
    plotter.subplot(k // args.columns, k % args.columns)
    plotter.add_mesh(mesh, scalars=stitch, cmap="coolwarm", clim=(-1, 1), show_scalar_bar=False, smooth_shading=True)
    plotter.add_text(f"epoch {snap['epoch']}  energy {snap['energy']:.3f}", font_size=9)
plotter.link_views()
if args.png:
    plotter.screenshot(args.png)
    print("saved", args.png)
else:
    plotter.show()
