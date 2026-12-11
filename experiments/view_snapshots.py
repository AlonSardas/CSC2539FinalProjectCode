"""Step through the training snapshots of a result with a slider (or the left/right keys).

python experiments/view_snapshots.py <result.pt> [--png out.png [--snapshot K]]
Each surface is rigidly aligned to the flat sheet (translation and rotation only, which
change neither the shape nor the energy), so the snapshots can be compared directly.
"""
import argparse
import sys

import numpy as np
import pyvista as pv
import torch

from neuralstitches.energy import KnitEnergy
from neuralstitches.network import DisplacementMLP

torch.set_default_dtype(torch.float64)

parser = argparse.ArgumentParser()
parser.add_argument("result", help="a .pt file written by run_knit.py with --snapshot-every")
parser.add_argument("--per-cell", type=int, default=4, help="surface resolution per stitch")
parser.add_argument("--png", default=None, help="write a screenshot instead of opening a window")
parser.add_argument("--snapshot", type=int, default=-1, help="with --png: which snapshot (default: the last)")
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
stitch = knit_energy.stitch_values(pattern, grid_xy).numpy().reshape(ny, nx)
flat = np.concatenate([grid_xy.numpy(), np.zeros((len(grid_xy), 1))], axis=1)


def grid_of(points):
    """A pyvista grid of (ny * nx, 3) points laid out row by row."""
    return pv.StructuredGrid(*(points[:, i].reshape(ny, nx) for i in range(3)))


# the surface of every snapshot, rigidly aligned (Kabsch) onto the flat sheet
model = DisplacementMLP(pattern_dim=config["pattern_dim"], domain_size=(Lx, Ly))
poses = []
for snap in snapshots:
    model.load_state_dict(snap["state_dict"])
    with torch.no_grad():
        points = model.surface(pattern)(grid_xy).numpy()
    P, F = points - points.mean(0), flat - flat.mean(0)
    U, _, Vt = np.linalg.svd(P.T @ F)
    poses.append(grid_of(P @ U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt).points.copy())

mesh = grid_of(flat)
mesh.points = poses[0]
mesh["stitch"] = stitch.ravel(order="F")  # pyvista lays grid points out column by column

# one fixed frame for all snapshots: axes and camera cover every pose, so nothing rescales
all_points = np.concatenate(poses)
bounds = [all_points[:, 0].min(), all_points[:, 0].max(), all_points[:, 1].min(), all_points[:, 1].max(),
          all_points[:, 2].min(), all_points[:, 2].max()]

plotter = pv.Plotter(off_screen=args.png is not None, window_size=(1300, 700))
plotter.add_mesh(pv.Box(bounds=bounds), opacity=0, show_scalar_bar=False)  # invisible, only fixes the camera
plotter.add_mesh(mesh, scalars="stitch", cmap="coolwarm", clim=(-1, 1), show_scalar_bar=False, smooth_shading=True)
plotter.show_bounds(bounds=bounds, grid="back", location="outer", all_edges=True)
plotter.reset_camera()


def show(value):
    k = int(round(value))
    mesh.points = poses[k]
    snap = snapshots[k]
    kappa = f"   kappa {snap['kappa']:.2f}" if "kappa" in snap else ""
    plotter.add_text(f"epoch {snap['epoch']}{kappa}   energy {snap['energy']:.3f}   (snapshot {k + 1}/{len(snapshots)})", name="label", font_size=12)
    plotter.render()


current = [0]
if args.png:
    show(args.snapshot % len(snapshots))
    plotter.screenshot(args.png)
    print("saved", args.png)
else:
    def step(delta):
        current[0] = (current[0] + delta) % len(snapshots)
        slider.GetRepresentation().SetValue(current[0])
        show(current[0])

    slider = plotter.add_slider_widget(
        lambda value: (current.__setitem__(0, int(round(value))), show(value)), (0, len(snapshots) - 1), value=0,
        title="snapshot", fmt="%.0f", pointa=(0.15, 0.08), pointb=(0.85, 0.08),
    )
    plotter.add_key_event("Right", lambda: step(1))
    plotter.add_key_event("Left", lambda: step(-1))
    show(0)
    plotter.show()
