"""Step through the training snapshots of one or more results with a slider (or the left/right keys).

python experiments/view_snapshots.py <result.pt> [<result2.pt> ...] [--labels A B] [--png out.png [--snapshot K]]
With several results they are shown side by side with the same camera; the slider follows the first
result and the others show the snapshot at the same relative position in their run. Each surface is rigidly aligned to the flat
sheet (translation and rotation only, which change neither the shape nor the energy).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pyvista as pv
import torch

from neuralstitches.energy import KnitEnergy
from neuralstitches.network import DisplacementMLP

torch.set_default_dtype(torch.float64)

parser = argparse.ArgumentParser()
parser.add_argument("results", nargs="+", help=".pt files written by run_knit.py with snapshots")
parser.add_argument("--labels", nargs="+", default=None, help="a title for each result")
parser.add_argument("--per-cell", type=int, default=4, help="surface resolution per stitch")
parser.add_argument("--png", default=None, help="write a screenshot instead of opening a window")
parser.add_argument("--snapshot", type=int, default=-1, help="with --png: which snapshot (default: the last)")
args = parser.parse_args()
labels = args.labels or [Path(p).stem[-38:] for p in args.results]


def load(path):
    """The snapshots of a result with the aligned surface points of each, and the grid they live on."""
    saved = torch.load(path, map_location="cpu")
    if not saved["snapshots"]:
        sys.exit(f"no snapshots in {path}: run run_knit.py with --snapshot-every N or --continuation N")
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
    model = DisplacementMLP(pattern_dim=config["pattern_dim"], domain_size=(Lx, Ly))
    poses = []
    for snap in saved["snapshots"]:
        model.load_state_dict({k: v.double() for k, v in snap["state_dict"].items()})
        with torch.no_grad():
            points = model.surface(pattern)(grid_xy).numpy()
        P, F = points - points.mean(0), flat - flat.mean(0)
        U, _, Vt = np.linalg.svd(P.T @ F)  # Kabsch: rigid alignment onto the flat sheet
        poses.append(grid_of(P @ U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt, ny, nx).points.copy())
    return saved["snapshots"], poses, grid_of(flat, ny, nx), stitch.ravel(order="F")  # pyvista lays points out column by column


def grid_of(points, ny, nx):
    """A pyvista grid of (ny * nx, 3) points laid out row by row."""
    return pv.StructuredGrid(*(points[:, i].reshape(ny, nx) for i in range(3)))


panels = [load(p) for p in args.results]
all_points = np.concatenate([pose for _, poses, _, _ in panels for pose in poses])
bounds = [all_points[:, 0].min(), all_points[:, 0].max(), all_points[:, 1].min(), all_points[:, 1].max(),
          all_points[:, 2].min(), all_points[:, 2].max()]  # one fixed frame: nothing rescales between snapshots

plotter = pv.Plotter(shape=(1, len(panels)), off_screen=args.png is not None, window_size=(650 * len(panels) + 100, 700))
meshes = []
for k, (snaps, poses, mesh, stitch) in enumerate(panels):
    mesh.points = poses[0]
    mesh["stitch"] = stitch
    plotter.subplot(0, k)
    plotter.add_mesh(pv.Box(bounds=bounds), opacity=0, show_scalar_bar=False)  # invisible, only fixes the camera
    plotter.add_mesh(mesh, scalars="stitch", cmap="coolwarm", clim=(-1, 1), show_scalar_bar=False, smooth_shading=True)
    plotter.show_bounds(bounds=bounds, grid="back", location="outer", all_edges=True)
    plotter.reset_camera()
    meshes.append(mesh)
plotter.link_views()


def show(value):
    fraction = int(round(value)) / max(len(panels[0][0]) - 1, 1)
    for k, ((snaps, poses, _, _), mesh) in enumerate(zip(panels, meshes)):
        index = int(round(fraction * (len(snaps) - 1)))  # the snapshot at the same relative position in the run
        snap, kappa = snaps[index], snaps[index].get("kappa")
        plotter.subplot(0, k)
        mesh.points = poses[index]
        plotter.add_text(f"{labels[k]}\nepoch {snap['epoch']}" + (f"   kappa {kappa:.2f}" if kappa else "") + f"   energy {snap['energy']:.3f}",
                         name="label", font_size=9)
    plotter.render()


current = [0]
if args.png:
    show(args.snapshot % len(panels[0][0]))
    plotter.screenshot(args.png)
    print("saved", args.png)
else:
    def step(delta):
        current[0] = (current[0] + delta) % len(panels[0][0])
        slider.GetRepresentation().SetValue(current[0])
        show(current[0])

    slider = plotter.add_slider_widget(
        lambda value: (current.__setitem__(0, int(round(value))), show(value)), (0, len(panels[0][0]) - 1), value=0,
        title="snapshot", fmt="%.0f", pointa=(0.15, 0.06), pointb=(0.85, 0.06),
    )
    plotter.add_key_event("Right", lambda: step(1))
    plotter.add_key_event("Left", lambda: step(-1))
    show(0)
    plotter.show()
