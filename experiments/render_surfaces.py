"""Render surfaces side by side with the same camera.

python experiments/render_surfaces.py out.png <result.pt or Niu .vtp> [...]
A result (.pt) shows its final surface, rigidly aligned to the flat sheet; a Niu mesh (.vtp) is shown as it is.
"""
import argparse
from pathlib import Path

import numpy as np
import pyvista as pv
import torch

from neuralstitches.energy import KnitShellMaterial
from neuralstitches.network import DisplacementMLP

torch.set_default_dtype(torch.float64)
parser = argparse.ArgumentParser()
parser.add_argument("out")
parser.add_argument("inputs", nargs="+")
parser.add_argument("--per-cell", type=int, default=6)
args = parser.parse_args()


def from_result(path):
    saved = torch.load(path, map_location="cpu")
    config = saved["config"]
    ke = KnitShellMaterial(**config["material"])
    pattern = config["pattern"]
    Ny, Nx = pattern.shape
    Lx, Ly = ke.domain_size(Nx=pattern.shape[1], Ny=pattern.shape[0])
    nx, ny = Nx * args.per_cell, Ny * args.per_cell
    gx, gy = torch.meshgrid(torch.linspace(0, Lx, nx), torch.linspace(0, Ly, ny), indexing="xy")
    xy = torch.stack([gx.flatten(), gy.flatten()], dim=1)
    model = DisplacementMLP(pattern_dim=config["pattern_dim"], domain_size=(Lx, Ly))
    model.load_state_dict({k: v.double() for k, v in saved["state_dict"].items()})
    with torch.no_grad():
        points = model.surface(pattern)(xy).numpy()
    flat = np.concatenate([xy.numpy(), np.zeros((len(xy), 1))], axis=1)
    P, F = points - points.mean(0), flat - flat.mean(0)
    U, _, Vt = np.linalg.svd(P.T @ F)
    aligned = P @ U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    grid = pv.StructuredGrid(*(aligned[:, i].reshape(ny, nx) for i in range(3)))
    grid["stitch"] = knit_values(ke, pattern, xy, ny, nx)
    return grid, f"{Path(path).stem[-40:]}\nenergy {saved['config']['final_energy']:.3f}"


def knit_values(ke, pattern, xy, ny, nx):
    return ke.stitch_values(pattern, xy).numpy().reshape(ny, nx).ravel(order="F")  # pyvista orders points column by column


plotter = pv.Plotter(shape=(1, len(args.inputs)), off_screen=True, window_size=(700 * len(args.inputs), 650))
for k, path in enumerate(args.inputs):
    if path.endswith(".vtp"):
        mesh, title = pv.read(path), "Niu et al. mesh"
        scalars = "stitchData"
    else:
        mesh, title = from_result(path)
        scalars = "stitch"
    plotter.subplot(0, k)
    plotter.add_mesh(mesh, scalars=scalars, cmap="coolwarm", clim=(-1, 1), show_scalar_bar=False, smooth_shading=True)
    plotter.add_text(title, font_size=9)
    plotter.camera_position = "iso"
plotter.link_views()
plotter.screenshot(args.out)
print("saved", args.out)
