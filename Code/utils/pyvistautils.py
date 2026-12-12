"""A slider viewer for training snapshots, shared by the experiments' viewers.

view_snapshots shows one or more results (.pt files in the format of single_pattern_train.py, with snapshots) in a grid
with the same camera; the slider (or the left/right keys) follows the first result and the others show the
snapshot at the same relative position in their run. Each surface is rigidly aligned to the flat sheet
(translation and rotation only, which change neither the shape nor the energy). Needs the `view` extra (pyvista).
"""
import signal
import sys
from pathlib import Path

import numpy as np
import torch

from ..energy import KnitShellMaterial
from ..network import DisplacementMLP


def view_snapshots(results, labels=None, per_cell=4, png=None, snapshot=-1, columns=3):
    """Open the slider viewer (or write a screenshot with png=...) on the .pt results that have snapshots."""
    import pyvista as pv

    labels = labels or [Path(p).stem[-38:] for p in results]
    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)

    def grid_of(points, ny, nx):
        """A pyvista grid of (ny * nx, 3) points laid out row by row."""
        return pv.StructuredGrid(*(points[:, i].reshape(ny, nx) for i in range(3)))

    def load(path):
        """The snapshots of a result with the aligned surface points of each, and the grid they live on."""
        saved = torch.load(path, map_location="cpu")
        if not saved["snapshots"]:
            sys.exit(f"no snapshots in {path}: run single_pattern_train.py with --snapshot-every N or --continuation N")
        config = saved["config"]
        knit_energy = KnitShellMaterial(**config["material"])
        pattern = config["pattern"]
        Ny, Nx = pattern.shape
        Lx, Ly = knit_energy.domain_size(Nx=pattern.shape[1], Ny=pattern.shape[0])
        nx, ny = Nx * per_cell, Ny * per_cell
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

    panels = [load(p) for p in results]
    torch.set_default_dtype(previous_dtype)
    all_points = np.concatenate([pose for _, poses, _, _ in panels for pose in poses])
    bounds = [all_points[:, 0].min(), all_points[:, 0].max(), all_points[:, 1].min(), all_points[:, 1].max(),
              all_points[:, 2].min(), all_points[:, 2].max()]  # one fixed frame: nothing rescales between snapshots

    columns = min(columns, len(panels))
    rows = -(-len(panels) // columns)
    plotter = pv.Plotter(shape=(rows, columns), off_screen=png is not None, window_size=(480 * columns + 60, 520 * rows + 80))
    meshes = []
    for k, (snaps, poses, mesh, stitch) in enumerate(panels):
        mesh.points = poses[0]
        mesh["stitch"] = stitch
        plotter.subplot(k // columns, k % columns)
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
            plotter.subplot(k // columns, k % columns)
            mesh.points = poses[index]
            plotter.add_text(f"{labels[k]}\nepoch {snap['epoch']}" + (f"   kappa {kappa:.2f}" if kappa else "") + f"   energy {snap['energy']:.3f}",
                             name="label", font_size=9)
        plotter.render()

    current = [0]
    if png:
        show(snapshot % len(panels[0][0]))
        plotter.screenshot(png)
        print("saved", png)
        return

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
    signal.signal(signal.SIGINT, signal.SIG_DFL)  # Ctrl-C ends the process (and the window) at once: the VTK event loop does not run Python's handler
    plotter.show()
