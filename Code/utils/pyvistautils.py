"""Generic pyvista helpers (nothing project specific): a grid of surfaces, each stepped through its snapshots with one slider.

Needs pyvista, imported when a window is made.
"""
import signal

import numpy as np


def align_rigidly(points: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """(N, 3) points moved onto the (N, 3) reference by translation and rotation only (Kabsch, no reflection)."""
    P, F = points - points.mean(0), reference - reference.mean(0)
    U, _, Vt = np.linalg.svd(P.T @ F)
    return P @ U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt


def show_surface_snapshots(panels, png=None, snapshot=-1, columns=3, cmap="coolwarm", clim=(-1, 1)):
    """Show surfaces side by side with the same camera; one slider (or the left/right keys) steps through the snapshots.

    panels: a list of dicts, one per surface:
        "shape":   (ny, nx), the grid the surface points live on
        "poses":   a list, one entry per snapshot, of (ny * nx, 3) arrays of points, row by row
        "scalars": (ny, nx) values that colour the surface
        "titles":  a text per snapshot
    The slider follows the first panel, the others show the snapshot at the same relative position of their own list.
    With png=path a screenshot of snapshot number `snapshot` is written instead of opening a window.
    """
    import pyvista as pv

    def grid_of(points, ny, nx):
        return pv.StructuredGrid(*(points[:, i].reshape(ny, nx) for i in range(3)))

    poses = [[grid_of(p, *panel["shape"]).points.copy() for p in panel["poses"]] for panel in panels]  # pyvista's point order
    all_points = np.concatenate([p for panel_poses in poses for p in panel_poses])
    bounds = [all_points[:, 0].min(), all_points[:, 0].max(), all_points[:, 1].min(), all_points[:, 1].max(),
              all_points[:, 2].min(), all_points[:, 2].max()]  # one fixed frame: nothing rescales between snapshots

    columns = min(columns, len(panels))
    rows = -(-len(panels) // columns)
    plotter = pv.Plotter(shape=(rows, columns), off_screen=png is not None, window_size=(480 * columns + 60, 520 * rows + 80))
    meshes = []
    for k, panel in enumerate(panels):
        ny, nx = panel["shape"]
        mesh = grid_of(panel["poses"][0], ny, nx)
        mesh["scalars"] = np.asarray(panel["scalars"]).ravel(order="F")  # pyvista lays points out column by column
        plotter.subplot(k // columns, k % columns)
        plotter.add_mesh(pv.Box(bounds=bounds), opacity=0, show_scalar_bar=False)  # invisible, only fixes the camera
        plotter.add_mesh(mesh, scalars="scalars", cmap=cmap, clim=clim, show_scalar_bar=False, smooth_shading=True)
        plotter.show_bounds(bounds=bounds, grid="back", location="outer", all_edges=True)
        plotter.reset_camera()
        meshes.append(mesh)
    plotter.link_views()

    def show(value):
        fraction = int(round(value)) / max(len(panels[0]["poses"]) - 1, 1)
        for k, (panel, mesh) in enumerate(zip(panels, meshes)):
            index = int(round(fraction * (len(panel["poses"]) - 1)))  # the snapshot at the same relative position in its list
            plotter.subplot(k // columns, k % columns)
            mesh.points = poses[k][index]
            plotter.add_text(panel["titles"][index], name="label", font_size=9)
        plotter.render()

    count = len(panels[0]["poses"])
    if png:
        show(snapshot % count)
        plotter.screenshot(png)
        print("saved", png)
        return

    current = [0]

    def step(delta):
        current[0] = (current[0] + delta) % count
        slider.GetRepresentation().SetValue(current[0])
        show(current[0])

    slider = plotter.add_slider_widget(
        lambda value: (current.__setitem__(0, int(round(value))), show(value)), (0, count - 1), value=0,
        title="snapshot", fmt="%.0f", pointa=(0.15, 0.06), pointb=(0.85, 0.06),
    )
    plotter.add_key_event("Right", lambda: step(1))
    plotter.add_key_event("Left", lambda: step(-1))
    show(0)
    signal.signal(signal.SIGINT, signal.SIG_DFL)  # Ctrl-C ends the process (and the window) at once: the VTK event loop does not run Python's handler
    plotter.show()
