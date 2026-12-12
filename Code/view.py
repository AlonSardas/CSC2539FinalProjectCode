"""Step through the training snapshots of results with a slider (or the left/right keys).

  python -m neuralstitches.view <run folder> [pattern names]        (a folder made by run_predefined.py: all its patterns, in a grid)
  python -m neuralstitches.view <result.pt> [<result2.pt> ...] [--labels A B] [--png out.png [--snapshot K]]

(also available as the command neuralstitches-view). With several results they are shown side by side
with the same camera; the slider follows the first result and the others show the snapshot at the
same relative position in their run. Each surface is rigidly aligned to the flat sheet (translation
and rotation only, which change neither the shape nor the energy). A run folder can be opened while
it is still running: the snapshots written so far are shown. Needs the `view` extra (pyvista).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from .energy import KnitShellMaterial
from .network import DisplacementMLP


def assemble(run_dir: Path, name: str) -> Path:
    """Write run_dir/view/<name>.pt in the format of run_knit.py, from the snapshots written so far."""
    config = json.loads((run_dir / "config.json").read_text())
    k = config["patterns"].index(name)
    pattern = torch.load(run_dir / "patterns.pt")[name]
    snaps = [torch.load(f) for f in sorted((run_dir / "snapshots").glob("step_*.pt"))]
    if not snaps:
        sys.exit(f"no snapshots yet in {run_dir / 'snapshots'}")
    history = json.loads((run_dir / "history.json").read_text()) if (run_dir / "history.json").exists() else []
    own = [{"epoch": s["epoch"], "kappa": s["kappa"], "state_dict": s["state_dict"], "energy": s["energies"][k]} for s in snaps]
    saved = {
        "state_dict": snaps[-1]["state_dict"],
        "history": [h[k] for h in history],
        "config": {"pattern": pattern, "pattern_dim": pattern.numel(), "material": config["material"], "x_label": "step",
                   "final_energy": own[-1]["energy"], "args": config["args"]},
        "kappas": None, "steps": None, "snapshots": own,
    }
    path = run_dir / "view" / f"{name}.pt"
    path.parent.mkdir(exist_ok=True)
    torch.save(saved, path)
    return path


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
            sys.exit(f"no snapshots in {path}: run run_knit.py with --snapshot-every N or --continuation N")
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
    plotter.show()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("target", nargs="+", help="a run folder (then optionally pattern names, default all of them) or .pt files with snapshots")
    parser.add_argument("--labels", nargs="+", default=None, help="a title for each result")
    parser.add_argument("--columns", type=int, default=3, help="panels per row")
    parser.add_argument("--per-cell", type=int, default=4, help="surface resolution per stitch")
    parser.add_argument("--png", default=None, help="write a screenshot instead of opening a window")
    parser.add_argument("--snapshot", type=int, default=-1, help="with --png: which snapshot (default: the last)")
    args = parser.parse_args(argv)
    if Path(args.target[0]).is_dir():
        run_dir = Path(args.target[0])
        names = args.target[1:] or json.loads((run_dir / "config.json").read_text())["patterns"]
        results, labels = [str(assemble(run_dir, n)) for n in names], args.labels or names
    else:
        results, labels = args.target, args.labels
    view_snapshots(results, labels, args.per_cell, args.png, args.snapshot, args.columns)


if __name__ == "__main__":
    main()
