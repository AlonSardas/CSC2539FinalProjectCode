import sys
from pathlib import Path

import numpy as np
import torch

from neuralstitches.energy import KnitShellMaterial
from neuralstitches.network import DisplacementMLP
from neuralstitches.utils.pyvistautils import align_rigidly


def load_panel(path, label: str | None = None, per_cell: int = 4) -> dict:
    """A panel for utils.pyvistautils.show_surface_snapshots from a result file with snapshots.

    The result is a .pt file of single_pattern_train.py (or of the viewer helpers of the other experiments): its
    snapshots are networks; each is evaluated on a grid of per_cell points per stitch and rigidly aligned to the
    flat sheet (translation and rotation only, which change neither the shape nor the energy).
    """
    label = label or Path(path).stem[-38:]
    saved = torch.load(path, map_location="cpu")
    if not saved["snapshots"]:
        sys.exit(f"no snapshots in {path}: run single_pattern_train.py with --snapshot-every N or --continuation N")
    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        config = saved["config"]
        material = KnitShellMaterial(**config["material"])
        pattern = config["pattern"]
        Ny, Nx = pattern.shape
        Lx, Ly = material.domain_size(Nx=Nx, Ny=Ny)
        nx, ny = Nx * per_cell, Ny * per_cell
        gx, gy = torch.meshgrid(torch.linspace(0, Lx, nx), torch.linspace(0, Ly, ny), indexing="xy")
        grid_xy = torch.stack([gx.flatten(), gy.flatten()], dim=1)
        scalars = material.stitch_values(pattern, grid_xy).numpy().reshape(ny, nx)
        flat = np.concatenate([grid_xy.numpy(), np.zeros((len(grid_xy), 1))], axis=1)
        model = DisplacementMLP(pattern_dim=config["pattern_dim"], domain_size=(Lx, Ly))
        poses, titles = [], []
        for snap in saved["snapshots"]:
            model.load_state_dict({k: v.double() for k, v in snap["state_dict"].items()})
            with torch.no_grad():
                points = model.surface(pattern)(grid_xy).numpy()
            poses.append(align_rigidly(points, flat))
            kappa = snap.get("kappa")
            titles.append(f"{label}\nepoch {snap['epoch']}" + (f"   kappa {kappa:.2f}" if kappa else "") + f"   energy {snap['energy']:.3f}")
    finally:
        torch.set_default_dtype(previous_dtype)
    return {"shape": (ny, nx), "poses": poses, "scalars": scalars, "titles": titles}


def view_snapshots(results, labels=None, per_cell: int = 4, png=None, snapshot: int = -1, columns: int = 3) -> None:
    """Open the slider viewer (or write a screenshot with png=...) on result files with snapshots, see load_panel."""
    from neuralstitches.utils.pyvistautils import show_surface_snapshots

    labels = labels or [None] * len(results)
    panels = [load_panel(path, label, per_cell) for path, label in zip(results, labels)]
    show_surface_snapshots(panels, png=png, snapshot=snapshot, columns=columns)
