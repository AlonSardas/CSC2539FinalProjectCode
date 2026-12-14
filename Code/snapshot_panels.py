import sys
from pathlib import Path

import numpy as np
import torch

from neuralstitches.energy import KnitShellMaterial
from neuralstitches.network import DisplacementMLP
from neuralstitches.utils.geometryutils import align_rigidly


def surface_panel(material: KnitShellMaterial, pattern: torch.Tensor, pattern_dim: int, state_dicts: list, titles: list, per_cell: int = 4) -> dict:
    """A panel for utils.pyvistautils.show_surface_snapshots: the surface of each network (state dict) on one pattern.

    Each network is evaluated on a grid of per_cell points per stitch and rigidly aligned to the flat sheet
    (translation and rotation only, which change neither the shape nor the energy). pattern_dim is 0 for an
    (x, y)-only network, or the number of stitches for a network that takes the pattern. titles: one text per network.
    """
    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        Ny, Nx = pattern.shape
        Lx, Ly = material.domain_size(Nx=Nx, Ny=Ny)
        nx, ny = Nx * per_cell, Ny * per_cell
        gx, gy = torch.meshgrid(torch.linspace(0, Lx, nx), torch.linspace(0, Ly, ny), indexing="xy")
        grid_xy = torch.stack([gx.flatten(), gy.flatten()], dim=1)
        scalars = material.stitch_values(pattern.double().cpu(), grid_xy).numpy().reshape(ny, nx)
        flat = np.concatenate([grid_xy.numpy(), np.zeros((len(grid_xy), 1))], axis=1)
        model = DisplacementMLP(pattern_dim=pattern_dim, domain_size=(Lx, Ly), hidden_dim=state_dicts[0]["hidden.0.weight"].shape[0])
        poses = []
        for state in state_dicts:
            model.load_state_dict({k: v.double() for k, v in state.items()})
            with torch.no_grad():
                points = model.surface(pattern.double().cpu())(grid_xy).numpy()
            poses.append(align_rigidly(points, flat))
    finally:
        torch.set_default_dtype(previous_dtype)
    return {"shape": (ny, nx), "poses": poses, "scalars": scalars, "titles": titles}


def load_panel(path, label: str | None = None, per_cell: int = 4) -> dict:
    """A panel from a result file with snapshots: .pt of single_pattern_train.py (or assembled by predefined_view.py)."""
    label = label or Path(path).stem[-38:]
    saved = torch.load(path, map_location="cpu")
    if not saved["snapshots"]:
        sys.exit(f"no snapshots in {path}: run single_pattern_train.py with --snapshot-every N or --continuation N")
    config = saved["config"]
    titles = []
    for snap in saved["snapshots"]:
        kappa = snap.get("kappa")
        titles.append(f"{label}\nepoch {snap['epoch']}" + (f"   kappa {kappa:.2f}" if kappa else "") + f"   energy {snap['energy']:.3f}")
    return surface_panel(KnitShellMaterial(**config["material"]), config["pattern"], config["pattern_dim"],
                         [snap["state_dict"] for snap in saved["snapshots"]], titles, per_cell)


def view_snapshots(results, labels=None, per_cell: int = 4, png=None, snapshot: int = -1, columns: int = 3) -> None:
    """Open the slider viewer (or write a screenshot with png=...) on result files with snapshots, see load_panel."""
    from neuralstitches.utils.pyvistautils import show_surface_snapshots

    labels = labels or [None] * len(results)
    panels = [load_panel(path, label, per_cell) for path, label in zip(results, labels)]
    show_surface_snapshots(panels, png=png, snapshot=snapshot, columns=columns)
