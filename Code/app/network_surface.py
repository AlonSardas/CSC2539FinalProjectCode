import json
from pathlib import Path

import numpy as np
import torch

from neuralstitches.energy import KnitShellMaterial
from neuralstitches.network import DisplacementMLP


def load_network(run_dir, snapshot: int | None = None) -> DisplacementMLP:
    """The network of a run of random_patterns_train.py (its final weights, or the snapshot of that step), in float64."""
    run_dir = Path(run_dir)
    args = json.loads((run_dir / "config.json").read_text())["args"]
    size = args["size"]
    material = KnitShellMaterial(kappa=args["kappa"])
    if snapshot is None:
        state = torch.load(run_dir / "final_model.pt")
    else:
        state = torch.load(run_dir / "snapshots" / f"step_{snapshot:05d}.pt")["state_dict"]
    width = state["hidden.0.weight"].shape[0]  # runs differ in their hidden width
    model = DisplacementMLP(pattern_dim=size * size, domain_size=material.domain_size(Nx=size, Ny=size), hidden_dim=width, zero_last_layer=False).double()
    model.load_state_dict({k: v.double() for k, v in state.items()})
    return model


def predicted_positions(model: DisplacementMLP, parameters: np.ndarray, pattern: np.ndarray) -> np.ndarray:
    """The surface the network predicts for a stitch pattern (Ny, Nx), at the (x, y) parameters (n, 2): positions (n, 3)."""
    with torch.no_grad():
        u = model(torch.as_tensor(parameters, dtype=torch.float64), torch.as_tensor(np.asarray(pattern), dtype=torch.float64).flatten()).numpy()
    return np.c_[parameters, np.zeros(len(parameters))] + u
