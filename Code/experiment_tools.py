"""Helpers shared by the experiment scripts (each script stays standalone and imports only from here and the package)."""
import torch

from .energy import KnitShellMaterial
from .geometry import compute_fundamental_forms
from .network import DisplacementMLP


def cpu_state(state_dict):
    """A copy of a state dict on the CPU, so a result saved on a GPU loads anywhere."""
    return {k: v.detach().cpu() for k, v in state_dict.items()}


class Tee:
    """Write to the terminal and to the log file."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


def summarize(model, knit_energy, pattern, history, final_energy):
    """Scalar diagnostics of the final configuration, on a 32 x 32 grid of points."""
    Lx, Ly = knit_energy.domain_size(Nx=pattern.shape[1], Ny=pattern.shape[0])
    g = torch.linspace(0.5 / 32, 1 - 0.5 / 32, 32)
    gx, gy = torch.meshgrid(g * Lx, g * Ly, indexing="xy")
    xy = torch.stack([gx.flatten(), gy.flatten()], dim=1)
    surface = model.surface(pattern)
    a, b = compute_fundamental_forms(surface, xy)
    stretch = torch.linalg.eigvalsh(a.detach()).sqrt()  # principal stretches, 1 = unstretched
    R = surface(xy).detach()
    density = knit_energy.compute_energy_density(model, xy, pattern).detach()
    return {
        "energy_start": history[0],
        "energy_last": history[-1],
        "energy_fresh_points": final_energy,
        "flat_sheet_energy": (Lx * Ly * knit_energy.compute_energy_density(
            DisplacementMLP(pattern_dim=model.pattern_dim, domain_size=(Lx, Ly), zero_last_layer=True), xy, pattern
        ).detach().mean()).item(),
        "stretch_min": stretch.min().item(),
        "stretch_median": stretch.median().item(),
        "stretch_max": stretch.max().item(),
        "abs_b_max": b.detach().abs().max().item(),
        "target_abs_b": knit_energy.kappa,
        "density_mean": density.mean().item(),
        "density_max": density.max().item(),
        "z_range": [R[:, 2].min().item(), R[:, 2].max().item()],
        "xy_extent": [(R[:, i].max() - R[:, i].min()).item() for i in range(2)],
    }
