import matplotlib.pyplot as plt
import numpy as np
import torch

from neuralstitches.energy import KnitShellMaterial


def plot_result(model, knit_energy: KnitShellMaterial, pattern, history, x_label="epoch", final_energy=None, per_cell=6):
    """Figure with the stitch pattern, the energy history and the final surface.

    The surface is evaluated on per_cell x per_cell points per stitch and shown as an
    interactive 3D plot (rotate it with the mouse when the figure is shown).
    """
    Ny, Nx = pattern.shape
    Lx, Ly = knit_energy.domain_size(Nx=pattern.shape[1], Ny=pattern.shape[0])
    nx, ny = Nx * per_cell, Ny * per_cell
    gx, gy = torch.meshgrid(torch.linspace(0, Lx, nx), torch.linspace(0, Ly, ny), indexing="xy")
    grid_xy = torch.stack([gx.flatten(), gy.flatten()], dim=1)
    with torch.no_grad():
        s = knit_energy.stitch_values(pattern, grid_xy)
        R = model.surface(pattern)(grid_xy).reshape(ny, nx, 3).numpy()
    colors = plt.cm.coolwarm((s.reshape(ny, nx).numpy() + 1) / 2)

    fig = plt.figure(figsize=(15, 4.5))
    ax = fig.add_subplot(1, 3, 1)
    ax.imshow(pattern, origin="lower", extent=(0, Lx, 0, Ly), cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_title("stitch pattern s")

    ax = fig.add_subplot(1, 3, 2)
    noisy = x_label == "step"  # Adam: noisy batch energy, also show a moving average
    ax.semilogy(history, alpha=0.4 if noisy else 1.0)
    if noisy:
        window = min(50, len(history))
        ax.semilogy(np.arange(window - 1, len(history)), np.convolve(history, np.ones(window) / window, "valid"))
    ax.set_xlabel(x_label)
    ax.set_ylabel("energy")
    ax.set_title(f"energy vs {x_label}")

    ax = fig.add_subplot(1, 3, 3, projection="3d")
    ax.plot_surface(R[..., 0], R[..., 1], R[..., 2], facecolors=colors, linewidth=0, antialiased=True)
    ax.set_box_aspect(np.maximum(np.ptp(R.reshape(-1, 3), axis=0), 1e-3))
    ax.set_title("final surface" + ("" if final_energy is None else f", energy = {final_energy:.4g}"))
    fig.tight_layout()
    return fig


def plot_energy_maps(model, knit_energy: KnitShellMaterial, pattern, per_cell=6, chunk=1024):
    """Maps of the stretching and bending energy density over the domain, next to the pattern.

    Each title gives the total energy of that term (integral over the domain).
    """
    Ny, Nx = pattern.shape
    Lx, Ly = knit_energy.domain_size(Nx=pattern.shape[1], Ny=pattern.shape[0])
    nx, ny = Nx * per_cell, Ny * per_cell
    # cell-centered grid, evaluated in chunks to limit memory
    gx, gy = torch.meshgrid(
        (torch.arange(nx) + 0.5) * Lx / nx, (torch.arange(ny) + 0.5) * Ly / ny, indexing="xy"
    )
    xy = torch.stack([gx.flatten(), gy.flatten()], dim=1)
    terms = [torch.cat(t) for t in zip(*[
        [x.detach() for x in knit_energy.compute_energy_terms(model, c, pattern)] for c in xy.split(chunk)
    ])]
    cell_area = Lx * Ly / (nx * ny)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    axes[0].imshow(pattern, origin="lower", extent=(0, Lx, 0, Ly), cmap="coolwarm", vmin=-1, vmax=1)
    axes[0].set_title("stitch pattern s")
    for ax, density, name in zip(axes[1:], terms, ("stretching", "bending")):
        image = ax.imshow(density.reshape(ny, nx).numpy(), origin="lower", extent=(0, Lx, 0, Ly), cmap="viridis")
        fig.colorbar(image, ax=ax, fraction=0.046)
        ax.set_title(f"{name} energy density (total {density.sum().item() * cell_area:.3g})")
    fig.tight_layout()
    return fig
