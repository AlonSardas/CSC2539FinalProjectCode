"""Report figures: forward examples, named designs in Results/ReportFigures, each as two figures.

  python report_figures/forward_example.py

makes the figures of the report: every design in DESIGNS, each with its own settings (DEFAULTS, updated by the design's
entry in DESIGNS), and the network of RUN. A design's name as an argument makes only that one; an option given on the
command line overrides that setting for the designs made, for trying values (the figures of the report come from DESIGNS).

A design is Results/ReportFigures/NAME/pattern.npy, next to the Code folder: an (Ny, Nx) array of stitch values, row 0
at the bottom (the forward app's "Save pattern" writes one).
Writes to Figures/Report next to the Code folder:
  forward_NAME_pattern.pdf/.png    the pattern, every cell at the stitch size, no colour bar
  forward_NAME_surfaces.pdf/.png   one 3D view: the surface relaxed by energy minimization above (green, see-through),
                                   the network's surface below (green)
  forward_NAME_combined.pdf/.png   the same, with the network's surface coloured by the pattern (knit red, purl blue)

The relaxation is the one of the apps' "Check with optimization" (check_app: from a flat sheet, refine 3, 10 curvature
steps). It takes about half a minute, so it is computed once and kept next to the design, in
Results/ReportFigures/NAME/relaxed.npz; --recompute makes it again. The numbers (energies of both surfaces, the gap,
the rms distance, the network run and the figure's settings) go to Results/ReportFigures/NAME/energies.json. The relaxed surface is moved by the best rigid
motion onto the network's, so both are seen in the same pose, and then lifted by a fraction (lift) of the smallest height at which it would hide no
part of the network's surface from the camera. The camera looks from the isometric side, turned by rotation, at elevation
degrees above the sheet, with a parallel projection. Both energies and the rms distance are printed. Neither figure has text in it: the labels go in the LaTeX caption, so the figures can be scaled.
"""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pyvista as pv

from neuralstitches.app.check_app import compare
from neuralstitches.app.mesh import grid_mesh
from neuralstitches.app.network_surface import load_network, predicted_positions
from neuralstitches.energy import KnitShellMaterial
from neuralstitches.report_render import longest_edge, look, no_overlap_lift, save_render
from neuralstitches.triangle_shell import TriangleShell
from neuralstitches.utils.geometryutils import rigid_transform

HERE = Path(__file__).resolve().parent
RUN = HERE.parents[1] / "Results" / "Runs" / "2026_12_15_00_09_47"  # the network of the report (random patterns, rigid-mode penalties)
DEFAULTS = {
    "width": "column",  # a key of WIDTHS
    "elevation": 30.0,  # the camera's angle above the sheet, degrees (the isometric view would be 35.3)
    "rotation": 0.0,  # degrees the sheet is turned counter-clockwise about z, seen from above
    "lift": 0.5,  # fraction of the lift at which the upper surface would hide nothing of the lower
    "upper_opacity": 0.5,  # of the upper (relaxed) surface and its stitch lines
    "margin": 0.05,  # white border around the 3D view, as a fraction of its width
}
DESIGNS = {  # the figures of the report: design name -> its settings that differ from DEFAULTS
    "diagonal_stripes": {},
    "failure_t_shape": {},
    "failure_four_squares": {"rotation": 30.0, "lift": 0.3},
}
WIDTHS = {"column": (6.875 - 0.3125) / 2, "text": 6.875}  # inches: cvpr.sty's \textwidth and \columnsep
DPI = 300
REFINE, STEPS = 3, 10  # as check_app
COLORS = {"relaxed": ("#c4e2bf", "#8aa586"), "network": ("#c4e2bf", "#8aa586")}  # (surface, mesh edges): the apps' green for both
OUT = HERE.parents[1] / "Figures" / "Report"  # outside the repo, next to Report/
DATA = HERE.parents[1] / "Results" / "ReportFigures"  # outside the repo: NAME/pattern.npy, and NAME/relaxed.npz once relaxed


def relaxation(name: str, pattern: np.ndarray, shell: TriangleShell, kappa: float, recompute: bool) -> np.ndarray:
    """The surface relaxed from a flat sheet, from Results/ReportFigures/NAME/relaxed.npz if it is there for this pattern."""
    cache = DATA / name / "relaxed.npz"
    if cache.exists() and not recompute and np.array_equal(np.load(cache)["pattern"], pattern):
        print(f"loaded the relaxation from {cache}")
        return np.load(cache)["positions"]
    print(f"relaxing from a flat sheet ({STEPS} curvature steps) ...", flush=True)
    relaxed, _ = shell.relax(pattern, kappa, STEPS, callback=lambda step, steps, energy, positions: print(f"  step {step}/{steps}", flush=True))
    relaxed = np.asarray(relaxed)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, pattern=pattern, positions=relaxed)
    print(f"saved the relaxation to {cache}")
    return relaxed


def make(name: str, settings: dict, run: str, recompute: bool) -> None:
    """The figures of one design with its settings (the keys of DEFAULTS)."""
    pattern = np.load(DATA / name / "pattern.npy")
    Ny, Nx = pattern.shape
    material = KnitShellMaterial()
    stitch_size = (material.dx, material.dy)
    mesh = grid_mesh((Nx, Ny), stitch_size, REFINE)
    shell = TriangleShell(mesh.vertices, mesh.faces, stitch_size, material.h, material.nu, material.young)
    predicted = predicted_positions(load_network(run), mesh.parameters, pattern)
    relaxed = relaxation(name, pattern, shell, material.kappa, recompute)

    result = compare(shell, pattern, material.kappa, relaxed, predicted)
    (rs, rb), (ns, nb) = result["energies"]["relaxed"], result["energies"]["network"]
    print(f"{name}: energy: optimization {rs + rb:.3f} (stretching {rs:.3f}, bending {rb:.3f}), network {ns + nb:.3f} (stretching {ns:.3f}, bending {nb:.3f}), "
          f"network {100 * ((ns + nb) / (rs + rb) - 1):+.1f}%; rms distance {result['rms']:.3f} after the best rigid motion")

    OUT.mkdir(parents=True, exist_ok=True)
    W = WIDTHS[settings["width"]]

    # the pattern: cells at the stitch size, coolwarm from -1 to +1 as in the apps
    Lx, Ly = Nx * material.dx, Ny * material.dy
    fig = plt.figure(figsize=(W, W * Ly / Lx))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.pcolormesh(np.linspace(0, Lx, Nx + 1), np.linspace(0, Ly, Ny + 1), pattern, cmap="coolwarm", vmin=-1, vmax=1, edgecolors="white")
    ax.set_aspect("equal")
    ax.set_axis_off()
    for suffix in ("pdf", "png"):
        fig.savefig(OUT / f"forward_{name}_pattern.{suffix}", dpi=DPI)
    plt.close(fig)

    # the surfaces: relaxed moved onto the network's pose, then lifted above it; once with the network's surface in green,
    # once coloured by the pattern (every face in the colour of its stitch, as in the pattern figure)
    rotation, translation = rigid_transform(relaxed, predicted)
    relaxed = relaxed @ rotation.T + translation
    rows, columns = shell.face_stitch_cells(pattern.shape)
    stitch_colors = (matplotlib.colormaps["coolwarm"]((pattern[rows, columns] + 1) / 2)[:, :3] * 255).astype(np.uint8)
    for suffix, bottom_colors in (("surfaces", None), ("combined", stitch_colors)):
        full = render(OUT / f"forward_{name}_{suffix}", mesh, relaxed, predicted, W, settings, bottom_colors)
    (DATA / name / "energies.json").write_text(json.dumps({
        "run": str(Path(run).resolve()), "refine": REFINE, "steps": STEPS,
        "relaxed": {"stretching": rs, "bending": rb, "total": rs + rb}, "network": {"stretching": ns, "bending": nb, "total": ns + nb},
        "network_gap": (ns + nb) / (rs + rb) - 1, "rms_distance": result["rms"], "settings": settings, "no_overlap_lift": full}, indent=2))
    print(f"{name}: {settings}; the lift that hides nothing is {full:.3f}; saved {DATA / name / 'energies.json'}, "
          f"saved {OUT}/forward_{name}_pattern, _surfaces and _combined (.pdf/.png), {W:.3f} in wide")


def render(stem: Path, mesh, relaxed: np.ndarray, predicted: np.ndarray, W: float, settings: dict, bottom_colors: np.ndarray | None) -> float:
    """Draw the relaxed surface lifted above the predicted one and save stem.png and stem.pdf, W inches wide; returns the lift
    that hides nothing. bottom_colors: (faces, 3) uint8 colours of the predicted surface instead of its plain green."""
    plotter = pv.Plotter(off_screen=True, window_size=(int(W * DPI), int(W * DPI)))
    plotter.set_background("white")
    plotter.enable_parallel_projection()
    plotter.enable_depth_peeling()  # draws see-through surfaces in the right order
    look(plotter, settings["elevation"], settings["rotation"])  # the camera's direction does not depend on what is in the scene
    full = no_overlap_lift(plotter.camera, relaxed, predicted, longest_edge(mesh.vertices, mesh.faces))  # columns as wide as the longest edge
    lifted = relaxed + np.array([0.0, 0.0, settings["lift"] * full])
    lines = np.column_stack([np.full(len(mesh.stitch_lines), 2), mesh.stitch_lines]).ravel()
    for kind, positions, opacity in (("relaxed", lifted, settings["upper_opacity"]), ("network", predicted, 1.0)):
        surface = pv.PolyData.from_regular_faces(positions, mesh.faces)
        if kind == "network" and bottom_colors is not None:
            surface.cell_data["stitch"] = bottom_colors
            plotter.add_mesh(surface, scalars="stitch", rgb=True)  # no mesh edges: the stitch lines outline the cells
        else:
            plotter.add_mesh(surface, color=COLORS[kind][0], show_edges=True, edge_color=COLORS[kind][1], line_width=0.5, opacity=opacity)
        plotter.add_mesh(pv.PolyData(positions, lines=lines), color="#1b2a41", line_width=3, opacity=opacity)
    look(plotter, settings["elevation"], settings["rotation"])
    image = plotter.screenshot(return_img=True)
    plotter.close()
    save_render(stem, image, W, settings["margin"], DPI)
    return full


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", default=list(DESIGNS), help="designs, folders in Results/ReportFigures (default: the report's, %(default)s)")
    parser.add_argument("--run", default=str(RUN), help="the network's run folder (default: the report's, %(default)s)")
    parser.add_argument("--width", choices=sorted(WIDTHS), help="width of each figure in the report")
    parser.add_argument("--lift", type=float, help="the lift as a fraction of the one at which the upper surface hides nothing of the lower (1: nothing hidden)")
    parser.add_argument("--upper-opacity", type=float, help="opacity of the upper (relaxed) surface and its stitch lines (1: opaque)")
    parser.add_argument("--elevation", type=float, help="the camera's angle above the sheet in degrees (the isometric view is 35.3)")
    parser.add_argument("--rotation", type=float, help="degrees the sheet is turned counter-clockwise about z, seen from above")
    parser.add_argument("--margin", type=float, help="white border around the 3D view, as a fraction of its width")
    parser.add_argument("--recompute", action="store_true", help="relax again, even if the saved relaxation is there")
    args = parser.parse_args()
    overrides = {key: value for key in DEFAULTS if (value := getattr(args, key)) is not None}
    for name in args.names:
        make(name, DEFAULTS | DESIGNS.get(name, {}) | overrides, args.run, args.recompute)
