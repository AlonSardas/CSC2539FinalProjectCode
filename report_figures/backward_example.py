"""Report figures: backward examples, states saved by the backward app ("Save state") in Results/ReportFigures.

  python report_figures/backward_example.py

makes the figures of the report: every example in EXAMPLES, each with its own settings (DEFAULTS, updated by the
example's entry). An example's name as an argument makes only that one; an option given on the command line overrides
that setting for the examples made, for trying values (the figures of the report come from EXAMPLES).

An example is Results/ReportFigures/NAME/backward_state.npz, next to the Code folder. Writes to Figures/Report:
  backward_NAME_pattern.pdf/.png     the suggested pattern as the app shows it: coolwarm from -1 to +1, values above +1
                                     orange and below -1 purple, each with a black X; every cell at the stitch size
  backward_NAME_network.pdf/.png     your surface (ARAP, edited by hand, with its handles) below, and above it the network's
                                     surface for the suggested pattern (see-through), lifted so that it hides nothing of yours
  backward_NAME_reference.pdf/.png   the reference solver's surface alone: the suggested pattern relaxed from a flat sheet on
                                     a triangle mesh, as the apps' "Check with optimization"

The relaxation (check_app: refine 3, 10 curvature steps) is computed once and kept in Results/ReportFigures/NAME/relaxed.npz;
--recompute makes it again. Its energy and the network surface's energy (both on the triangle mesh), the rms distances
to your surface and between the two, and the settings go to Results/ReportFigures/NAME/energies.json.

The network's surface and the reference's are moved by the best rigid motion onto your surface (same pose in every
figure); the network's is lifted by a fraction (lift) of the smallest height at which it would hide nothing of yours. The camera looks from the direction of the camera saved with the state, or,
with elevation set, from the isometric side at that elevation (turned by rotation), with a parallel projection. Every handle
is drawn in the app's orange (anchors and groups are not told apart). No text in the figures.
"""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pyvista as pv
from matplotlib.colors import to_rgba
from scipy.interpolate import RegularGridInterpolator

from neuralstitches.app.check_app import total_energy
from neuralstitches.app.common import ABOVE, BELOW
from neuralstitches.app.mesh import grid_mesh
from neuralstitches.app.view import COLORS as HANDLE_COLORS
from neuralstitches.energy import KnitShellMaterial
from neuralstitches.report_render import longest_edge, look, no_overlap_lift, save_render
from neuralstitches.triangle_shell import TriangleShell
from neuralstitches.utils.geometryutils import rigid_transform

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "Results" / "ReportFigures"  # outside the repo: NAME/backward_state.npz, NAME/relaxed.npz, NAME/energies.json
OUT = HERE.parents[1] / "Figures" / "Report"  # outside the repo
DEFAULTS = {
    "width": "column",  # a key of WIDTHS
    "elevation": None,  # None: the direction of the camera saved with the state; a number: the isometric side at this angle
    "rotation": 0.0,  # with elevation: degrees the sheet is turned counter-clockwise about z, seen from above
    "lift": 1.2,  # fraction of the lift at which the network's surface would hide nothing of yours (1: no overlap, just touching)
    "upper_opacity": 0.5,  # of the network's surface (above yours) and its stitch lines
    "margin": 0.05,  # white border around the 3D view, as a fraction of its width
    "handle_size": 10,  # handle spheres, in pixels of the render
}
EXAMPLES = {  # the figures of the report: example name -> its settings that differ from DEFAULTS
    "backward": {},
}
WIDTHS = {"column": (6.875 - 0.3125) / 2, "text": 6.875}  # inches: cvpr.sty's \textwidth and \columnsep
DPI = 300
REFINE, STEPS = 3, 10  # the reference solver, as check_app
SURFACE = ("#c4e2bf", "#8aa586")  # (surface, mesh edges): the apps' green


def pattern_colors(pattern: np.ndarray) -> np.ndarray:
    """(Ny, Nx, 4) colours as the app's pattern view: coolwarm over -1 ... +1, values outside it in ABOVE / BELOW."""
    colors = matplotlib.colormaps["coolwarm"]((np.clip(pattern, -1, 1) + 1) / 2)
    colors[pattern > 1 + 1e-9] = to_rgba(ABOVE)
    colors[pattern < -1 - 1e-9] = to_rgba(BELOW)
    return colors


def on_grid(positions: np.ndarray, parameters: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Positions given at the vertices of a regular grid (parameters), interpolated bilinearly at the points xy."""
    xs, ys = np.unique(parameters[:, 0]), np.unique(parameters[:, 1])
    order = np.lexsort((parameters[:, 0], parameters[:, 1]))  # row by row: y slow, x fast
    grid = positions[order].reshape(len(ys), len(xs), 3)
    return RegularGridInterpolator((ys, xs), grid)(xy[:, ::-1])


def relaxation(name: str, pattern: np.ndarray, shell: TriangleShell, kappa: float, recompute: bool) -> np.ndarray:
    cache = DATA / name / "relaxed.npz"
    if cache.exists() and not recompute and np.array_equal(np.load(cache)["pattern"], pattern):
        print(f"loaded the relaxation from {cache}")
        return np.load(cache)["positions"]
    print(f"relaxing the suggested pattern from a flat sheet ({STEPS} curvature steps) ...", flush=True)
    relaxed = np.asarray(shell.relax(pattern, kappa, STEPS, callback=lambda step, steps, energy, positions: print(f"  step {step}/{steps}", flush=True))[0])
    np.savez(cache, pattern=pattern, positions=relaxed)
    return relaxed


def render(stem: Path, state, lower: dict, settings: dict, upper: dict | None = None, handles: bool = False) -> float:
    """lower (dict: positions, faces, lines), with the handles if handles, and the upper surface (same dict, already aligned)
    lifted above it if given; returns the lift that hides nothing (0 without an upper surface)."""
    W = WIDTHS[settings["width"]]
    plotter = pv.Plotter(off_screen=True, window_size=(int(W * DPI), int(W * DPI)))
    plotter.set_background("white")
    plotter.enable_parallel_projection()
    plotter.enable_depth_peeling()  # draws see-through surfaces in the right order

    def aim():
        if settings["elevation"] is None:
            plotter.camera.position, plotter.camera.focal_point, plotter.camera.up = state["camera_position"], state["camera_focal_point"], state["camera_up"]
            plotter.reset_camera()
        else:
            look(plotter, settings["elevation"], settings["rotation"])

    aim()  # the camera's direction does not depend on what is in the scene
    layers, full = [(lower["positions"], lower["faces"], lower["lines"], 1.0)], 0.0
    if upper is not None:
        column = max(longest_edge(lower["positions"], lower["faces"]), longest_edge(upper["positions"], upper["faces"]))
        full = no_overlap_lift(plotter.camera, upper["positions"], lower["positions"], column)
        layers.append((upper["positions"] + np.array([0.0, 0.0, settings["lift"] * full]), upper["faces"], upper["lines"], settings["upper_opacity"]))
    for positions, tri, lines, opacity in layers:
        plotter.add_mesh(pv.PolyData.from_regular_faces(positions, tri), color=SURFACE[0], show_edges=True, edge_color=SURFACE[1], line_width=0.5, opacity=opacity)
        segments = np.column_stack([np.full(len(lines), 2), lines]).ravel()
        plotter.add_mesh(pv.PolyData(positions, lines=segments), color="#1b2a41", line_width=3, opacity=opacity)
    if handles:
        color = np.array(HANDLE_COLORS["moving"]) / 255  # every handle in the app's orange: anchors and groups are not told apart
        plotter.add_mesh(pv.PolyData(state["handle_targets"]), color=color, point_size=settings["handle_size"], render_points_as_spheres=True)
    aim()
    image = plotter.screenshot(return_img=True)
    plotter.close()
    save_render(stem, image, W, settings["margin"], DPI)
    return full


def make(name: str, settings: dict, recompute: bool) -> None:
    state = dict(np.load(DATA / name / "backward_state.npz"))
    pattern = state["suggested_pattern"]
    Ny, Nx = pattern.shape
    material = KnitShellMaterial()
    stitch_size = (material.dx, material.dy)
    OUT.mkdir(parents=True, exist_ok=True)
    W = WIDTHS[settings["width"]]

    # the suggested pattern, as in the app
    Lx, Ly = Nx * material.dx, Ny * material.dy
    fig = plt.figure(figsize=(W, W * Ly / Lx))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.imshow(pattern_colors(pattern), origin="lower", extent=(0, Lx, 0, Ly), interpolation="nearest")
    for x in np.linspace(0, Lx, Nx + 1):
        ax.axvline(x, color="white", linewidth=0.8)
    for y in np.linspace(0, Ly, Ny + 1):
        ax.axhline(y, color="white", linewidth=0.8)
    inset = 0.18
    for row, column in zip(*np.nonzero(np.abs(pattern) > 1 + 1e-9)):  # a black X on every value outside -1 ... +1
        x0, x1 = (column + inset) * material.dx, (column + 1 - inset) * material.dx
        y0, y1 = (row + inset) * material.dy, (row + 1 - inset) * material.dy
        ax.plot([x0, x1], [y0, y1], color="#111111", linewidth=1.2)
        ax.plot([x0, x1], [y1, y0], color="#111111", linewidth=1.2)
    ax.set_xlim(0, Lx)
    ax.set_ylim(0, Ly)
    ax.set_axis_off()
    for suffix in ("pdf", "png"):
        fig.savefig(OUT / f"backward_{name}_pattern.{suffix}", dpi=DPI)
    plt.close(fig)

    # the reference: the suggested pattern relaxed on the triangle mesh of check_app
    mesh = grid_mesh((Nx, Ny), stitch_size, REFINE)
    shell = TriangleShell(mesh.vertices, mesh.faces, stitch_size, material.h, material.nu, material.young)
    relaxed = relaxation(name, pattern, shell, material.kappa, recompute)
    surface, network = state["surface"], state["network_surface"]
    surface_fine = on_grid(surface, state["parameters"], mesh.parameters)  # your surface at the reference mesh's vertices
    network_fine = on_grid(network, state["parameters"], mesh.parameters)

    # both upper surfaces moved by the best rigid motion onto your surface
    rotation, translation = rigid_transform(network, surface)
    network_aligned = network @ rotation.T + translation
    rotation, translation = rigid_transform(relaxed, surface_fine)
    relaxed_aligned = relaxed @ rotation.T + translation
    yours = {"positions": surface, "faces": state["faces"], "lines": state["stitch_lines"]}
    full = render(OUT / f"backward_{name}_network", state, yours, settings,
                  upper={"positions": network_aligned, "faces": state["faces"], "lines": state["stitch_lines"]}, handles=True)
    render(OUT / f"backward_{name}_reference", state, {"positions": relaxed_aligned, "faces": mesh.faces, "lines": mesh.stitch_lines}, settings)

    def rms(a, b):
        rotation, translation = rigid_transform(a, b)
        return float(np.sqrt((((a @ rotation.T + translation) - b) ** 2).sum(1).mean()))

    (rs, rb), (ns, nb) = total_energy(shell, pattern, material.kappa, relaxed), total_energy(shell, pattern, material.kappa, network_fine)
    numbers = {
        "run": str(state["options"][list(state["options"]).index("--run") + 1]), "regularization": float(state["regularization"]), "fit": float(state["fit"]),
        "pattern_range": [float(pattern.min()), float(pattern.max())], "stitches_outside_pm1": int((np.abs(pattern) > 1 + 1e-9).sum()),
        "reference": {"stretching": rs, "bending": rb, "total": rs + rb}, "network": {"stretching": ns, "bending": nb, "total": ns + nb},
        "network_gap": (ns + nb) / (rs + rb) - 1,
        "rms_distance": {"network_to_yours": rms(network, surface), "reference_to_yours": rms(relaxed, surface_fine), "network_to_reference": rms(network_fine, relaxed)},
        "refine": REFINE, "steps": STEPS, "settings": settings, "no_overlap_lift": full,
    }
    (DATA / name / "energies.json").write_text(json.dumps(numbers, indent=2))
    d = numbers["rms_distance"]
    print(f"{name}: suggested pattern {pattern.min():+.2f} ... {pattern.max():+.2f} ({numbers['stitches_outside_pm1']} outside +-1), fit {numbers['fit']:.2f}; "
          f"energy reference {rs + rb:.3f} (stretching {rs:.3f}, bending {rb:.3f}), network {ns + nb:.3f} ({100 * numbers['network_gap']:+.1f}%); "
          f"rms to your surface: network {d['network_to_yours']:.3f}, reference {d['reference_to_yours']:.3f}; network to reference {d['network_to_reference']:.3f}")
    print(f"{name}: {settings}; saved {OUT}/backward_{name}_pattern, _network and _reference (.pdf/.png), and {DATA / name / 'energies.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", default=list(EXAMPLES), help="examples, folders in Results/ReportFigures (default: the report's, %(default)s)")
    parser.add_argument("--width", choices=sorted(WIDTHS), help="width of each figure in the report")
    parser.add_argument("--elevation", type=float, help="look from the isometric side at this angle above the sheet instead of the saved camera's direction")
    parser.add_argument("--rotation", type=float, help="with --elevation: degrees the sheet is turned counter-clockwise about z, seen from above")
    parser.add_argument("--lift", type=float, help="the network's lift as a fraction of the one at which it hides nothing of your surface (1: nothing hidden)")
    parser.add_argument("--upper-opacity", type=float, help="opacity of the network's surface and its stitch lines (1: opaque)")
    parser.add_argument("--margin", type=float, help="white border around the 3D view, as a fraction of its width")
    parser.add_argument("--handle-size", type=float, help="handle spheres, in pixels of the render")
    parser.add_argument("--recompute", action="store_true", help="relax again, even if the saved relaxation is there")
    args = parser.parse_args()
    overrides = {key: value for key in DEFAULTS if (value := getattr(args, key)) is not None}
    for name in args.names:
        make(name, DEFAULTS | EXAMPLES.get(name, {}) | overrides, args.recompute)
