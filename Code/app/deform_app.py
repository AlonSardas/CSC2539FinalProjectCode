"""The deformation app: a flat knit sheet in a window that you deform with the mouse (ARAP).

  python -m neuralstitches.app.deform_app [--run RUN_FOLDER] [--snapshot STEP] [--flat] [--refine 2] [--bending 1] [--anchors 5]

The window shows the stitch pattern (all 0, a flat pattern) on the left and, on the right, the surface that the network of the run
predicts for it, on a mesh of the sheet. The network is the 4096-point run with the decaying learning rate (the default run, see
DEFAULT_RUN); --run takes another run folder, --flat starts without a network, as a flat sheet.
"""
import argparse
import faulthandler
import json
import signal
import sys
import traceback
from pathlib import Path

import numpy as np

from neuralstitches.app.backprop import PatternUpdate, describe_update
from neuralstitches.app.mesh import grid_mesh
from neuralstitches.app.network_surface import load_network, predicted_positions
from neuralstitches.app.session import DeformSession
from neuralstitches.app.tracking import DeformationTracker, describe
from neuralstitches.energy import KnitShellMaterial

# the network the app starts from: 20,000 steps, 4096 points per pattern, decaying learning rate (6.1% mean gap to the benchmark)
DEFAULT_RUN = Path(__file__).resolve().parents[3] / "Results" / "Runs" / "2026_12_12_20_49_46"


def main(argv=None) -> None:
    material = KnitShellMaterial()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default=str(DEFAULT_RUN), help="a run folder of random_patterns_train.py: its network gives the starting surface (default: %(default)s)")
    parser.add_argument("--regularization", type=float, default=0.1, help="lambda of the regularized inverse dp = (J^T J + lambda I)^-1 J^T u: larger keeps the pattern change smaller")
    parser.add_argument("--flat", action="store_true", help="no network: start with a flat sheet")
    parser.add_argument("--snapshot", type=int, default=None, help="use the network of this step of the run instead of the final one")
    parser.add_argument("--stitches", type=int, nargs=2, default=(10, 10), metavar=("NX", "NY"), help="stitches across and up (default: 10 10, as the network)")
    parser.add_argument("--stitch-size", type=float, nargs=2, default=(material.dx, material.dy), metavar=("DX", "DY"))
    parser.add_argument("--refine", type=int, default=2, help="every stitch becomes refine x refine quads (default 2)")
    parser.add_argument("--bending", type=float, default=1.0, help="bending stiffness (0: plain ARAP, sharp creases are free); also a slider in the window")
    parser.add_argument("--anchors", type=int, default=5, help="pinned handles per outer edge at the start (default 5, 0: none); they can all be moved or removed")
    parser.add_argument("--iterations", type=int, default=2, help="ARAP iterations per mouse move")
    parser.add_argument("--print-deformation", choices=["off", "summary", "full"], default="summary",
                        help="print the displacement field u (new positions minus the previous ones) after every change: a summary line, or also the whole field")
    parser.add_argument("--png", default=None, help="write a screenshot of the sheet and exit (no window)")
    args = parser.parse_args(argv)

    flat = grid_mesh(tuple(args.stitches), tuple(args.stitch_size), args.refine)
    pattern = np.zeros((args.stitches[1], args.stitches[0]))  # the starting pattern: flat
    mesh, update = flat, None
    if not args.flat and not (Path(args.run) / "config.json").exists():
        print(f"no run folder at {args.run}: starting with a flat sheet (give --run RUN_FOLDER for a network)", flush=True)
        args.flat = True
    if not args.flat:
        print(f"starting surface: the network of {args.run} for the all-zero pattern", flush=True)
        size = json.loads((Path(args.run) / "config.json").read_text())["args"]["size"]
        if tuple(args.stitches) != (size, size):
            parser.error(f"the network of {args.run} is for {size} x {size} stitches, not {args.stitches[0]} x {args.stitches[1]}")
        model = load_network(args.run, args.snapshot)
        mesh = flat.with_positions(predicted_positions(model, flat.parameters, pattern))
        update = PatternUpdate(model, flat.parameters, pattern, args.regularization)
    session = DeformSession(mesh, iterations=args.iterations, bending=args.bending, anchors=args.anchors)
    tracker = DeformationTracker(session)
    if args.print_deformation != "off":
        tracker.listeners.append(lambda deformation: print(describe(deformation, mesh.vertices), flush=True))
    if update is not None:
        tracker.listeners.append(update)  # every field u is sent backwards through the network: dp = J^-1 u
        if args.print_deformation != "off":
            update.listeners.append(lambda u: print(describe_update(u), flush=True))
    if args.print_deformation == "full":
        tracker.listeners.append(lambda deformation: print(deformation.u, flush=True))
    if args.png:
        import pyvista as pv

        from neuralstitches.app.view import SurfaceView

        plotter = pv.Plotter(off_screen=True, window_size=(1200, 900))
        SurfaceView(session, plotter)
        plotter.show(screenshot=args.png)
        return

    from qtpy import QtWidgets

    from neuralstitches.app.main_window import MainWindow

    faulthandler.enable()  # a crash in C code prints the Python traceback
    # PyQt5 aborts the whole program when an exception escapes from an event handler, without a word: print it and go on
    sys.excepthook = lambda kind, value, trace: traceback.print_exception(kind, value, trace)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    check_options = ["--run", args.run, "--stitch-size", *map(str, args.stitch_size)] + ([] if args.snapshot is None else ["--snapshot", str(args.snapshot)])
    window = MainWindow(session, pattern, tuple(args.stitch_size), update, check_options)
    window.show()
    signal.signal(signal.SIGINT, signal.SIG_DFL)  # Ctrl-C ends the process at once: Qt's event loop does not run Python's handler
    app.exec()


if __name__ == "__main__":
    main()
