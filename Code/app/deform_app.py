"""The deformation app: a flat knit sheet in a window that you deform with the mouse (ARAP).

  python -m neuralstitches.app.deform_app [--stitches 10 10] [--stitch-size 1.4 1.2] [--refine 2] [--bending 1] [--anchors 5]
"""
import argparse
import signal

from neuralstitches.app.mesh import grid_mesh
from neuralstitches.app.session import DeformSession
from neuralstitches.app.tracking import DeformationTracker, describe
from neuralstitches.energy import KnitShellMaterial


def main(argv=None) -> None:
    material = KnitShellMaterial()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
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

    mesh = grid_mesh(tuple(args.stitches), tuple(args.stitch_size), args.refine)
    session = DeformSession(mesh, iterations=args.iterations, bending=args.bending, anchors=args.anchors)
    tracker = DeformationTracker(session)
    if args.print_deformation != "off":
        tracker.listeners.append(lambda deformation: print(describe(deformation, mesh.vertices), flush=True))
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

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = MainWindow(session)
    window.show()
    signal.signal(signal.SIGINT, signal.SIG_DFL)  # Ctrl-C ends the process at once: Qt's event loop does not run Python's handler
    app.exec()


if __name__ == "__main__":
    main()
