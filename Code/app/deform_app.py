"""The deformation app: a flat knit sheet in a window that you deform with the mouse (ARAP).

  python -m neuralstitches.app.deform_app [--stitches 10 10] [--stitch-size 1.4 1.2] [--refine 2] [--bending 5] [--free-edges]
"""
import argparse

from neuralstitches.app.mesh import grid_mesh
from neuralstitches.app.session import DeformSession
from neuralstitches.app.window import DeformWindow
from neuralstitches.energy import KnitShellMaterial


def main(argv=None) -> None:
    material = KnitShellMaterial()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stitches", type=int, nargs=2, default=(10, 10), metavar=("NX", "NY"), help="stitches across and up (default: 10 10, as the network)")
    parser.add_argument("--stitch-size", type=float, nargs=2, default=(material.dx, material.dy), metavar=("DX", "DY"))
    parser.add_argument("--refine", type=int, default=2, help="every stitch becomes refine x refine quads (default 2)")
    parser.add_argument("--bending", type=float, default=5.0, help="bending stiffness (0: plain ARAP, sharp creases are free); also a slider in the window")
    parser.add_argument("--iterations", type=int, default=2, help="ARAP iterations per mouse move")
    parser.add_argument("--free-edges", action="store_true", help="start with the four outer edges free (default: locked at their rest position)")
    parser.add_argument("--png", default=None, help="write a screenshot of the window and exit (no window)")
    args = parser.parse_args(argv)

    mesh = grid_mesh(tuple(args.stitches), tuple(args.stitch_size), args.refine)
    window = DeformWindow(DeformSession(mesh, iterations=args.iterations, bending=args.bending, lock_edges=not args.free_edges), off_screen=args.png is not None)
    window.show(screenshot=args.png)


if __name__ == "__main__":
    main()
