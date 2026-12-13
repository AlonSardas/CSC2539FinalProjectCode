"""The forward app: from a pattern to a surface. Paint the stitch pattern (knit, purl, or any value k) and see the network's surface.

  python -m neuralstitches.app.forward_app [--run RUN_FOLDER] [--snapshot STEP] [--refine 3]

The left side is the 10 x 10 pattern (what the network takes as input), the right side is the surface the network predicts for it.
"Check with optimization" relaxes the thin-shell energy from a flat sheet for the same pattern, in a window of its own, next to the
network's prediction. The backward app (backward_app.py) goes the other way: you deform a surface and it suggests the pattern.
"""
import argparse
import faulthandler
import json
import signal
import sys
import traceback
from pathlib import Path

from neuralstitches.app.common import DEFAULT_RUN, check_options
from neuralstitches.app.mesh import grid_mesh
from neuralstitches.app.network_surface import load_network
from neuralstitches.energy import KnitShellMaterial


def main(argv=None) -> None:
    material = KnitShellMaterial()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default=str(DEFAULT_RUN), help="a run folder of random_patterns_train.py: its network is shown (default: %(default)s)")
    parser.add_argument("--snapshot", type=int, default=None, help="use the network of this step of the run instead of the final one")
    parser.add_argument("--refine", type=int, default=3, help="every stitch becomes refine x refine quads in the 3D view (default 3)")
    parser.add_argument("--stitch-size", type=float, nargs=2, default=(material.dx, material.dy), metavar=("DX", "DY"))
    args = parser.parse_args(argv)
    if not (Path(args.run) / "config.json").exists():
        parser.error(f"no run folder at {args.run} (give --run RUN_FOLDER)")
    size = json.loads((Path(args.run) / "config.json").read_text())["args"]["size"]  # the network takes a size x size pattern
    mesh = grid_mesh((size, size), tuple(args.stitch_size), args.refine)
    model = load_network(args.run, args.snapshot)

    from qtpy import QtWidgets

    from neuralstitches.app.forward_window import ForwardWindow

    faulthandler.enable()
    sys.excepthook = lambda kind, value, trace: traceback.print_exception(kind, value, trace)  # PyQt5 would abort silently on an exception
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = ForwardWindow(model, mesh, (size, size), tuple(args.stitch_size), check_options(args.run, args.stitch_size, args.snapshot))
    window.show()
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    app.exec()


if __name__ == "__main__":
    main()
