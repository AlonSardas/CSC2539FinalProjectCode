"""Check a stitch pattern by relaxing the thin shell from a flat sheet, next to what the network predicts for it.

  python -m neuralstitches.app.check_app PATTERN.npy [--run RUN_FOLDER] [--refine 3] [--steps 10]

PATTERN.npy is an (Ny, Nx) array of stitch values (soft values, not only +-1). The left view relaxes the energy from the flat
sheet in curvature steps (the sheet changes after every step), the right view is the network's surface for the same pattern.
The deformation app starts this program from its "Check with optimization" button, in a window of its own, since the
relaxation takes a while.
"""
import argparse
import faulthandler
import signal
import sys
import traceback
from pathlib import Path

import numpy as np
import torch

from neuralstitches.app.deform_app import DEFAULT_RUN
from neuralstitches.app.mesh import grid_mesh
from neuralstitches.app.network_surface import load_network, predicted_positions
from neuralstitches.energy import KnitShellMaterial
from neuralstitches.triangle_shell import TriangleShell
from neuralstitches.utils.geometryutils import rigid_transform


def compare(shell: TriangleShell, pattern: np.ndarray, kappa: float, relaxed: np.ndarray, predicted: np.ndarray) -> dict:
    """Energies of both surfaces under the shell energy, and the rms distance between them after the best rigid motion."""
    rows, columns = shell.face_stitch_cells(pattern.shape)
    face_stitch = torch.as_tensor(pattern[rows, columns], dtype=shell.dtype)
    energies = {}
    for name, positions in (("relaxed", relaxed), ("network", predicted)):
        terms = shell.energy_terms(torch.as_tensor(positions, dtype=shell.dtype), face_stitch, kappa)
        energies[name] = (float(terms.stretching), float(terms.bending))
    rotation, translation = rigid_transform(relaxed, predicted)
    moved = relaxed @ rotation.T + translation
    return {"energies": energies, "rms": float(np.sqrt(((moved - predicted) ** 2).sum(1).mean()))}


def main(argv=None) -> None:
    material = KnitShellMaterial()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pattern", help=".npy file with the (Ny, Nx) stitch values")
    parser.add_argument("--run", default=str(DEFAULT_RUN), help="run folder of the network to compare with (default: %(default)s)")
    parser.add_argument("--snapshot", type=int, default=None)
    parser.add_argument("--refine", type=int, default=3, help="every stitch becomes refine x refine quads (default 3: about 4000 triangles)")
    parser.add_argument("--steps", type=int, default=10, help="curvature steps of the continuation (default 10, as Niu et al.)")
    parser.add_argument("--stitch-size", type=float, nargs=2, default=(material.dx, material.dy), metavar=("DX", "DY"))
    parser.add_argument("--no-window", action="store_true", help="print the result and exit")
    args = parser.parse_args(argv)

    pattern = np.load(args.pattern)
    Ny, Nx = pattern.shape
    mesh = grid_mesh((Nx, Ny), tuple(args.stitch_size), args.refine)
    shell = TriangleShell(mesh.vertices, mesh.faces, tuple(args.stitch_size), material.h, material.nu, material.young)
    model = load_network(args.run, args.snapshot)
    predicted = predicted_positions(model, mesh.parameters, pattern)

    if args.no_window:
        relaxed, terms = shell.relax(pattern, material.kappa, args.steps, callback=lambda step, steps, energy, _positions: print(f"step {step}/{steps}: energy {energy:.4f}", flush=True))
        print(compare(shell, pattern, material.kappa, relaxed, predicted))
        return

    from pyvistaqt import QtInteractor
    from qtpy import QtCore, QtWidgets

    from neuralstitches.app.prediction_view import PredictionView, link_renders

    class Worker(QtCore.QThread):
        progress = QtCore.Signal(int, int, float, object)
        finished_with = QtCore.Signal(object)

        def run(self):
            relaxed, _ = shell.relax(pattern, material.kappa, args.steps, callback=lambda step, steps, energy, positions: self.progress.emit(step, steps, energy, positions))
            self.finished_with.emit(relaxed)

    class Window(QtWidgets.QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("Check with optimization")
            self.resize(1400, 760)
            self.left, self.right = QtInteractor(self), QtInteractor(self)
            self.left_view = PredictionView(self.left, mesh, np.c_[mesh.parameters, np.zeros(len(mesh.parameters))], self.left.renderer.camera)
            self.right_view = PredictionView(self.right, mesh, predicted, self.left.renderer.camera)
            link_renders(self.left, self.right, self.left.renderer.camera)
            self.status = QtWidgets.QLabel("starting the optimization ...")
            self.status.setStyleSheet("font-size: 14px; font-weight: 600;")
            self.status.setWordWrap(True)
            columns = QtWidgets.QHBoxLayout()
            for title, widget in (("Optimization: relaxed from a flat sheet", self.left.interactor), ("Network prediction", self.right.interactor)):
                box = QtWidgets.QVBoxLayout()
                label = QtWidgets.QLabel(title)
                label.setStyleSheet("font-size: 15px; font-weight: 600;")
                box.addWidget(label)
                box.addWidget(widget, 1)
                columns.addLayout(box, 1)
            central = QtWidgets.QWidget()
            layout = QtWidgets.QVBoxLayout(central)
            layout.addLayout(columns, 1)
            layout.addWidget(self.status)
            self.setCentralWidget(central)
            self.worker = Worker()
            self.worker.progress.connect(self.on_progress)
            self.worker.finished_with.connect(self.on_finished)
            self.worker.start()

        def on_progress(self, step, steps, energy, positions):
            self.left_view.set_positions(positions)
            self.status.setText(f"curvature step {step} of {steps}   |   energy {energy:.4f}")

        def on_finished(self, relaxed):
            self.left_view.set_positions(relaxed)
            result = compare(shell, pattern, material.kappa, relaxed, predicted)
            (rs, rb), (ns, nb) = result["energies"]["relaxed"], result["energies"]["network"]
            self.status.setText(
                f"done   |   energy: optimization {rs + rb:.3f} (stretching {rs:.3f}, bending {rb:.3f}), "
                f"network {ns + nb:.3f} (stretching {ns:.3f}, bending {nb:.3f})   |   rms distance between the surfaces {result['rms']:.3f} (after the best rigid motion)"
            )

        def closeEvent(self, event):
            self.worker.wait()  # the relaxation cannot be interrupted: let it finish
            self.left.close()
            self.right.close()
            super().closeEvent(event)

    faulthandler.enable()
    sys.excepthook = lambda kind, value, trace: traceback.print_exception(kind, value, trace)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = Window()
    window.show()
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    app.exec()


if __name__ == "__main__":
    main()
