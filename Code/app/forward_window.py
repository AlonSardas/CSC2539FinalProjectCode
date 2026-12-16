from pyvistaqt import QtInteractor
from qtpy import QtCore, QtGui, QtWidgets

import numpy as np

from neuralstitches.app.common import ABOVE, BELOW, STYLE, start_check_window
from neuralstitches.app.mesh import GridMesh
from neuralstitches.app.network_surface import predicted_positions
from neuralstitches.app.pattern_view import PatternView
from neuralstitches.app.prediction_view import PredictionView

TRAINED_RANGE = 1.0  # the network was trained on stitch values from -1 to +1
VALUE_RANGE = 10.0  # the largest value the paint box accepts


class ForwardWindow(QtWidgets.QMainWindow):
    """Pattern to surface: paint the stitch pattern on the left, the network's surface for it is on the right.

    Paint with knit (+1), purl (-1) or any value k: click or drag over the cells. In flip mode a click turns a knit cell
    (any value > 0) into purl (-1) and any other cell into knit (+1); a drag flips each cell it passes once. The toolbar can send the pattern to the
    optimization check, which relaxes the thin shell from a flat sheet in a window of its own, and save the pattern as .npy.
    """

    def __init__(self, model, mesh: GridMesh, stitches: tuple[int, int], stitch_size: tuple[float, float], check_options: list[str]):
        super().__init__()
        self.setWindowTitle("Forward app: draw the pattern, get the surface")
        self.resize(1400, 800)
        self.setStyleSheet(STYLE)
        self.model, self.mesh, self.check_options = model, mesh, check_options
        self.pattern = np.zeros((stitches[1], stitches[0]))  # the starting pattern is flat
        self.flipped = set()  # the cells flipped since the left button went down

        # left: what to paint with, and the pattern
        left = QtWidgets.QWidget()
        left_layout = QtWidgets.QVBoxLayout(left)
        title = QtWidgets.QLabel("Stitch pattern  (click or drag to paint, or to flip in flip mode)")
        title.setStyleSheet("font-size: 15px; font-weight: 600;")
        left_layout.addWidget(title)
        self.modes = {}
        group = QtWidgets.QButtonGroup(self)
        row = QtWidgets.QHBoxLayout()
        for name, label in (("knit", "Knit  (+1)"), ("purl", "Purl  (-1)"), ("value", "Value k"), ("flip", "Flip  knit/purl")):
            button = QtWidgets.QRadioButton(label)
            group.addButton(button)
            self.modes[name] = button
            row.addWidget(button)
        self.modes["knit"].setChecked(True)
        self.value_box = QtWidgets.QDoubleSpinBox()
        self.value_box.setRange(-VALUE_RANGE, VALUE_RANGE)
        self.value_box.setSingleStep(0.1)
        self.value_box.setDecimals(2)
        self.value_box.setValue(0.5)
        self.value_box.valueChanged.connect(lambda _v: self.modes["value"].setChecked(True))
        row.insertWidget(3, self.value_box)  # next to its button, before Flip
        row.addStretch(1)
        left_layout.addLayout(row)
        self.heatmap = PatternView(self.pattern, stitch_size)
        self.heatmap.outside_colors = (ABOVE, BELOW)
        self.heatmap.paintable = True
        self.heatmap.cell_picked.connect(self.paint)
        self.heatmap.stroke_started.connect(self.flipped.clear)
        left_layout.addWidget(self.heatmap, 1)
        self.range_label = QtWidgets.QLabel()
        self.range_label.setWordWrap(True)
        left_layout.addWidget(self.range_label)

        # right: the network's surface for the pattern
        self.plotter = QtInteractor(self)
        self.view = PredictionView(self.plotter, mesh, predicted_positions(model, mesh.parameters, self.pattern), self.plotter.renderer.camera)
        right = QtWidgets.QWidget()
        right_layout = QtWidgets.QVBoxLayout(right)
        right_title = QtWidgets.QLabel("Network output")
        right_title.setStyleSheet("font-size: 15px; font-weight: 600;")
        right_layout.addWidget(right_title)
        right_layout.addWidget(self.plotter.interactor, 1)
        splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setSizes([560, 840])
        self.setCentralWidget(splitter)

        bar = QtWidgets.QToolBar("tools")
        bar.setMovable(False)
        bar.setToolButtonStyle(QtCore.Qt.ToolButtonTextOnly)
        self.addToolBar(QtCore.Qt.TopToolBarArea, bar)
        spacers = [QtWidgets.QWidget(), QtWidgets.QWidget()]
        for spacer in spacers:
            spacer.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred)
        bar.addWidget(spacers[0])  # a spacer on each side: the buttons are centered
        self.actions = {}
        for name, label, shortcut, callback in (
            ("clear", "Clear (flat)", "Delete", self.clear),
            ("fill", "Fill all", "F", self.fill),
            ("view", "Reset view", "V", lambda: self.plotter.reset_camera()),
            ("check", "Check with optimization", "C", self.check_with_optimization),
            ("save", "Save pattern", "S", self.save_pattern),
        ):
            action = QtWidgets.QAction(label, self)
            action.setShortcut(QtGui.QKeySequence(shortcut))
            action.setToolTip(f"{label}  ({shortcut})")
            action.triggered.connect(lambda _checked=False, f=callback: f())
            bar.addAction(action)
            self.actions[name] = action
        bar.addWidget(spacers[1])
        for key, mode in (("K", "knit"), ("P", "purl"), ("N", "value"), ("T", "flip")):  # keys that switch what is painted
            action = QtWidgets.QAction(self)
            action.setShortcut(QtGui.QKeySequence(key))
            action.triggered.connect(lambda _checked=False, m=mode: self.modes[m].setChecked(True))
            self.addAction(action)
        self._show()

    def paint_value(self) -> float:
        """The value the paint brush puts in a cell."""
        if self.modes["knit"].isChecked():
            return 1.0
        if self.modes["purl"].isChecked():
            return -1.0
        return float(self.value_box.value())

    def paint(self, row: int, column: int) -> None:
        if self.modes["flip"].isChecked():
            if (row, column) not in self.flipped:
                self.flipped.add((row, column))
                self.pattern[row, column] = -1.0 if self.pattern[row, column] > 0 else 1.0
                self._show()
            return
        value = self.paint_value()
        if self.pattern[row, column] != value:
            self.pattern[row, column] = value
            self._show()

    def clear(self) -> None:
        self.pattern[:] = 0.0
        self._show()

    def fill(self) -> None:
        """Fill every cell with the paint value; in flip mode, flip every cell."""
        if self.modes["flip"].isChecked():
            self.pattern[:] = np.where(self.pattern > 0, -1.0, 1.0)
        else:
            self.pattern[:] = self.paint_value()
        self._show()

    def check_with_optimization(self) -> None:
        path = start_check_window(self.pattern, self.check_options)
        self.statusBar().showMessage(f"started the optimization for this pattern in a new window ({path})")

    def save_pattern(self) -> None:
        """Write the pattern to an .npy file chosen in a dialog: an (Ny, Nx) array, row 0 at the bottom, as check_app and the report figures read it."""
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save pattern", "pattern.npy", "NumPy array (*.npy)")
        if path:
            path = path if path.endswith(".npy") else path + ".npy"
            np.save(path, self.pattern)
            self.statusBar().showMessage(f"saved the pattern to {path}")

    def _show(self) -> None:
        """Redraw the heatmap and ask the network for the surface of the current pattern."""
        outside = np.abs(self.pattern) > TRAINED_RANGE + 1e-9
        self.heatmap.set_pattern(self.pattern, marks=outside)
        if outside.any():
            self.range_label.setText(f"{int(outside.sum())} stitches are outside -1 ... +1 (marked X): the network was trained on values from -1 to +1, so its output there is an extrapolation")
            self.range_label.setStyleSheet("color: #c0392b;")
        else:
            self.range_label.setText("all the stitch values are within -1 ... +1, the range the network was trained on")
            self.range_label.setStyleSheet("color: #1e8449;")
        self.view.set_positions(predicted_positions(self.model, self.mesh.parameters, self.pattern))

    def closeEvent(self, event) -> None:
        self.plotter.close()
        super().closeEvent(event)
