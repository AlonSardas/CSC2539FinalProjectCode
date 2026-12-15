from pyvistaqt import QtInteractor
from qtpy import QtCore, QtGui, QtWidgets

import numpy as np

from neuralstitches.app.backprop import PatternUpdate
from neuralstitches.app.common import ABOVE, BELOW, STYLE, start_check_window
from neuralstitches.app.pattern_view import PatternView
from neuralstitches.app.prediction_view import PredictionView, link_renders
from neuralstitches.app.session import DeformSession
from neuralstitches.app.view import SurfaceView

HELP_HTML = """
<h3>Backward app: from your surface to a pattern</h3>
<table cellpadding="4">
<tr><td colspan="2"><b>Mouse</b></td></tr>
<tr><td>drag a vertex</td><td>move it; it stays a handle (orange). The blue anchors can be dragged too.</td></tr>
<tr><td>shift + drag</td><td>push / pull along the view direction</td></tr>
<tr><td>ctrl + click</td><td>add an anchor (blue, stays where it is); ctrl + click on it again removes it</td></tr>
<tr><td>right-click, or X / Delete</td><td>remove the handle near the cursor (a group goes whole)</td></tr>
<tr><td>drag the background</td><td>turn around z (left-right), tilt (up-down)</td></tr>
<tr><td>wheel / middle drag</td><td>zoom / pan</td></tr>
<tr><td colspan="2"><b>Groups</b></td></tr>
<tr><td>Group handles (key S), then drag a box</td><td>the handles inside the box (anchors too) become a group (green) that moves together; right-click one to break the group up</td></tr>
<tr><td colspan="2"><b>Buttons</b></td></tr>
<tr><td>Anchors (key L)</td><td>put back the 5 anchors per outer edge, or take them all away</td></tr>
<tr><td>Z only (key Z)</td><td>a drag moves the handle only up and down (z), never sideways; the pattern cannot make much sideways movement</td></tr>
<tr><td>Align (key A)</td><td>move the whole shape rigidly back into the frame of the rest sheet</td></tr>
<tr><td>Reset view (key V)</td><td>the starting camera</td></tr>
<tr><td>Reset shape (key R)</td><td>the flat sheet with the default anchors</td></tr>
<tr><td>Save state (ctrl + S)</td><td>write the start and suggested patterns, your surface, the handles, the network's surface and the camera to an .npz (for figures)</td></tr>
<tr><td>Check with optimization (key C)</td><td>opens a new window that relaxes the shell energy from a flat sheet for the suggested pattern (soft values, as shown) and shows it next to the network's prediction; it takes a while</td></tr>
<tr><td>Bending slider</td><td>0 is plain ARAP (creases are free); higher is smoother and stiffer</td></tr>
</table>
"""


class BackwardWindow(QtWidgets.QMainWindow):
    """The Qt window of the backward app: the 3D view in the middle, the buttons and the bending slider in a toolbar at the top right."""

    def __init__(self, session: DeformSession, pattern: np.ndarray, stitch_size: tuple[float, float] = (1.4, 1.2), update: PatternUpdate | None = None, check_options: list[str] | None = None):
        super().__init__()
        self.check_options = check_options or []  # passed on to check_app (which network, which stitch size)
        self.setWindowTitle("Backward app: deform the surface, get the pattern")
        self.resize(1495, 1035)
        self.setStyleSheet(STYLE)
        self.plotter = QtInteractor(self)
        self.pattern = np.asarray(pattern, dtype=float)
        self.update = update
        self.gradient_view = None
        self.prediction_view = None
        self.session = session
        self.view = SurfaceView(session, self.plotter)
        self.view.changed.append(self._sync)
        if update is None:  # no network, so nothing to send backwards: just the 3D view
            self.setCentralWidget(self.plotter.interactor)
        else:
            # on the left: the pattern that gives the surface the user made (to first order)
            left = QtWidgets.QWidget()
            left_layout = QtWidgets.QVBoxLayout(left)
            title = QtWidgets.QLabel("Suggested pattern")
            title.setStyleSheet("font-size: 15px; font-weight: 600;")
            left_layout.addWidget(title)
            self.gradient_view = PatternView(self.pattern, stitch_size)  # the pattern's colours, fixed from -1 to +1
            self.gradient_view.outside_colors = (ABOVE, BELOW)
            left_layout.addWidget(self.gradient_view, 1)
            self.range_label = QtWidgets.QLabel()
            self.range_label.setStyleSheet("font-size: 14px; font-weight: 600;")
            self.range_label.setWordWrap(True)
            left_layout.addWidget(self.range_label)
            # on the right: the surface you edit (top) and what the network predicts for the suggested pattern (bottom)
            self.bottom_plotter = QtInteractor(self)
            self.prediction_view = PredictionView(self.bottom_plotter, session.mesh, update.prediction, self.plotter.renderer.camera)
            link_renders(self.plotter, self.bottom_plotter, self.plotter.renderer.camera)
            top_box, bottom_box = QtWidgets.QWidget(), QtWidgets.QWidget()
            top_layout, bottom_layout = QtWidgets.QVBoxLayout(top_box), QtWidgets.QVBoxLayout(bottom_box)
            top_label = QtWidgets.QLabel("Your surface  (edited by hand)")
            top_label.setStyleSheet("font-size: 15px; font-weight: 600;")
            self.prediction_label = QtWidgets.QLabel()
            self.prediction_label.setStyleSheet("font-size: 14px; font-weight: 600;")
            self.prediction_label.setWordWrap(True)
            top_layout.addWidget(top_label)
            top_layout.addWidget(self.plotter.interactor, 1)
            bottom_layout.addWidget(self.prediction_label)
            bottom_layout.addWidget(self.bottom_plotter.interactor, 1)
            right = QtWidgets.QSplitter(QtCore.Qt.Vertical)
            right.addWidget(top_box)
            right.addWidget(bottom_box)
            right.setSizes([450, 450])  # the two 3D views get the same size
            right.setStretchFactor(0, 1)
            right.setStretchFactor(1, 1)
            splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
            splitter.addWidget(left)
            splitter.addWidget(right)
            splitter.setSizes([430, 870])
            splitter.setStretchFactor(1, 1)
            self.setCentralWidget(splitter)
            update.listeners.append(self._show_update)
            self._show_update(update)

        self.help_dialog = QtWidgets.QDialog(self)
        self.help_dialog.setWindowTitle("Help")
        layout = QtWidgets.QVBoxLayout(self.help_dialog)
        text = QtWidgets.QTextBrowser()
        text.setHtml(HELP_HTML)
        layout.addWidget(text)
        self.help_dialog.resize(640, 520)

        self.actions = {}
        bar = QtWidgets.QToolBar("tools")
        bar.setMovable(False)
        bar.setToolButtonStyle(QtCore.Qt.ToolButtonTextOnly)
        self.addToolBar(QtCore.Qt.TopToolBarArea, bar)
        left_spacer = QtWidgets.QWidget()
        left_spacer.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred)
        bar.addWidget(left_spacer)  # with the spacer after the slider: everything in between is centered
        for name, label, shortcut, checkable, callback in (
            ("group", "Group handles", "S", True, self.view.toggle_select_mode),
            ("anchors", "Anchors", "L", True, self.view.toggle_anchors),
            ("zonly", "Z only", "Z", True, self.view.toggle_z_only),
            ("align", "Align", "A", False, self.view.align),
            ("view", "Reset view", "V", False, self.view.reset_camera),
            ("reset", "Reset shape", "R", False, self.view.reset),
            ("check", "Check with optimization", "C", False, self._check_with_optimization),
            ("save", "Save state", "Ctrl+S", False, self._save_state),
            ("help", "Help", "H", True, self._toggle_help),
        ):
            action = QtWidgets.QAction(label, self)
            action.setShortcut(QtGui.QKeySequence(shortcut))
            action.setToolTip(f"{label}  ({shortcut})")
            action.setCheckable(checkable)
            action.triggered.connect(lambda _checked=False, f=callback: f())
            bar.addAction(action)
            self.actions[name] = action
        remove = QtWidgets.QAction("Remove handle", self)  # no button: X or Delete removes the handle near the cursor
        remove.setShortcuts([QtGui.QKeySequence("X"), QtGui.QKeySequence("Delete")])
        remove.triggered.connect(lambda _checked=False: self.view.remove_handle_under_cursor())
        self.addAction(remove)
        self.actions["remove"] = remove
        self.help_dialog.finished.connect(lambda _result: self.actions["help"].setChecked(False))

        bar.addSeparator()
        bar.addWidget(QtWidgets.QLabel("Bending"))
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.setRange(0, 200)  # tenths: 0 to 20
        self.slider.setFixedWidth(180)
        self.slider.setValue(round(10 * session.arap.bending))
        self.slider_label = QtWidgets.QLabel(f"{session.arap.bending:.1f}")
        self.slider_label.setMinimumWidth(32)
        self.slider.valueChanged.connect(self._bending_changed)
        bar.addWidget(self.slider)
        bar.addWidget(self.slider_label)
        right_spacer = QtWidgets.QWidget()
        right_spacer.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred)
        bar.addWidget(right_spacer)
        self._sync()

    def _save_state(self) -> None:
        """Write what is on screen to an .npz chosen in a dialog, for making figures later. Positions are (vertices, 3);
        the handles are parallel arrays (group -1: none); patterns are (Ny, Nx), row 0 at the bottom."""
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save state", "backward_state.npz", "NumPy archive (*.npz)")
        if not path:
            return
        path = path if path.endswith(".npz") else path + ".npz"
        session, mesh = self.session, self.session.mesh
        vertices = sorted(session.handles)
        camera = self.plotter.camera
        state = dict(
            surface=session.positions, rest=mesh.vertices, faces=mesh.faces, stitch_lines=mesh.stitch_lines, parameters=mesh.parameters,
            handle_vertices=np.array(vertices, dtype=int), handle_targets=np.array([session.handles[v].target for v in vertices]).reshape(-1, 3),
            handle_pinned=np.array([session.handles[v].pinned for v in vertices], dtype=bool),
            handle_group=np.array([-1 if session.handles[v].group is None else session.handles[v].group for v in vertices], dtype=int),
            bending=session.arap.bending, camera_position=np.array(camera.position), camera_focal_point=np.array(camera.focal_point),
            camera_up=np.array(camera.up), camera_parallel=camera.parallel_projection, options=np.array(self.check_options),
        )
        if self.update is not None:
            fit = self.update.fit
            state.update(start_pattern=self.update.start, suggested_pattern=self.update.suggested, network_surface=self.update.prediction,
                         regularization=self.update.regularization, fit=np.nan if fit is None else fit)
        np.savez(path, **state)
        self.statusBar().showMessage(f"saved the state to {path}")

    def _show_update(self, update: PatternUpdate) -> None:
        """Colour the heatmap with the suggested pattern: the start pattern plus the summed changes (blue: purl, red: knit)."""
        suggested = update.suggested
        outside = np.abs(suggested) > 1.0 + 1e-9  # a pattern value must stay within -1 ... +1
        self.gradient_view.set_pattern(suggested, marks=outside)
        fit = update.fit
        explained = "" if fit is None else f"\nthe pattern can reproduce {100 * fit:.0f}% of your deformation (to first order)"
        if outside.any():
            self.range_label.setText(f"\u2717  {int(outside.sum())} of {outside.size} stitches are outside -1 ... +1 (marked X; orange: above +1, purple: below -1){explained}")
            self.range_label.setStyleSheet("font-size: 14px; font-weight: 600; color: #c0392b;")
        else:
            self.range_label.setText(f"\u2713  all the stitch values are within -1 ... +1{explained}")
            self.range_label.setStyleSheet("font-size: 14px; font-weight: 600; color: #1e8449;")
        actual = update.actual_fit
        if actual is not None:
            distance = float(np.sqrt(((update.prediction - self.view.session.positions) ** 2).sum(1).mean()))
            self.prediction_label.setText(
                f"Network prediction for the suggested pattern   |   reproduces {100 * actual:.0f}% of your deformation "
                f"(the linear estimate said {100 * fit:.0f}%)   |   rms distance to your surface {distance:.3f}"
            )
        else:
            self.prediction_label.setText("Network prediction for the suggested pattern   |   the same as your surface until you change something")
        self.prediction_view.set_positions(update.prediction)

    def _check_with_optimization(self) -> None:
        """Relax the shell energy from a flat sheet for the suggested pattern, in a window of its own (it takes a while)."""
        if self.gradient_view is None:
            self.statusBar().showMessage("no network: there is no suggested pattern to check")
            return
        path = start_check_window(self.update.suggested, self.check_options)
        self.statusBar().showMessage(f"started the optimization for the suggested pattern in a new window ({path})")

    def _toggle_help(self) -> None:
        self.help_dialog.setVisible(self.actions["help"].isChecked())

    def _bending_changed(self, value: int) -> None:
        self.slider_label.setText(f"{value / 10:.1f}")
        self.view.set_bending(value / 10)

    def _sync(self) -> None:
        """Bring the buttons that are switches and the status line up to date with the session."""
        for name, state in (("anchors", self.view.session.has_anchors), ("group", self.view.select_mode), ("zonly", self.view.z_only)):
            self.actions[name].blockSignals(True)
            self.actions[name].setChecked(state)
            self.actions[name].blockSignals(False)
        handles = self.view.session.handles
        pinned = sum(h.pinned for h in handles.values())
        mode = "GROUP HANDLES: drag a box around the handles to group.   " if self.view.select_mode else ""
        self.statusBar().showMessage(f"{mode}{self.view.notice}   handles: {len(handles) - pinned}    anchors / pins: {pinned}".strip())

    def closeEvent(self, event) -> None:
        self.plotter.close()
        if self.prediction_view is not None:
            self.bottom_plotter.close()
        super().closeEvent(event)
