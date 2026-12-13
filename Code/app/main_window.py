from pyvistaqt import QtInteractor
from qtpy import QtCore, QtGui, QtWidgets

from neuralstitches.app.session import DeformSession
from neuralstitches.app.view import SurfaceView

STYLE = """
QToolBar { spacing: 8px; padding: 8px; background: #f3f6fa; border-bottom: 1px solid #d5dde8; }
QToolButton { padding: 5px 11px; border: 1px solid #1b2a41; border-radius: 7px; background: #ffffff; color: #1b2a41; font-weight: 600; }
QToolButton:hover { background: #e3ebf5; }
QToolButton:pressed, QToolButton:checked { background: #1b2a41; color: #ffffff; }
QLabel { color: #1b2a41; font-weight: 600; }
QSlider::groove:horizontal { height: 6px; background: #c9d3e0; border-radius: 3px; }
QSlider::sub-page:horizontal { background: #1b2a41; border-radius: 3px; }
QSlider::handle:horizontal { background: #1b2a41; width: 16px; margin: -6px 0; border-radius: 8px; }
QStatusBar { background: #f3f6fa; color: #1b2a41; }
"""

HELP_HTML = """
<h3>Deformation app</h3>
<table cellpadding="4">
<tr><td colspan="2"><b>Mouse</b></td></tr>
<tr><td>drag a vertex</td><td>move it; it stays a handle (orange). The blue anchors can be dragged too.</td></tr>
<tr><td>shift + drag</td><td>push / pull along the view direction</td></tr>
<tr><td>ctrl + click</td><td>add an anchor (blue, stays where it is); ctrl + click on it again removes it</td></tr>
<tr><td>right-click, or X / Delete</td><td>remove the handle near the cursor (a group goes whole)</td></tr>
<tr><td>drag the background</td><td>turn around z (left-right), tilt (up-down)</td></tr>
<tr><td>wheel / middle drag</td><td>zoom / pan</td></tr>
<tr><td colspan="2"><b>Groups</b></td></tr>
<tr><td>Group box (key S), then drag</td><td>the vertices inside the box become a group (green) that moves together</td></tr>
<tr><td colspan="2"><b>Buttons</b></td></tr>
<tr><td>Anchors (key L)</td><td>put back the 5 anchors per outer edge, or take them all away</td></tr>
<tr><td>Align (key A)</td><td>move the whole shape rigidly back into the frame of the rest sheet</td></tr>
<tr><td>Reset view (key V)</td><td>the starting camera</td></tr>
<tr><td>Reset shape (key R)</td><td>the flat sheet with the default anchors</td></tr>
<tr><td>Clear handles (key C)</td><td>remove the orange handles (the anchors stay)</td></tr>
<tr><td>Bending slider</td><td>0 is plain ARAP (creases are free); higher is smoother and stiffer</td></tr>
</table>
"""


class MainWindow(QtWidgets.QMainWindow):
    """The Qt window of the deformation app: the 3D view in the middle, the buttons and the bending slider in a toolbar at the top right."""

    def __init__(self, session: DeformSession):
        super().__init__()
        self.setWindowTitle("Deformation app")
        self.resize(1300, 900)
        self.setStyleSheet(STYLE)
        self.plotter = QtInteractor(self)
        self.setCentralWidget(self.plotter.interactor)
        self.view = SurfaceView(session, self.plotter)
        self.view.changed.append(self._sync)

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
        spacer = QtWidgets.QWidget()
        spacer.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred)
        bar.addWidget(spacer)  # everything after it sits at the right
        for name, label, shortcut, checkable, callback in (
            ("group", "Group box", "S", True, self.view.toggle_select_mode),
            ("anchors", "Anchors", "L", True, self.view.toggle_anchors),
            ("align", "Align", "A", False, self.view.align),
            ("view", "Reset view", "V", False, self.view.reset_camera),
            ("reset", "Reset shape", "R", False, self.view.reset),
            ("clear", "Clear handles", "C", False, self.view.clear_handles),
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
        self._sync()

    def _toggle_help(self) -> None:
        self.help_dialog.setVisible(self.actions["help"].isChecked())

    def _bending_changed(self, value: int) -> None:
        self.slider_label.setText(f"{value / 10:.1f}")
        self.view.set_bending(value / 10)

    def _sync(self) -> None:
        """Bring the buttons that are switches and the status line up to date with the session."""
        for name, state in (("anchors", self.view.session.has_anchors), ("group", self.view.select_mode)):
            self.actions[name].blockSignals(True)
            self.actions[name].setChecked(state)
            self.actions[name].blockSignals(False)
        handles = self.view.session.handles
        pinned = sum(h.pinned for h in handles.values())
        mode = "GROUP BOX: drag a box around the vertices.   " if self.view.select_mode else ""
        self.statusBar().showMessage(f"{mode}handles: {len(handles) - pinned}    anchors / pins: {pinned}")

    def closeEvent(self, event) -> None:
        self.plotter.close()
        super().closeEvent(event)
