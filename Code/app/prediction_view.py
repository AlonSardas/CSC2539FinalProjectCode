import numpy as np
import pyvista as pv
from qtpy import QtCore

from neuralstitches.app.mesh import GridMesh
from neuralstitches.app.view import PYVISTA_KEYS


class PredictionView:
    """A second 3D view, below the one you edit: the surface the network predicts for the suggested pattern.

    It only shows the mesh (no editing) and uses the camera of the other view, so both always look at the sheet from
    the same side and can be compared.
    """

    def __init__(self, plotter, mesh: GridMesh, positions: np.ndarray, camera):
        self.plotter = plotter
        plotter.set_background("white")
        self.surface = pv.PolyData.from_regular_faces(np.array(positions, dtype=float), mesh.faces)
        plotter.add_mesh(self.surface, color="#c4e2bf", show_edges=True, edge_color="#8aa586", line_width=0.5, name="prediction")
        lines = np.column_stack([np.full(len(mesh.stitch_lines), 2), mesh.stitch_lines]).ravel()
        self.stitches = pv.PolyData(np.array(positions, dtype=float), lines=lines)
        plotter.add_mesh(self.stitches, color="#1b2a41", line_width=3, pickable=False, name="stitches")
        plotter.show_axes()
        plotter.enable_terrain_style(mouse_wheel_zooms=True)
        for key in PYVISTA_KEYS:
            plotter.clear_events_for_key(key)
        plotter.renderer.camera = camera  # the same camera object as the other view
        self._rendering = False
        self._pending = False
        camera.AddObserver("ModifiedEvent", self._camera_changed)  # turning the other view turns this one too

    def _camera_changed(self, *_) -> None:
        """One turn of the camera changes it several times: draw once, after the event that changed it, not after every change."""
        if self._rendering or self._pending:  # a render that itself changes the camera must not start another one
            return
        self._pending = True
        QtCore.QTimer.singleShot(0, self._render)

    def _render(self) -> None:
        self._pending = False
        if getattr(self.plotter, "_closed", False):
            return
        self._rendering = True
        try:
            self.plotter.render()
        finally:
            self._rendering = False

    def set_positions(self, positions: np.ndarray) -> None:
        self.surface.points = positions
        self.stitches.points = positions
        self.plotter.render()
