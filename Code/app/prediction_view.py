import numpy as np
import pyvista as pv

from neuralstitches.app.mesh import GridMesh
from neuralstitches.app.view import PYVISTA_KEYS, install_pole_guard


class PredictionView:
    """A second 3D view, below the one you edit: the surface the network predicts for the suggested pattern.

    It only shows the mesh (no editing) and uses the camera of the other view, so both always look at the sheet from
    the same side and can be compared. link_renders(other_plotter, plotter, camera) keeps the two drawn in step.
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
        install_pole_guard(camera)

    def set_positions(self, positions: np.ndarray) -> None:
        self.surface.points = positions
        self.stitches.points = positions
        self.plotter.render()


def link_renders(first, second, camera) -> None:
    """Two plotters that share a camera: whenever one has drawn with a changed camera, the other draws once as well, from either side.

    The draw happens after the render that changed the camera has finished, so the other view shows the final camera of
    that move and never one of the intermediate states (one mouse move changes the camera several times).
    """
    state = {"busy": False, "seen": camera.GetMTime()}

    def follower(other):
        def after_render(*_):
            if state["busy"] or camera.GetMTime() == state["seen"]:
                return
            state["busy"] = True
            try:
                state["seen"] = camera.GetMTime()
                if not getattr(other, "_closed", False):
                    other.render()
            finally:
                state["seen"] = camera.GetMTime()  # the other draw may adjust the clipping range of the camera
                state["busy"] = False

        return after_render

    first.render_window.AddObserver("EndEvent", follower(second))
    second.render_window.AddObserver("EndEvent", follower(first))
