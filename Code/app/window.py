import math

import numpy as np
import pyvista as pv
import vtk

from neuralstitches.app.session import DeformSession

HELP = (
    "drag: move a vertex     shift+drag: push/pull     ctrl+click: pin / unpin     right-click or X near a handle: remove it\n"
    "S then drag a box: group the vertices inside (they move together)     R: reset the shape     C: clear handles     V: reset the view\n"
    "drag on the background: turn around z / tilt     wheel: zoom     middle-drag: pan"
)
HANDLE_RADIUS_PIXELS = 22
COLORS = {"moving": (255, 140, 0), "group": (0, 170, 120), "pinned": (30, 80, 220)}


class DeformWindow:
    """The window of the deformation app: draws a DeformSession and turns the mouse into its operations.

    The mouse handlers sit on the interactor style: VTK calls them instead of its own, and they pass the event on to
    the camera controls whenever it is not meant for a handle (a click on the background, for example).
    """

    def __init__(self, session: DeformSession, off_screen: bool = False):
        self.session = session
        self.select_mode = False
        self._dragging: int | None = None
        self._drag_origin: dict | None = None
        self._box: tuple[float, float] | None = None
        self.plotter = pv.Plotter(off_screen=off_screen, window_size=(1200, 900))
        self.plotter.set_background("white")
        positions = session.positions

        self.surface = pv.PolyData.from_regular_faces(positions.copy(), session.mesh.faces)
        self.surface_actor = self.plotter.add_mesh(self.surface, color="#b9c9de", show_edges=True, edge_color="#8d9bb0", line_width=0.5, name="surface")
        lines = np.column_stack([np.full(len(session.mesh.stitch_lines), 2), session.mesh.stitch_lines]).ravel()
        self.stitches = pv.PolyData(positions.copy(), lines=lines)
        self.plotter.add_mesh(self.stitches, color="#1b2a41", line_width=3, pickable=False, name="stitches")
        edge = float(np.linalg.norm(positions[session.mesh.faces[0, 0]] - positions[session.mesh.faces[0, 1]]))
        self._sphere = pv.Sphere(radius=0.6 * edge, theta_resolution=16, phi_resolution=16)
        self.handles = pv.PolyData(np.zeros((1, 3)))
        self.handles["rgb"] = np.array([COLORS["moving"]], dtype=np.uint8)
        self.handle_actor = self.plotter.add_mesh(self._glyphs(), scalars="rgb", rgb=True, pickable=False, smooth_shading=True, name="handles")
        self.handle_actor.SetVisibility(False)
        self.plotter.add_text(HELP, position="upper_left", font_size=8, color="#333333", name="help")
        self.status = self.plotter.add_text("", position="lower_left", font_size=9, color="#333333", name="status")
        self.plotter.show_axes()
        self.plotter.enable_terrain_style(mouse_wheel_zooms=True)  # left-right turns around the vertical z axis, up-down tilts; no roll
        self._box_actor = self._make_box_actor()
        self.plotter.add_actor(self._box_actor, name="box", reset_camera=False, pickable=False)
        self.reset_camera()

        self.interactor = self.plotter.iren.interactor
        self.style = self.interactor.GetInteractorStyle()
        if self.style is None:
            self.style = vtk.vtkInteractorStyleTrackballCamera()
            self.interactor.SetInteractorStyle(self.style)
        for event, handler in (
            ("LeftButtonPressEvent", self._left_press), ("LeftButtonReleaseEvent", self._left_release),
            ("RightButtonPressEvent", self._right_press), ("MouseMoveEvent", self._mouse_move),
        ):
            self.style.AddObserver(event, handler)
        self.plotter.add_key_event("r", self.reset)
        self.plotter.add_key_event("c", self.clear_handles)
        self.plotter.add_key_event("s", self.toggle_select_mode)
        self.plotter.add_key_event("v", self.reset_camera)
        self.plotter.add_key_event("x", self.remove_handle_under_cursor)
        self.plotter.add_key_event("Delete", self.remove_handle_under_cursor)
        self._view_button = self.plotter.add_checkbox_button_widget(self._reset_view_button, value=False, position=(15, 15), size=34, border_size=3, color_on="#1b2a41", color_off="#c9d3e0")
        self.plotter.add_text("reset view", position=(58, 24), font_size=10, color="#333333", name="view button text")
        self._bending_slider = self.plotter.add_slider_widget(
            lambda value: (self.session.set_bending(float(value)), self.refresh()), (0.0, 20.0), value=self.session.arap.bending,
            title="bending stiffness", pointa=(0.62, 0.07), pointb=(0.97, 0.07), fmt="%.1f", title_height=0.02, style="modern",
        )
        self.refresh()

    # ---- operations ----
    def reset(self) -> None:
        self.session.reset()
        self.refresh()

    def clear_handles(self) -> None:
        self.session.clear_handles()
        self.refresh()

    def toggle_select_mode(self) -> None:
        self.select_mode = not self.select_mode
        self.refresh()

    def _reset_view_button(self, _state) -> None:
        self.reset_camera()
        self._view_button.GetRepresentation().SetState(0)  # a button, not a switch: it springs back

    def _glyphs(self) -> pv.PolyData:
        """The handle markers: a sphere at every handle (3D, so the surface cannot hide them)."""
        return self.handles.glyph(geom=self._sphere, scale=False, orient=False)

    def remove_handle_under_cursor(self) -> None:
        x, y = self.interactor.GetEventPosition()
        vertex = self._nearest_handle(x, y)
        if vertex is not None:
            self.session.remove(vertex)
            self.refresh()

    def reset_camera(self) -> None:
        lo, hi = self.session.mesh.vertices.min(0), self.session.mesh.vertices.max(0)
        center, size = (lo + hi) / 2, float(np.linalg.norm(hi - lo))
        self.plotter.camera_position = [tuple(center + size * np.array([0.0, -0.9, 0.8])), tuple(center), (0, 0, 1)]

    def refresh(self) -> None:
        """Redraw from the session."""
        positions = self.session.positions
        self.surface.points = positions
        self.stitches.points = positions
        handles = self.session.handles
        if handles:
            vertices = sorted(handles)
            kinds = ["pinned" if handles[v].pinned else "group" if handles[v].group is not None else "moving" for v in vertices]
            self.handles.points = positions[vertices]
            self.handles["rgb"] = np.array([COLORS[k] for k in kinds], dtype=np.uint8)
            self.handle_actor.GetMapper().SetInputData(self._glyphs())
        self.handle_actor.SetVisibility(bool(handles))
        mode = "SELECT: drag a box around the vertices to group   " if self.select_mode else ""
        self.status.SetText(2, f"{mode}handles: {len(handles)}   (pinned: {sum(h.pinned for h in handles.values())})")
        self.plotter.render()

    def show(self, screenshot: str | None = None) -> None:
        self.plotter.show(screenshot=screenshot)

    # ---- picking and coordinates ----
    def _pick_vertex(self, x: float, y: float) -> int | None:
        picker = vtk.vtkCellPicker()
        picker.SetTolerance(0.0005)
        picker.AddPickList(self.surface_actor)
        picker.PickFromListOn()
        if not picker.Pick(x, y, 0, self.plotter.renderer) or picker.GetCellId() < 0:
            return None
        corners = self.session.mesh.faces[picker.GetCellId()]
        distances = np.linalg.norm(self.session.positions[corners] - np.array(picker.GetPickPosition()), axis=1)
        return int(corners[np.argmin(distances)])

    def _nearest_handle(self, x: float, y: float) -> int | None:
        """The handle whose marker is within a few pixels of the display point (x, y), if any."""
        vertices = sorted(self.session.handles)
        if not vertices:
            return None
        screen = np.array([self._world_to_display(self.session.positions[v])[:2] for v in vertices])
        distance = np.linalg.norm(screen - np.array([x, y]), axis=1)
        nearest = int(np.argmin(distance))
        return vertices[nearest] if distance[nearest] <= HANDLE_RADIUS_PIXELS else None

    def _display_to_world(self, x: float, y: float, depth: float) -> np.ndarray:
        renderer = self.plotter.renderer
        renderer.SetDisplayPoint(x, y, depth)
        renderer.DisplayToWorld()
        point = renderer.GetWorldPoint()
        return np.array(point[:3]) / point[3]

    def _world_to_display(self, point) -> np.ndarray:
        renderer = self.plotter.renderer
        renderer.SetWorldPoint(*point, 1.0)
        renderer.WorldToDisplay()
        return np.array(renderer.GetDisplayPoint())

    def _vertices_in_box(self, corner_a, corner_b) -> list[int]:
        """The vertices whose screen position lies inside the rectangle spanned by two display points."""
        renderer, size = self.plotter.renderer, self.plotter.render_window.GetSize()
        matrix = renderer.GetActiveCamera().GetCompositeProjectionTransformMatrix(size[0] / size[1], -1, 1)
        matrix = np.array([[matrix.GetElement(i, j) for j in range(4)] for i in range(4)])
        homogeneous = np.c_[self.session.positions, np.ones(len(self.session.positions))] @ matrix.T
        ndc = homogeneous[:, :2] / homogeneous[:, 3:4]
        screen = (ndc + 1) / 2 * np.array(size, dtype=float)
        low, high = np.minimum(corner_a, corner_b), np.maximum(corner_a, corner_b)
        return [int(i) for i in np.flatnonzero(((screen >= low) & (screen <= high)).all(axis=1) & (homogeneous[:, 3] > 0))]

    # ---- the rubber band ----
    def _make_box_actor(self):
        self._box_points = vtk.vtkPoints()
        self._box_points.SetNumberOfPoints(5)
        for i in range(5):
            self._box_points.SetPoint(i, 0, 0, 0)
        cells = vtk.vtkCellArray()
        cells.InsertNextCell(5, [0, 1, 2, 3, 0])
        poly = vtk.vtkPolyData()
        poly.SetPoints(self._box_points)
        poly.SetLines(cells)
        mapper = vtk.vtkPolyDataMapper2D()
        mapper.SetInputData(poly)
        actor = vtk.vtkActor2D()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(0.9, 0.2, 0.1)
        actor.GetProperty().SetLineWidth(2)
        actor.SetVisibility(False)
        return actor

    def _set_box(self, a, b) -> None:
        corners = [(a[0], a[1]), (b[0], a[1]), (b[0], b[1]), (a[0], b[1]), (a[0], a[1])]
        for i, (x, y) in enumerate(corners):
            self._box_points.SetPoint(i, x, y, 0)
        self._box_points.Modified()

    # ---- mouse ----
    def _left_press(self, _style, _event) -> None:
        interactor = self.interactor
        x, y = interactor.GetEventPosition()
        if self.select_mode:
            self._box = (x, y)
            self._set_box(self._box, self._box)
            self._box_actor.SetVisibility(True)
            return
        vertex = self._nearest_handle(x, y)
        if vertex is None:
            vertex = self._pick_vertex(x, y)
        if vertex is None:
            self.style.OnLeftButtonDown()  # the background: turn the camera
        elif interactor.GetControlKey():
            self.session.toggle_pin(vertex)
            self.refresh()
        elif self.session.begin_drag(vertex):
            position = self.session.positions[vertex].copy()
            self._dragging = vertex
            self._drag_origin = {"display": (x, y), "position": position, "depth": self._world_to_display(position)[2]}
            self.refresh()

    def _mouse_move(self, _style, _event) -> None:
        interactor = self.interactor
        x, y = interactor.GetEventPosition()
        if self._box is not None:
            self._set_box(self._box, (x, y))
            self.plotter.render()
        elif self._dragging is not None:
            origin = self._drag_origin
            if interactor.GetShiftKey():  # push or pull along the view direction
                camera = self.plotter.renderer.GetActiveCamera()
                forward = np.array(camera.GetDirectionOfProjection())
                per_pixel = 2 * camera.GetDistance() * math.tan(math.radians(camera.GetViewAngle()) / 2) / self.plotter.render_window.GetSize()[1]
                delta = forward * (y - origin["display"][1]) * per_pixel
            else:  # in the plane of the screen
                delta = self._display_to_world(x, y, origin["depth"]) - self._display_to_world(*origin["display"], origin["depth"])
            self.session.drag(delta)
            self.refresh()
        else:
            self.style.OnMouseMove()

    def _left_release(self, _style, _event) -> None:
        interactor = self.interactor
        if self._box is not None:
            x, y = interactor.GetEventPosition()
            inside = self._vertices_in_box(self._box, (x, y))
            self._box = None
            self._box_actor.SetVisibility(False)
            self.select_mode = False
            self.session.select_group(inside)
            self.refresh()
        elif self._dragging is not None:
            self.session.end_drag()
            self._dragging = None
        else:
            self.style.OnLeftButtonUp()

    def _right_press(self, _style, _event) -> None:
        interactor = self.interactor
        vertex = self._nearest_handle(*interactor.GetEventPosition())
        if vertex is not None:
            self.session.remove(vertex)
            self.refresh()
        else:
            self.style.OnRightButtonDown()  # zoom with the right button, as usual
