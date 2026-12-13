import math

import numpy as np
import pyvista as pv
import vtk

from neuralstitches.app.session import DeformSession

COLORS = {"moving": (255, 140, 0), "group": (0, 170, 120), "pinned": (30, 80, 220)}
HANDLE_RADIUS_PIXELS = 22
PYVISTA_KEYS = ("q", "v", "b", "C", "Up", "Down", "plus", "minus")
CAMERA_DISTANCE = 1.4  # how far the start view is, in sizes of the sheet (1 would fill the view)


def height_for_mouse(axis_on_screen: np.ndarray, mouse_move: tuple[float, float]) -> float:
    """The change of z whose picture on the screen is closest to the mouse move (in pixels): the projection onto the picture of the z axis.

    axis_on_screen: where one unit of z points on the screen, in pixels. When the sheet is seen from straight above that picture is
    (almost) a point; then the height follows the vertical mouse move at one pixel per hundredth of a unit.
    """
    length_sq = float(np.dot(axis_on_screen, axis_on_screen))
    if length_sq < 4.0:
        return 0.01 * mouse_move[1]
    return float(np.dot(axis_on_screen, mouse_move)) / length_sq


def keep_off_the_poles(camera, margin_degrees: float = 3.0) -> None:
    """Stop the camera margin_degrees short of looking straight down (or up) the z axis, where 'up' on the screen is undefined."""
    direction = np.array(camera.GetDirectionOfProjection())
    from_vertical = math.degrees(math.acos(min(1.0, abs(direction[2]))))
    if from_vertical < margin_degrees:
        camera.Elevation(-(margin_degrees - from_vertical) if direction[2] < 0 else margin_degrees - from_vertical)
        camera.OrthogonalizeViewUp()


def install_pole_guard(camera, margin_degrees: float = 3.0) -> None:
    """Whoever moves this camera (either view, the wheel, the mouse), it never ends up looking straight down."""
    busy = []

    def changed(*_):
        if busy:  # the correction itself changes the camera
            return
        busy.append(True)
        try:
            keep_off_the_poles(camera, margin_degrees)
        finally:
            busy.clear()

    camera.AddObserver("ModifiedEvent", changed)


class SurfaceView:
    """The 3D view of the deformation app: draws a DeformSession in a pyvista plotter and turns the mouse into its operations.

    The plotter can be a plain pyvista Plotter or a pyvistaqt QtInteractor in a Qt window. The mouse handlers sit on the
    interactor style: VTK calls them instead of its own, and they pass the event on to the camera controls whenever it is not
    meant for a handle (a click on the background, for example). `changed` holds callbacks that are called after every redraw.
    """

    def __init__(self, session: DeformSession, plotter):
        self.session = session
        self.changed = []
        self.notice = ""  # a short message for the window to show, for example when a group could not be made
        self.select_mode = False
        self.z_only = False  # a drag moves the handle only up and down (z), never sideways
        self._dragging: int | None = None
        self._drag_origin: dict | None = None
        self._box: tuple[float, float] | None = None
        self.plotter = plotter
        self.plotter.set_background("white")
        install_pole_guard(self.plotter.renderer.GetActiveCamera())
        positions = session.positions

        self.surface = pv.PolyData.from_regular_faces(positions.copy(), session.mesh.faces)
        self.surface_actor = self.plotter.add_mesh(self.surface, color="#b9c9de", show_edges=True, edge_color="#8d9bb0", line_width=0.5, name="surface")
        lines = np.column_stack([np.full(len(session.mesh.stitch_lines), 2), session.mesh.stitch_lines]).ravel()
        self.stitches = pv.PolyData(positions.copy(), lines=lines)
        self.plotter.add_mesh(self.stitches, color="#1b2a41", line_width=3, pickable=False, name="stitches")
        first = pv.PolyData(np.zeros((1, 3)))
        first["rgb"] = np.array([COLORS["moving"]], dtype=np.uint8)
        self.handle_actor = self.plotter.add_mesh(first, scalars="rgb", rgb=True, point_size=16, render_points_as_spheres=True, pickable=False, name="handles")
        self.handle_actor.SetVisibility(False)
        self.plotter.show_axes()
        self.plotter.enable_terrain_style(mouse_wheel_zooms=True)  # left-right turns around the vertical z axis, up-down tilts; no roll
        for key in PYVISTA_KEYS:  # pyvista's own key bindings (q closes the window, v changes the view) are not wanted
            self.plotter.clear_events_for_key(key)
        self._box_actor = self._make_box_actor()
        self.plotter.add_actor(self._box_actor, name="box", reset_camera=False, pickable=False)
        self.reset_camera()

        self.interactor = self.plotter.iren.interactor
        self.style = self.interactor.GetInteractorStyle()
        for event, handler in (
            ("LeftButtonPressEvent", self._left_press), ("LeftButtonReleaseEvent", self._left_release),
            ("RightButtonPressEvent", self._right_press), ("MouseMoveEvent", self._mouse_move), ("CharEvent", self._char),
        ):
            self.style.AddObserver(event, handler)
        self.refresh()

    # ---- operations ----
    def reset(self) -> None:
        self.session.reset()
        self.refresh()

    def align(self) -> None:
        self.session.align()
        self.refresh()

    def toggle_anchors(self) -> None:
        self.session.set_anchors(not self.session.has_anchors)
        self.refresh()

    def set_bending(self, bending: float) -> None:
        self.session.set_bending(bending)
        self.refresh()

    def toggle_select_mode(self) -> None:
        self.select_mode = not self.select_mode
        self.refresh()

    def toggle_z_only(self) -> None:
        self.z_only = not self.z_only
        self.refresh()

    def remove_handle_under_cursor(self) -> None:
        vertex = self._nearest_handle(*self.interactor.GetEventPosition())
        if vertex is not None:
            self.session.remove(vertex)
            self.refresh()

    def reset_camera(self) -> None:
        lo, hi = self.session.mesh.vertices.min(0), self.session.mesh.vertices.max(0)
        center, size = (lo + hi) / 2, float(np.linalg.norm(hi - lo))
        self.plotter.camera_position = [tuple(center + CAMERA_DISTANCE * size * np.array([0.0, -0.9, 0.8])), tuple(center), (0, 0, 1)]
        self.plotter.render()

    def refresh(self) -> None:
        """Redraw from the session."""
        positions = self.session.positions
        self.surface.points = positions
        self.stitches.points = positions
        handles = self.session.handles
        if handles:
            vertices = sorted(handles)
            kinds = ["pinned" if handles[v].pinned else "group" if handles[v].group is not None else "moving" for v in vertices]
            markers = pv.PolyData(positions[vertices].copy())  # one vertex cell per handle: the markers are rebuilt, not resized
            markers["rgb"] = np.array([COLORS[k] for k in kinds], dtype=np.uint8)
            mapper = self.handle_actor.GetMapper()
            mapper.SetInputData(markers)
            mapper.SelectColorArray("rgb")
        self.handle_actor.SetVisibility(bool(handles))
        self.plotter.render()
        for callback in self.changed:
            callback()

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
        self.notice = ""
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
            elif self.z_only:  # x and y stay: only the height follows the mouse
                position = origin["position"]
                axis = self._world_to_display(position + np.array([0.0, 0.0, 1.0]))[:2] - self._world_to_display(position)[:2]
                delta = np.array([0.0, 0.0, height_for_mouse(axis, (x - origin["display"][0], y - origin["display"][1]))])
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
            made = self.session.select_group(inside)
            self.notice = "" if made else "Group handles: the box needs at least two handles inside it"
            self.refresh()
        elif self._dragging is not None:
            self.session.end_drag()
            self._dragging = None
        else:
            self.style.OnLeftButtonUp()

    def _char(self, _style, _event) -> None:
        """No key reaches VTK's own bindings (they would, for example, reset the camera on R): the keys are Qt actions."""

    def _right_press(self, _style, _event) -> None:
        vertex = self._nearest_handle(*self.interactor.GetEventPosition())
        if vertex is not None:
            self.session.remove(vertex)
            self.refresh()
        else:
            self.style.OnRightButtonDown()  # zoom with the right button, as usual
