import math
import signal

import numpy as np
import pyvista as pv
import vtk

from neuralstitches.app.session import DeformSession

HELP_TEXT = """Deformation app

MOUSE
  drag a vertex          move it; it stays a handle (orange)
  shift + drag           push / pull along the view direction
  ctrl + click           pin a vertex (blue); ctrl + click again to unpin
  right-click  or  X     remove the handle near the cursor (a group goes whole)
  drag the background    turn around z (left-right), tilt (up-down)
  wheel / middle drag    zoom / pan

GROUPS
  S, then drag a box     the vertices inside become a group (green) that moves together

BUTTONS AND KEYS
  Lock edges (L)         pin the four outer edges at their rest position
  Align (A)              move the whole shape rigidly back into the frame of the rest sheet
  Reset view (V)         the starting camera
  R                      reset the shape        C   clear the handles (pins stay)
  slider                 bending stiffness: 0 is plain ARAP (creases are free), higher is smoother
  Help (H)               show or hide this panel"""
COLORS = {"moving": (255, 140, 0), "group": (0, 170, 120), "pinned": (30, 80, 220)}
HANDLE_RADIUS_PIXELS = 22
INK = (0.11, 0.17, 0.25)


class TextButton:
    """A clickable text with a frame and a filled background, drawn in the window: it looks like a button, not a checkbox."""

    def __init__(self, plotter, text: str, position: tuple[int, int], callback, toggle: bool = False):
        self.plotter, self.callback, self.toggle, self.position = plotter, callback, toggle, position
        self.actor = vtk.vtkTextActor()
        self.actor.SetInput(f"  {text}  ")
        prop = self.actor.GetTextProperty()
        prop.SetFontSize(15)
        prop.SetBold(True)
        prop.SetFrame(True)
        prop.SetFrameWidth(2)
        prop.SetFrameColor(*INK)
        prop.SetBackgroundOpacity(1.0)
        prop.SetJustificationToLeft()
        prop.SetVerticalJustificationToBottom()
        self.actor.SetDisplayPosition(*position)
        plotter.add_actor(self.actor, name=f"button {text}", reset_camera=False, pickable=False)
        self.set_active(False)

    def set_active(self, active: bool) -> None:
        """A toggle button that is on is drawn dark."""
        prop = self.actor.GetTextProperty()
        prop.SetBackgroundColor(*(INK if active else (0.80, 0.85, 0.91)))
        prop.SetColor(*((1.0, 1.0, 1.0) if active else INK))

    def contains(self, x: float, y: float) -> bool:
        box = [0.0, 0.0, 0.0, 0.0]
        self.actor.GetBoundingBox(self.plotter.renderer, box)  # relative to the position of the text
        left, bottom = self.position
        return left + box[0] - 6 <= x <= left + box[1] + 6 and bottom + box[2] - 6 <= y <= bottom + box[3] + 6


class DeformWindow:
    """The window of the deformation app: draws a DeformSession and turns the mouse into its operations.

    The mouse handlers sit on the interactor style: VTK calls them instead of its own, and they pass the event on to
    the camera controls whenever it is not meant for a handle or a button (a click on the background, for example).
    """

    def __init__(self, session: DeformSession, off_screen: bool = False):
        self.session = session
        self.select_mode = False
        self._dragging: int | None = None
        self._drag_origin: dict | None = None
        self._box: tuple[float, float] | None = None
        self._button_down = False
        self.plotter = pv.Plotter(off_screen=off_screen, window_size=(1200, 900))
        self.plotter.set_background("white")
        positions = session.positions

        self.surface = pv.PolyData.from_regular_faces(positions.copy(), session.mesh.faces)
        self.surface_actor = self.plotter.add_mesh(self.surface, color="#b9c9de", show_edges=True, edge_color="#8d9bb0", line_width=0.5, name="surface")
        lines = np.column_stack([np.full(len(session.mesh.stitch_lines), 2), session.mesh.stitch_lines]).ravel()
        self.stitches = pv.PolyData(positions.copy(), lines=lines)
        self.plotter.add_mesh(self.stitches, color="#1b2a41", line_width=3, pickable=False, name="stitches")
        border = np.column_stack([np.full(len(session.mesh.border_lines), 2), session.mesh.border_lines]).ravel()
        self.locked_outline = pv.PolyData(positions.copy(), lines=border)
        self.locked_actor = self.plotter.add_mesh(self.locked_outline, color="#1e50dc", line_width=7, pickable=False, name="locked edges")
        first = pv.PolyData(np.zeros((1, 3)))
        first["rgb"] = np.array([COLORS["moving"]], dtype=np.uint8)
        self.handle_actor = self.plotter.add_mesh(first, scalars="rgb", rgb=True, point_size=16, render_points_as_spheres=True, pickable=False, name="handles")
        self.handle_actor.SetVisibility(False)
        self.plotter.show_axes()
        self.plotter.enable_terrain_style(mouse_wheel_zooms=True)  # left-right turns around the vertical z axis, up-down tilts; no roll
        self.status = self._corner_text(1.0, 1.0, "right", "top", size=14)
        self.help = self._corner_text(0.01, 0.99, "left", "top", size=14)
        self.help.SetInput(HELP_TEXT)
        self.help.GetTextProperty().SetFontFamilyToCourier()
        self.help.GetTextProperty().SetBackgroundColor(1, 1, 1)
        self.help.GetTextProperty().SetBackgroundOpacity(0.94)
        self.help.GetTextProperty().SetFrame(True)
        self.help.GetTextProperty().SetFrameColor(*INK)
        self.help.SetVisibility(False)
        self._box_actor = self._make_box_actor()
        self.plotter.add_actor(self._box_actor, name="box", reset_camera=False, pickable=False)
        self.reset_camera()

        self.buttons = {
            "help": TextButton(self.plotter, "Help (H)", (15, 15), self.toggle_help, toggle=True),
            "lock": TextButton(self.plotter, "Lock edges (L)", (15, 52), self.toggle_edges_locked, toggle=True),
            "align": TextButton(self.plotter, "Align (A)", (15, 89), self.align),
            "view": TextButton(self.plotter, "Reset view (V)", (15, 126), self.reset_camera),
        }
        self._bending_slider = self.plotter.add_slider_widget(
            lambda value: (self.session.set_bending(float(value)), self.refresh()), (0.0, 20.0), value=self.session.arap.bending,
            title="bending stiffness", pointa=(0.62, 0.07), pointb=(0.97, 0.07), fmt="%.1f", title_height=0.02, style="modern",
        )

        self.interactor = self.plotter.iren.interactor
        self.style = self.interactor.GetInteractorStyle()
        for event, handler in (
            ("LeftButtonPressEvent", self._left_press), ("LeftButtonReleaseEvent", self._left_release),
            ("RightButtonPressEvent", self._right_press), ("MouseMoveEvent", self._mouse_move), ("CharEvent", self._char),
        ):
            self.style.AddObserver(event, handler)
        for key, action in (
            ("r", self.reset), ("c", self.clear_handles), ("s", self.toggle_select_mode), ("v", self.reset_camera), ("x", self.remove_handle_under_cursor),
            ("Delete", self.remove_handle_under_cursor), ("h", self.toggle_help), ("l", self.toggle_edges_locked), ("a", self.align),
        ):
            self.plotter.add_key_event(key, action)
        self.refresh()

    # ---- operations ----
    def reset(self) -> None:
        self.session.reset()
        self.refresh()

    def clear_handles(self) -> None:
        self.session.clear_handles()
        self.refresh()

    def align(self) -> None:
        self.session.align()
        self.refresh()

    def toggle_edges_locked(self) -> None:
        self.session.set_edges_locked(not self.session.edges_locked)
        self.refresh()

    def toggle_help(self) -> None:
        self.help.SetVisibility(not self.help.GetVisibility())
        self.buttons["help"].set_active(bool(self.help.GetVisibility()))
        self.plotter.render()

    def toggle_select_mode(self) -> None:
        self.select_mode = not self.select_mode
        self.refresh()

    def remove_handle_under_cursor(self) -> None:
        vertex = self._nearest_handle(*self.interactor.GetEventPosition())
        if vertex is not None:
            self.session.remove(vertex)
            self.refresh()

    def reset_camera(self) -> None:
        lo, hi = self.session.mesh.vertices.min(0), self.session.mesh.vertices.max(0)
        center, size = (lo + hi) / 2, float(np.linalg.norm(hi - lo))
        self.plotter.camera_position = [tuple(center + size * np.array([0.0, -0.9, 0.8])), tuple(center), (0, 0, 1)]
        self.plotter.render()

    def refresh(self) -> None:
        """Redraw from the session."""
        positions = self.session.positions
        self.surface.points = positions
        self.stitches.points = positions
        self.locked_outline.points = positions
        self.locked_actor.SetVisibility(self.session.edges_locked)
        locked = set(self.session.mesh.boundary.tolist()) if self.session.edges_locked else set()
        handles = {v: h for v, h in self.session.handles.items() if v not in locked}  # a locked edge is drawn as an outline, not as markers
        if handles:
            vertices = sorted(handles)
            kinds = ["pinned" if handles[v].pinned else "group" if handles[v].group is not None else "moving" for v in vertices]
            markers = pv.PolyData(positions[vertices].copy())  # one vertex cell per handle: the markers are rebuilt, not resized
            markers["rgb"] = np.array([COLORS[k] for k in kinds], dtype=np.uint8)
            mapper = self.handle_actor.GetMapper()
            mapper.SetInputData(markers)
            mapper.SelectColorArray("rgb")
        self.handle_actor.SetVisibility(bool(handles))
        self.buttons["lock"].set_active(self.session.edges_locked)
        mode = "SELECT: drag a box around the vertices to group   " if self.select_mode else ""
        pinned = sum(h.pinned for h in handles.values())
        self.status.SetInput(f"{mode}handles: {len(handles) - pinned}   pinned: {pinned}   (H: help)")
        self.plotter.render()

    def show(self, screenshot: str | None = None) -> None:
        signal.signal(signal.SIGINT, signal.SIG_DFL)  # Ctrl-C ends the process (and the window) at once: the VTK event loop does not run Python's handler
        self.plotter.show(screenshot=screenshot)

    # ---- helpers for the text in the window ----
    def _corner_text(self, x: float, y: float, horizontal: str, vertical: str, size: int):
        actor = vtk.vtkTextActor()
        actor.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
        actor.SetPosition(x, y)
        prop = actor.GetTextProperty()
        prop.SetFontSize(size)
        prop.SetColor(*INK)
        getattr(prop, f"SetJustificationTo{horizontal.capitalize()}")()
        getattr(prop, f"SetVerticalJustificationTo{vertical.capitalize()}")()
        self.plotter.add_actor(actor, name=f"text {horizontal} {vertical} {x}", reset_camera=False, pickable=False)
        return actor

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
        for button in self.buttons.values():
            if button.contains(x, y):
                self._button_down = True
                button.callback()
                return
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
        if self._button_down:
            return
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
        if self._button_down:
            self._button_down = False
        elif self._box is not None:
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

    def _char(self, _style, _event) -> None:
        """The keys of the app are not also given to VTK, whose defaults would, for example, reset the camera on R."""
        if self.interactor.GetKeySym() not in ("r", "c", "s", "v", "x", "h", "l", "a", "Delete"):
            self.style.OnChar()

    def _right_press(self, _style, _event) -> None:
        vertex = self._nearest_handle(*self.interactor.GetEventPosition())
        if vertex is not None:
            self.session.remove(vertex)
            self.refresh()
        else:
            self.style.OnRightButtonDown()  # zoom with the right button, as usual
