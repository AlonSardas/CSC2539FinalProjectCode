from dataclasses import dataclass

import numpy as np

from neuralstitches.app.arap import Arap
from neuralstitches.app.mesh import GridMesh
from neuralstitches.utils.geometryutils import rigid_transform


@dataclass
class Handle:
    """A constrained vertex: held at `target`. A pinned handle never moves; handles of one group move together."""

    target: np.ndarray
    pinned: bool = False
    group: int | None = None


class DeformSession:
    """The state of a deformation: the mesh, the handles, and the current positions of the vertices (no window needed).

    Dragging a vertex makes it a handle that stays where it is released; the rest of the surface follows by ARAP.
    The handles of a group (see select_group) move together by the same translation. A few anchors on the four outer
    edges (pinned handles at their rest positions) hold the sheet in place, so it cannot move rigidly; every anchor can be
    dragged or removed like any handle. align() puts a surface whose anchors were taken away back into the frame of the
    rest sheet (as the penalties of the training do).
    """

    def __init__(self, mesh: GridMesh, iterations: int = 2, relax_iterations: int = 20, bending: float = 1.0, anchors: int = 0):
        self.mesh, self.iterations, self.relax_iterations = mesh, iterations, relax_iterations
        self.arap = Arap(mesh.vertices, mesh.faces, bending=bending)
        self.positions = mesh.vertices.copy()
        self.handles: dict[int, Handle] = {}
        self._drag: dict[int, np.ndarray] | None = None  # vertex -> its target when the drag began
        self._next_group = 0
        self._factored: tuple | None = None
        self.listeners: list = []  # functions f(event, vertices), called after the positions changed (see tracking.py)
        self.anchor_vertices = mesh.anchor_vertices(anchors)
        if len(self.anchor_vertices):
            self.set_anchors(True)

    def _notify(self, event: str, vertices=()) -> None:
        for listener in self.listeners:
            listener(event, [int(v) for v in vertices])

    def set_bending(self, bending: float) -> None:
        """Change the bending stiffness of the surface (0: plain ARAP, creases are free) and deform again."""
        self.arap.set_bending(bending)
        self._factored = None  # the handles may have changed since the last solve: factor again for the current ones
        self._solve(self.relax_iterations)
        self._notify("bending")

    @property
    def has_anchors(self) -> bool:
        """Whether every default anchor is a handle (dragged or not)."""
        return len(self.anchor_vertices) > 0 and all(int(v) in self.handles for v in self.anchor_vertices)

    def set_anchors(self, on: bool, notify: bool = True) -> None:
        """Pin the default anchors where they are (those that are not handles yet), or remove all of them."""
        self._drag = None
        for vertex in map(int, self.anchor_vertices):
            if on and vertex not in self.handles:
                self.handles[vertex] = Handle(self.positions[vertex].copy(), pinned=True)
            elif not on and vertex in self.handles:
                del self.handles[vertex]
        self._factored = None
        self._solve(self.relax_iterations)
        if notify:
            self._notify("anchors", self.anchor_vertices)

    def reset(self) -> None:
        """Back to the rest shape, with only the default anchors as handles."""
        self.handles.clear()
        self._drag = None
        self.positions = self.mesh.vertices.copy()
        self._factored = None
        if len(self.anchor_vertices):
            self.set_anchors(True, notify=False)
        self._notify("reset")

    def align(self) -> None:
        """Move the whole surface, rigidly, into the frame of the rest sheet: the same centre, the best-fitting orientation.

        This removes the translation, the tilt and the spin that the energy cannot see (the handles move along).
        """
        rotation, shift = rigid_transform(self.positions, self.mesh.vertices)
        self.positions = self.positions @ rotation.T + shift
        for handle in self.handles.values():
            handle.target = handle.target @ rotation.T + shift
        self._drag = None
        self._notify("align")

    def begin_drag(self, vertex: int) -> bool:
        """Start dragging a vertex (and its group). A pinned handle can be dragged too: it becomes an ordinary handle."""
        if vertex not in self.handles:
            self.handles[vertex] = Handle(self.positions[vertex].copy())
        self.handles[vertex].pinned = False
        group = self.handles[vertex].group
        members = [v for v, h in self.handles.items() if group is not None and h.group == group] or [vertex]
        self._drag = {v: self.handles[v].target.copy() for v in members}
        return True

    def drag(self, delta) -> None:
        """Move the dragged handles to where they were when the drag began plus delta, and deform."""
        if self._drag is None:
            return
        for vertex, start in self._drag.items():
            self.handles[vertex].target = start + np.asarray(delta, dtype=float)
        self._solve()
        self._notify("drag", self._drag)

    def end_drag(self) -> None:
        self._drag = None

    def toggle_pin(self, vertex: int) -> None:
        """Pin a vertex where it is (also a handle that was moved), or remove it if it is pinned."""
        if vertex in self.handles and self.handles[vertex].pinned:
            self.remove(vertex)
        else:
            self.handles[vertex] = Handle(self.positions[vertex].copy(), pinned=True)
            self._solve()
            self._notify("pin", [vertex])

    def select_group(self, vertices) -> bool:
        """Combine the handles among the given vertices into one group, which moves together; the vertices without a handle are ignored.

        Returns False (and does nothing) when fewer than two of them are handles. The members become ordinary
        handles (an anchor in the group is no longer pinned); a group left with a single handle is dissolved.
        """
        chosen = [int(v) for v in vertices if int(v) in self.handles]
        if len(chosen) < 2:
            return False
        group = self._next_group
        self._next_group += 1
        for vertex in chosen:
            self.handles[vertex].group, self.handles[vertex].pinned = group, False
        sizes: dict[int, int] = {}
        for handle in self.handles.values():
            if handle.group is not None:
                sizes[handle.group] = sizes.get(handle.group, 0) + 1
        for handle in self.handles.values():
            if handle.group is not None and sizes[handle.group] < 2:
                handle.group = None
        return True

    def remove(self, vertex: int) -> None:
        """Remove the handle of a vertex (the whole group if it belongs to one); the surface relaxes."""
        if vertex not in self.handles:
            return
        group = self.handles[vertex].group
        for v in [v for v, h in self.handles.items() if v == vertex or (group is not None and h.group == group)]:
            del self.handles[v]
        self._drag = None
        self._solve(self.relax_iterations)
        self._notify("remove", [vertex])

    def _solve(self, iterations: int | None = None) -> None:
        if not self.handles:
            return
        vertices = sorted(self.handles)
        if self._factored != tuple(vertices):
            self.arap.set_fixed(vertices)
            self._factored = tuple(vertices)
        self.positions = self.arap.solve(np.array([self.handles[v].target for v in vertices]), self.positions, iterations or self.iterations)
