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
    The handles of a group (see select_group) move together by the same translation. The four outer edges can be
    locked (pinned at their rest positions), which also removes the rigid motions of the surface; align() puts a surface
    whose edges are free back into the frame of the rest sheet (as the penalties of the training do).
    """

    def __init__(self, mesh: GridMesh, iterations: int = 2, relax_iterations: int = 20, bending: float = 5.0, lock_edges: bool = False):
        self.mesh, self.iterations, self.relax_iterations = mesh, iterations, relax_iterations
        self.arap = Arap(mesh.vertices, mesh.faces, bending=bending)
        self.positions = mesh.vertices.copy()
        self.handles: dict[int, Handle] = {}
        self._drag: dict[int, np.ndarray] | None = None  # vertex -> its target when the drag began
        self._next_group = 0
        self._factored: tuple | None = None
        self.lock_edges_at_reset = lock_edges
        if lock_edges:
            self.set_edges_locked(True)

    def set_bending(self, bending: float) -> None:
        """Change the bending stiffness of the surface (0: plain ARAP, creases are free) and deform again."""
        self.arap.set_bending(bending)
        self._factored = tuple(sorted(self.handles)) if self.handles else None
        self._solve(self.relax_iterations)

    @property
    def edges_locked(self) -> bool:
        return all(v in self.handles and self.handles[v].pinned for v in self.mesh.boundary)

    def set_edges_locked(self, locked: bool) -> None:
        """Pin the four outer edges where they are, or let them go (other pins stay)."""
        self._drag = None
        for vertex in self.mesh.boundary:
            vertex = int(vertex)
            if locked:
                self.handles[vertex] = Handle(self.positions[vertex].copy(), pinned=True)
            elif vertex in self.handles and self.handles[vertex].pinned:
                del self.handles[vertex]
        self._factored = None
        self._solve(self.relax_iterations)

    def reset(self) -> None:
        """Back to the rest shape, without handles (the edges are locked again if they were locked at the start)."""
        self.handles.clear()
        self._drag = None
        self.positions = self.mesh.vertices.copy()
        self._factored = None
        if self.lock_edges_at_reset:
            self.set_edges_locked(True)

    def clear_handles(self) -> None:
        """Remove all the handles that are not pinned; the surface stays as it is."""
        self.handles = {v: h for v, h in self.handles.items() if h.pinned}
        self._drag = None

    def align(self) -> None:
        """Move the whole surface, rigidly, into the frame of the rest sheet: the same centre, the best-fitting orientation.

        This removes the translation, the tilt and the spin that the energy cannot see (the handles move along).
        """
        rotation, shift = rigid_transform(self.positions, self.mesh.vertices)
        self.positions = self.positions @ rotation.T + shift
        for handle in self.handles.values():
            handle.target = handle.target @ rotation.T + shift
        self._drag = None

    def begin_drag(self, vertex: int) -> bool:
        """Start dragging a vertex (and its group). Pinned vertices cannot be dragged: returns False for them."""
        if vertex in self.handles and self.handles[vertex].pinned:
            return False
        if vertex not in self.handles:
            self.handles[vertex] = Handle(self.positions[vertex].copy())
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

    def end_drag(self) -> None:
        self._drag = None

    def toggle_pin(self, vertex: int) -> None:
        """Pin a vertex where it is, or unpin it if it is pinned."""
        if vertex in self.handles and self.handles[vertex].pinned:
            self.remove(vertex)
        else:
            self.handles[vertex] = Handle(self.positions[vertex].copy(), pinned=True)
            self._solve()

    def select_group(self, vertices) -> None:
        """Make the given vertices one group of handles, where they are (pinned vertices keep being pinned)."""
        free = [int(v) for v in vertices if not (v in self.handles and self.handles[v].pinned)]
        if not free:
            return
        group = self._next_group
        self._next_group += 1
        for vertex in free:
            self.handles[vertex] = Handle(self.positions[vertex].copy(), group=group)
        self._solve()

    def remove(self, vertex: int) -> None:
        """Remove the handle of a vertex (the whole group if it belongs to one); the surface relaxes."""
        if vertex not in self.handles:
            return
        group = self.handles[vertex].group
        for v in [v for v, h in self.handles.items() if v == vertex or (group is not None and h.group == group)]:
            del self.handles[v]
        self._drag = None
        self._solve(self.relax_iterations)

    def _solve(self, iterations: int | None = None) -> None:
        if not self.handles:
            return
        vertices = sorted(self.handles)
        if self._factored != tuple(vertices):
            self.arap.set_fixed(vertices)
            self._factored = tuple(vertices)
        self.positions = self.arap.solve(np.array([self.handles[v].target for v in vertices]), self.positions, iterations or self.iterations)
