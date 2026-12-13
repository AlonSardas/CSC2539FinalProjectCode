from dataclasses import dataclass

import numpy as np

from neuralstitches.app.session import DeformSession


@dataclass
class Deformation:
    """One change of the surface: what happened, which vertices it was about, and the displacement field it caused."""

    event: str  # "drag", "pin", "remove", "anchors", "bending", "align" or "reset"
    vertices: list[int]  # the vertices the user acted on (the dragged handles, for a drag)
    u: np.ndarray  # (n, 3): the new positions minus the positions before this change


class DeformationTracker:
    """Turns every change of the surface into the small displacement field u and hands it to its listeners.

    u = positions after the change - positions before it, one (ux, uy, uz) per vertex. The vertex i sits at the rest
    position (x_i, y_i), so u is a displacement field over the parameter domain. Changes that move nothing are not
    reported. `total` is the displacement from the rest shape, the sum of all the reported fields.
    """

    def __init__(self, session: DeformSession, tolerance: float = 1e-12):
        self.session, self.tolerance = session, tolerance
        self.last = session.positions.copy()
        self.listeners: list = []  # functions f(deformation: Deformation)
        session.listeners.append(self._on_change)

    @property
    def total(self) -> np.ndarray:
        return self.session.positions - self.session.mesh.vertices

    def _on_change(self, event: str, vertices: list[int]) -> None:
        u = self.session.positions - self.last
        self.last = self.session.positions.copy()
        if np.abs(u).max() <= self.tolerance:
            return
        deformation = Deformation(event, vertices, u)
        for listener in self.listeners:
            listener(deformation)


def describe(deformation: Deformation, rest: np.ndarray, moved_tolerance: float = 1e-9) -> str:
    """A one-line summary of a deformation: the displacement of the vertices acted on and the statistics of the whole field."""
    u = deformation.u
    size = np.linalg.norm(u, axis=1)
    worst = int(np.argmax(size))
    acted = "  ".join(f"vertex {v}: ({u[v, 0]:+.4f} {u[v, 1]:+.4f} {u[v, 2]:+.4f})" for v in deformation.vertices[:3])
    if len(deformation.vertices) > 3:
        acted += f"  ... (+{len(deformation.vertices) - 3} more)"
    return (
        f"[u] {deformation.event:<7} {acted or '-'} | field: max |u| {size[worst]:.4f} at vertex {worst} (x={rest[worst, 0]:.2f}, y={rest[worst, 1]:.2f}), "
        f"rms {np.sqrt((size ** 2).mean()):.4f}, moved {int((size > moved_tolerance).sum())}/{len(size)} vertices"
    )
