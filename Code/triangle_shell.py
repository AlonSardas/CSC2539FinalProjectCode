"""Thin-shell energy of a triangle mesh with a knit/purl rest curvature, and its relaxation (a static solve).

The discretization follows the mid-edge-average formulation of Chen et al. 2018 (as in the libshell library): the first
fundamental form a of a face comes from its edge vectors, the second form b from the face normal and the normals of the
three neighbouring faces, and the energy of a face is the St. Venant-Kirchhoff energy of the strain a - abar (stretching)
and b - bbar (bending), with abar, bbar the rest forms. Everything is plain torch, so it is differentiable in the vertex
positions and in the stitch values.
"""

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class ShellTerms:
    stretching: torch.Tensor
    bending: torch.Tensor

    @property
    def total(self) -> torch.Tensor:
        return self.stretching + self.bending


class TriangleShell:
    """A flat rest sheet (rest_xy, faces) whose stitch (row, column) cell prefers the curvature -kappa * s * diag(1, -1).

    stitch_size: (dx, dy) of a stitch. Faces take the stitch of their centroid.
    """

    def __init__(
        self,
        rest_xy: np.ndarray,
        faces: np.ndarray,
        stitch_size: tuple[float, float] = (1.4, 1.2),
        h: float = 0.5,
        nu: float = 0.4,
        young: float = 1.0,
        dtype: torch.dtype = torch.float64,
    ):
        self.dtype = dtype
        self.h, self.stitch_size = h, stitch_size
        self.faces = torch.as_tensor(faces, dtype=torch.long)
        rest = torch.as_tensor(np.asarray(rest_xy)[:, :2], dtype=dtype)
        self.rest_xy = np.asarray(rest_xy, dtype=float)[:, :2].copy()
        corners = rest[self.faces]  # (F, 3, 2)
        edges = torch.stack([corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]], dim=2)  # columns: e1, e2
        self.rest_edges = edges  # (F, 2, 2)
        self.abar = edges.transpose(1, 2) @ edges
        self.abar_inverse = torch.linalg.inv(self.abar)
        self.area_weight = 0.5 * torch.sqrt(torch.linalg.det(self.abar))  # sqrt(det abar) / 2 = triangle area
        self.lame_alpha = young * nu / (1 - nu**2)
        self.lame_beta = young / (2 * (1 + nu))
        self.centroids = corners.mean(dim=1).numpy()
        self.opposite = self._opposite_faces(np.asarray(faces))

    @staticmethod
    def _opposite_faces(faces: np.ndarray) -> torch.Tensor:
        """(F, 3): the face across the edge opposite corner i of each face, -1 on the boundary."""
        owner = {}
        for f, face in enumerate(faces):
            for i in range(3):
                owner[(face[(i + 1) % 3], face[(i + 2) % 3])] = (f, i)
        result = np.full(faces.shape, -1)
        for f, face in enumerate(faces):
            for i in range(3):
                other = owner.get((face[(i + 2) % 3], face[(i + 1) % 3]))
                if other is not None:
                    result[f, i] = other[0]
        return torch.as_tensor(result, dtype=torch.long)

    def face_stitch_cells(self, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        """(rows, columns) of the stitch under every face centroid, for a pattern of the given (Ny, Nx) shape."""
        Ny, Nx = shape
        dx, dy = self.stitch_size
        columns = np.clip(np.floor(self.centroids[:, 0] / dx).astype(int), 0, Nx - 1)
        rows = np.clip(np.floor(self.centroids[:, 1] / dy).astype(int), 0, Ny - 1)
        return rows, columns

    def second_form(self, q: torch.Tensor) -> torch.Tensor:
        """The second fundamental form b of every face (F, 2, 2), in the barycentric coordinates of the face.

        The sign is that of geometry.compute_fundamental_forms, b = N . d_a d_b R with N = d_1 R x d_2 R (a sheet that bends toward
        +z has b > 0). libshell's second form is the negative of this, so its formula is negated here.
        """
        p = q[self.faces]  # (F, 3, 3)
        normals = torch.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], dim=1)  # not normalized: the mean normal of an edge is weighted by the face areas
        across = self.opposite
        n_across = torch.where((across >= 0)[..., None], normals[across.clamp(min=0)], torch.zeros_like(p))  # (F, 3, 3)
        nxt, prv = p.roll(-1, dims=1), p.roll(-2, dims=1)
        mean_norm = (n_across + normals[:, None]).norm(dim=2)
        II = ((nxt + prv - 2 * p) * n_across).sum(dim=2) / mean_norm  # (F, 3)
        row0 = torch.stack([II[:, 0] + II[:, 1], II[:, 0]], dim=1)
        row1 = torch.stack([II[:, 0], II[:, 0] + II[:, 2]], dim=1)
        return -torch.stack([row0, row1], dim=1)

    def first_form(self, q: torch.Tensor) -> torch.Tensor:
        p = q[self.faces]
        e = torch.stack([p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]], dim=2)  # (F, 3, 2)
        return e.transpose(1, 2) @ e

    def bbar(self, face_stitch: torch.Tensor, kappa: float) -> torch.Tensor:
        """The rest second form per face, in barycentric coordinates: E^T (-kappa diag(s, -s)) E."""
        s = face_stitch.to(self.dtype)
        curvature = -kappa * torch.diag_embed(torch.stack([s, -s], dim=1))
        return self.rest_edges.transpose(1, 2) @ curvature @ self.rest_edges

    def _stvk(self, M: torch.Tensor) -> torch.Tensor:
        return 0.5 * self.lame_alpha * M.diagonal(dim1=1, dim2=2).sum(1) ** 2 + self.lame_beta * (M @ M).diagonal(dim1=1, dim2=2).sum(1)

    def energy_terms(self, q: torch.Tensor, face_stitch: torch.Tensor, kappa: float) -> ShellTerms:
        """Stretching and bending energy of the positions q (V, 3); face_stitch (F,) the stitch value of every face."""
        weight = self.area_weight
        stretching = (self.h / 4 * weight * self._stvk(self.abar_inverse @ (self.first_form(q) - self.abar))).sum()
        bending = (self.h**3 / 12 * weight * self._stvk(self.abar_inverse @ (self.second_form(q) - self.bbar(face_stitch, kappa)))).sum()
        return ShellTerms(stretching, bending)

    def relax(
        self,
        pattern: np.ndarray,
        kappa: float = 1.0,
        steps: int = 10,
        noise: float = 0.01,
        start: np.ndarray | None = None,
        max_iterations: int = 300,
        tolerance: float = 1e-9,
        callback=None,
        seed: int = 0,
    ) -> tuple[np.ndarray, ShellTerms]:
        """Minimize the energy from the flat sheet (or from start), raising the curvature in `steps` equal steps.

        pattern: (Ny, Nx) stitch values (soft values allowed). Before every step the vertices get a small random push
        of size noise * h out of plane so the flat state, a saddle, is left. Returns the positions (V, 3) and the terms.
        callback(step, steps, energy, positions) is called after every step.
        """
        rows, columns = self.face_stitch_cells(pattern.shape)
        face_stitch = torch.as_tensor(np.asarray(pattern)[rows, columns], dtype=self.dtype)
        flat = np.concatenate([self.rest_xy, np.zeros((len(self.rest_xy), 1))], axis=1) if start is None else np.asarray(start)
        q = torch.tensor(flat, dtype=self.dtype)
        generator = torch.Generator().manual_seed(seed)
        terms = None
        for step in range(1, steps + 1):
            q = q.detach() + noise * self.h * torch.randn(q.shape, generator=generator, dtype=self.dtype) * torch.tensor([0.0, 0.0, 1.0], dtype=self.dtype)
            q.requires_grad_(True)
            optimizer = torch.optim.LBFGS([q], lr=1.0, max_iter=max_iterations, tolerance_grad=tolerance, tolerance_change=1e-14, history_size=30, line_search_fn="strong_wolfe")
            k = kappa * step / steps

            def closure():
                optimizer.zero_grad()
                energy = self.energy_terms(q, face_stitch, k).total
                energy.backward()
                return energy

            optimizer.step(closure)
            terms = self.energy_terms(q.detach(), face_stitch, k)
            if callback is not None:
                callback(step, steps, float(terms.total), q.detach().numpy().copy())
        return q.detach().numpy(), terms
