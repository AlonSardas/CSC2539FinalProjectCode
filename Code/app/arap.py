import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu


class Arap:
    """As-rigid-as-possible deformation of a triangle mesh (Sorkine and Alexa 2007), spokes and rims.

    Every vertex i has a rotation R_i; for every triangle containing i, each of the triangle's three edges (the two
    spokes of i and the rim) should keep its rest length and shape under R_i. With the cotangent weights w of
    the edges the energy is  sum_triangles sum_{i in triangle} sum_{edges} w |e' - R_i e|^2  (e: rest edge, e': deformed).
    Local step: the best R_i per vertex (polar decomposition of a 3 x 3 matrix). Global step: a sparse linear solve for the
    positions with the constrained vertices held fixed; the system is factored once per set of constrained vertices.

    ARAP keeps lengths and areas but bending costs nothing, so it allows sharp creases. `bending` adds a thin-plate term
    bending * sum_{interior vertices} |(L x)_i - (L x0)_i|^2 / M_i  (L: cotangent Laplacian of the rest mesh, M: the vertex areas),
    which penalizes the change of the mean curvature of the surface from that of the rest shape (for a flat rest sheet: the
    curvature itself), so the rest shape costs nothing, curved or flat.
    It is quadratic, so the global step stays one linear solve. `bending` has the unit of a length squared.
    """

    def __init__(self, vertices: np.ndarray, faces: np.ndarray, bending: float = 0.0):
        V, F = np.asarray(vertices, dtype=float), np.asarray(faces)
        self.n, self.faces = len(V), F
        m = len(F)
        self.edge_j = np.stack([F[:, 1], F[:, 2], F[:, 0]], axis=1)  # edge t of a triangle is (j, k), opposite to vertex F[:, t]
        self.edge_k = np.stack([F[:, 2], F[:, 0], F[:, 1]], axis=1)
        self.rest_edges = V[self.edge_j] - V[self.edge_k]  # (m, 3, 3)
        to_j, to_k = V[self.edge_j] - V[F], V[self.edge_k] - V[F]  # from the opposite vertex along the other two edges
        cot = (to_j * to_k).sum(-1) / np.linalg.norm(np.cross(to_j, to_k), axis=-1)
        self.weights = 0.5 * cot  # (m, 3), the cotangent weight of each triangle edge

        self.vertex_of_triangle = sp.csr_matrix((np.ones(3 * m), (F.ravel(), np.repeat(np.arange(m), 3))), shape=(self.n, m))
        j, k, w3 = self.edge_j.ravel(), self.edge_k.ravel(), 3 * self.weights.ravel()  # 3 vertices share every edge of a triangle
        self.laplacian = sp.coo_matrix((np.concatenate([w3, w3, -w3, -w3]), (np.concatenate([j, k, j, k]), np.concatenate([j, k, k, j]))),
                                       shape=(self.n, self.n)).tocsr()
        edge_ids = np.arange(3 * m)
        self.edge_sum = sp.coo_matrix((np.concatenate([np.ones(3 * m), -np.ones(3 * m)]), (np.concatenate([j, k]), np.concatenate([edge_ids, edge_ids]))),
                                      shape=(self.n, 3 * m)).tocsr()
        self.fixed = np.array([], dtype=int)
        self._bending_matrix = self._thin_plate_matrix(V, F)
        self._rest = V
        self.bending = bending
        self.system = (self.laplacian + bending * self._bending_matrix).tocsr()

    def _thin_plate_matrix(self, V: np.ndarray, F: np.ndarray) -> sp.csr_matrix:
        """L^T M^-1 L restricted to the interior vertices (the vertices not on a border edge)."""
        edges = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
        unique, count = np.unique(edges, axis=0, return_counts=True)
        on_border = np.zeros(self.n, dtype=bool)
        on_border[unique[count == 1].ravel()] = True
        corners = V[F]
        area = 0.5 * np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
        mass = np.asarray(self.vertex_of_triangle @ (area / 3)).ravel()
        interior = np.flatnonzero(~on_border)
        rows = (self.laplacian / 3)[interior]  # the Laplacian with the plain cotangent weights
        return (rows.T @ sp.diags(1.0 / mass[interior]) @ rows).tocsr()

    def set_bending(self, bending: float) -> None:
        """Change the bending stiffness (refactors the global system if vertices are constrained)."""
        self.bending = bending
        self.system = (self.laplacian + bending * self._bending_matrix).tocsr()
        if len(self.fixed):
            self.set_fixed(self.fixed)

    def set_fixed(self, vertices) -> None:
        """Choose the constrained vertices (at least one) and factor the global system for them."""
        fixed = np.unique(np.asarray(vertices, dtype=int))
        if len(fixed) == 0:
            raise ValueError("ARAP needs at least one constrained vertex")
        unknown = np.setdiff1d(np.arange(self.n), fixed)
        self.fixed, self.unknown = fixed, unknown
        self._lu = splu(self.system[unknown][:, unknown].tocsc()) if len(unknown) else None
        self._to_fixed = self.system[unknown][:, fixed]

    def rotations(self, positions: np.ndarray) -> np.ndarray:
        """The best rotation of every vertex for the deformed positions: (n, 3, 3)."""
        deformed = positions[self.edge_j] - positions[self.edge_k]
        per_triangle = np.einsum("ft,fta,ftb->fab", self.weights, self.rest_edges, deformed)  # sum of w e e'^T over the edges
        per_vertex = (self.vertex_of_triangle @ per_triangle.reshape(len(self.faces), 9)).reshape(self.n, 3, 3)
        U, _, Vt = np.linalg.svd(per_vertex)
        V = Vt.transpose(0, 2, 1)
        V[:, :, 2] *= np.sign(np.linalg.det(V) * np.linalg.det(U))[:, None]  # a rotation, not a reflection
        return V @ U.transpose(0, 2, 1)

    def solve(self, fixed_positions: np.ndarray, start: np.ndarray, iterations: int = 2) -> np.ndarray:
        """New positions with the fixed vertices at fixed_positions (k, 3), improving `start` by local/global iterations."""
        positions = np.array(start, dtype=float)
        positions[self.fixed] = fixed_positions
        if self._lu is None:
            return positions
        for _ in range(iterations):
            R = self.rotations(positions)
            target = np.einsum("fab,ftb->fta", R[self.faces].mean(axis=1), self.rest_edges)  # the triangle's mean rotation applied to its edges
            rhs = self.edge_sum @ (3 * self.weights[..., None] * target).reshape(-1, 3) + self.bending * (self._bending_matrix @ self._rest)
            positions[self.unknown] = self._lu.solve(rhs[self.unknown] - self._to_fixed @ fixed_positions)
        return positions

    def energy(self, positions: np.ndarray) -> float:
        """The ARAP energy of the positions, with the best rotation of every vertex."""
        R = self.rotations(positions)
        deformed = positions[self.edge_j] - positions[self.edge_k]
        rotated = np.einsum("fiab,ftb->fita", R[self.faces], self.rest_edges)  # (triangle, vertex of it, edge, 3)
        return float((self.weights[:, None, :] * ((deformed[:, None] - rotated) ** 2).sum(-1)).sum())
