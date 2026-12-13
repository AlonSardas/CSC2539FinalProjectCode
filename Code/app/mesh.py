from dataclasses import dataclass

import numpy as np


@dataclass
class GridMesh:
    """A flat triangle mesh of a stitch grid, each stitch refined to a refine x refine sub-grid.

    vertices:      (n, 3) positions in the x, y plane; vertex (row, column) has index row * (nx + 1) + column
    faces:         (m, 3) vertex indices, counter-clockwise seen from +z
    stitch_lines:  (k, 2) vertex pairs: the mesh edges that lie on the borders between stitches
    boundary:      the vertices on the four outer edges of the sheet
    border_lines:  (k, 2) vertex pairs: the mesh edges along the four outer edges
    """

    vertices: np.ndarray
    faces: np.ndarray
    stitch_lines: np.ndarray
    boundary: np.ndarray
    border_lines: np.ndarray


def grid_mesh(stitches: tuple[int, int] = (10, 10), stitch_size: tuple[float, float] = (1.4, 1.2), refine: int = 5) -> GridMesh:
    """The mesh of Nx x Ny stitches of size (dx, dy), every stitch split into refine x refine quads and each quad into two
    triangles (the diagonal alternates from quad to quad, so the triangulation has no preferred direction).
    """
    Nx, Ny = stitches
    dx, dy = stitch_size
    nx, ny = Nx * refine, Ny * refine
    X, Y = np.meshgrid(np.linspace(0, Nx * dx, nx + 1), np.linspace(0, Ny * dy, ny + 1))
    vertices = np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], axis=1)

    index = np.arange((nx + 1) * (ny + 1)).reshape(ny + 1, nx + 1)
    lower_left, lower_right, upper_right, upper_left = index[:-1, :-1], index[:-1, 1:], index[1:, 1:], index[1:, :-1]
    along_main = (np.add.outer(np.arange(ny), np.arange(nx)) % 2 == 0)[..., None]  # which diagonal this quad is cut along
    first = np.where(along_main, np.stack([lower_left, lower_right, upper_right], -1), np.stack([lower_left, lower_right, upper_left], -1))
    second = np.where(along_main, np.stack([lower_left, upper_right, upper_left], -1), np.stack([lower_right, upper_right, upper_left], -1))
    faces = np.concatenate([first.reshape(-1, 3), second.reshape(-1, 3)])

    vertical = [np.stack([index[:-1, column], index[1:, column]], axis=1) for column in range(0, nx + 1, refine)]
    horizontal = [np.stack([index[row, :-1], index[row, 1:]], axis=1) for row in range(0, ny + 1, refine)]
    border = np.unique(np.concatenate([index[0], index[-1], index[:, 0], index[:, -1]]))
    around = [np.stack([line[:-1], line[1:]], axis=1) for line in (index[0], index[-1], index[:, 0], index[:, -1])]
    return GridMesh(vertices, faces, np.concatenate(vertical + horizontal), border, np.concatenate(around))
