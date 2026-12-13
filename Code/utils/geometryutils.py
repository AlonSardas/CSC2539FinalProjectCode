"""Generic geometry helpers on numpy arrays (nothing project specific)."""
import numpy as np


def rigid_transform(points: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The rotation R (3, 3) and translation t (3,) that best move (N, 3) points onto the (N, 3) reference.

    points @ R.T + t is the closest to the reference in the least-squares sense among rigid motions (Kabsch; a rotation,
    never a reflection).
    """
    centered_points, centered_reference = points - points.mean(0), reference - reference.mean(0)
    U, _, Vt = np.linalg.svd(centered_points.T @ centered_reference)
    rotation = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    return rotation, reference.mean(0) - points.mean(0) @ rotation.T


def align_rigidly(points: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """(N, 3) points rotated onto the reference as well as a rotation can, with their mean at the origin."""
    rotation, _ = rigid_transform(points, reference)
    return (points - points.mean(0)) @ rotation.T
