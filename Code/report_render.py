"""Shared pieces of the 3D report figures: the camera, the lift that keeps one surface from hiding another, and saving.

Used by report_figures/forward_example.py and report_figures/backward_example.py.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def look(plotter, elevation: float, rotation: float = 0.0) -> None:
    """Point the camera from the isometric side (azimuth 45 degrees) at elevation degrees above the sheet, z up, and fit the scene.

    rotation: degrees the sheet appears turned counter-clockwise about z, seen from above (the camera turns the other way)."""
    plotter.view_isometric()
    camera = plotter.camera
    focal = np.array(camera.focal_point)
    offset = np.array(camera.position) - focal
    azimuth, elevation = np.arctan2(offset[1], offset[0]) - np.radians(rotation), np.radians(elevation)
    camera.position = focal + np.linalg.norm(offset) * np.array([np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])
    camera.up = (0.0, 0.0, 1.0)
    plotter.reset_camera()


def no_overlap_lift(camera, upper: np.ndarray, lower: np.ndarray, column_width: float) -> float:
    """The smallest lift in z at which the upper points hide none of the lower ones, seen through the parallel camera.

    In screen coordinates (right, up) a lift dz moves a surface up by dz * up_z; in every screen column (column_width
    wide, in the sheet's units) the lowest point of the upper surface must come above the highest point of the lower one.
    """
    direction = np.array(camera.focal_point) - np.array(camera.position)
    direction /= np.linalg.norm(direction)
    up = np.array(camera.up) - np.dot(camera.up, direction) * direction
    up /= np.linalg.norm(up)
    right = np.cross(direction, up)
    columns = [np.floor(p @ right / column_width).astype(int) for p in (upper, lower)]
    overlap = max((lower[columns[1] == c] @ up).max() - (upper[columns[0] == c] @ up).min() for c in np.intersect1d(*columns))
    return max(overlap, 0.0) / up[2]


def longest_edge(vertices: np.ndarray, faces: np.ndarray) -> float:
    edges = vertices[faces] - vertices[np.roll(faces, 1, axis=1)]
    return float(np.linalg.norm(edges, axis=2).max())


def save_render(stem: Path, image: np.ndarray, width: float, margin: float, dpi: int) -> None:
    """Crop the white border of a rendered image, add a white margin (a fraction of the content's width) and save
    stem.png (at dpi) and stem.pdf (the image at width inches, at its own resolution)."""
    content = np.argwhere((image < 255).any(axis=2))  # every pixel that is not pure white stays
    (top, left), (bottom, right) = content.min(0), content.max(0) + 1
    pad = int(round(margin * (right - left)))
    image = np.pad(image[top:bottom, left:right], ((pad, pad), (pad, pad), (0, 0)), constant_values=255)
    plt.imsave(stem.with_suffix(".png"), image, dpi=dpi)
    fig = plt.figure(figsize=(width, width * image.shape[0] / image.shape[1]))
    fig.add_axes((0, 0, 1, 1)).imshow(image, interpolation="none")
    fig.axes[0].set_axis_off()
    fig.savefig(stem.with_suffix(".pdf"), dpi=image.shape[1] / width)
    plt.close(fig)
