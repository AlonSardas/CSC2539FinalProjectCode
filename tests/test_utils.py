import ast
from pathlib import Path

import numpy as np

from neuralstitches.utils.geometryutils import align_rigidly, rigid_transform

UTILS = Path(__file__).resolve().parent.parent / "Code" / "utils"


def test_utils_import_no_project_code():
    # utils are generic helpers: they may use the standard library and third-party packages, never the project
    for path in UTILS.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                assert node.level == 0, f"{path.name} has a relative import (project code)"
                assert not (node.module or "").startswith("neuralstitches"), path.name
            elif isinstance(node, ast.Import):
                assert not any(alias.name.startswith("neuralstitches") for alias in node.names), path.name


def test_align_rigidly_undoes_a_rotation_and_a_shift_but_keeps_the_shape():
    rng = np.random.default_rng(0)
    reference = rng.normal(size=(30, 3))
    angle = 0.7
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    moved = reference @ rotation.T + np.array([3.0, -2.0, 5.0])
    aligned = align_rigidly(moved, reference)
    assert np.allclose(aligned, reference - reference.mean(0), atol=1e-10)
    # a different shape stays different: distances between points are unchanged by the alignment
    other = rng.normal(size=(30, 3))
    assert np.allclose(np.linalg.norm(align_rigidly(other, reference)[0] - align_rigidly(other, reference)[1]), np.linalg.norm(other[0] - other[1]))


def test_rigid_transform_recovers_the_motion_and_never_reflects():
    rng = np.random.default_rng(1)
    points = rng.normal(size=(40, 3))
    angle = 1.1
    rotation = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]])
    shift = np.array([2.0, -1.0, 0.5])
    found_rotation, found_shift = rigid_transform(points, points @ rotation.T + shift)
    assert np.allclose(found_rotation, rotation) and np.allclose(found_shift, shift)
    assert np.isclose(np.linalg.det(rigid_transform(points, points * [1, 1, -1])[0]), 1.0)  # a mirrored copy: still a rotation
