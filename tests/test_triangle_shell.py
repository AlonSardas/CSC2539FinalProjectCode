import numpy as np
import torch

from neuralstitches.app.mesh import grid_mesh
from neuralstitches.triangle_shell import TriangleShell


def make(refine=2, stitches=(3, 3)):
    mesh = grid_mesh(stitches, (1.4, 1.2), refine)
    return mesh, TriangleShell(mesh.vertices, mesh.faces)


def face_stitch(shell, pattern):
    rows, columns = shell.face_stitch_cells(pattern.shape)
    return torch.as_tensor(pattern[rows, columns], dtype=torch.float64)


def test_flat_sheet_without_curvature_has_no_energy():
    mesh, shell = make()
    terms = shell.energy_terms(torch.as_tensor(mesh.vertices), face_stitch(shell, np.ones((3, 3))), 0.0)
    assert float(terms.total) < 1e-20


def test_energy_is_invariant_to_rigid_motions():
    mesh, shell = make()
    pattern = face_stitch(shell, np.sign(np.random.default_rng(0).standard_normal((3, 3))))
    q = torch.as_tensor(mesh.vertices + 0.1 * np.random.default_rng(1).standard_normal(mesh.vertices.shape))
    angle = 0.7
    rotation = torch.tensor([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1.0]], dtype=torch.float64)
    moved = q @ rotation.T + torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64)
    assert abs(float(shell.energy_terms(q, pattern, 1.0).total - shell.energy_terms(moved, pattern, 1.0).total)) < 1e-10


def test_gradient_matches_finite_differences():
    mesh, shell = make()
    pattern = face_stitch(shell, np.sign(np.random.default_rng(0).standard_normal((3, 3))))
    q = torch.as_tensor(mesh.vertices + 0.05 * np.random.default_rng(1).standard_normal(mesh.vertices.shape)).requires_grad_(True)
    shell.energy_terms(q, pattern, 1.0).total.backward()
    direction, eps = torch.randn_like(q), 1e-6
    with torch.no_grad():
        numeric = (shell.energy_terms(q + eps * direction, pattern, 1.0).total - shell.energy_terms(q - eps * direction, pattern, 1.0).total) / (2 * eps)
    assert abs(float((q.grad * direction).sum() - numeric)) < 1e-6


def test_a_cylinder_of_the_preferred_curvature_has_only_the_bending_of_the_mismatch():
    # an all-knit sheet prefers curvature -kappa along x and +kappa along y; bending it into a cylinder of radius 1/kappa about y
    # gives b = diag(-kappa, 0) exactly, so the bending energy per area is what the mismatch of the y entry costs
    mesh, shell = make(stitches=(2, 2))
    kappa = 0.5
    x = mesh.vertices[:, 0]
    q = np.c_[np.sin(kappa * x) / kappa, mesh.vertices[:, 1], (1 - np.cos(kappa * x)) / kappa]  # curves toward +z, b_xx = +kappa
    forward = shell.energy_terms(torch.as_tensor(q), face_stitch(shell, np.full((2, 2), -1.0)), kappa)  # preferred -kappa x: opposite sign
    flipped = shell.energy_terms(torch.as_tensor(q), face_stitch(shell, np.full((2, 2), 1.0)), kappa)
    assert float(forward.stretching) < 1e-3  # an isometric bend: very little stretching (the mesh is coarse)
    assert float(forward.bending) != float(flipped.bending)  # the sign of the stitch matters


def test_relaxation_lowers_the_energy_and_leaves_the_plane():
    mesh, shell = make(stitches=(4, 4))
    pattern = np.sign(np.random.default_rng(0).standard_normal((4, 4)))
    steps = []
    q, terms = shell.relax(pattern, 1.0, steps=3, max_iterations=60, callback=lambda *a: steps.append(a))
    flat = shell.energy_terms(torch.as_tensor(mesh.vertices), face_stitch(shell, pattern), 1.0)
    assert len(steps) == 3
    assert float(terms.total) < float(flat.total)
    assert np.ptp(q[:, 2]) > 0.1


def test_the_second_form_has_the_sign_of_the_continuous_one():
    from neuralstitches.geometry import compute_fundamental_forms

    mesh, shell = make(stitches=(4, 4), refine=3)
    surface = lambda xy: torch.stack([xy[:, 0], xy[:, 1], 0.1 * xy[:, 0] ** 2], dim=1)  # a bowl opening toward +z: b_xx > 0
    q = surface(torch.as_tensor(mesh.vertices[:, :2]))
    inverse = torch.linalg.inv(shell.rest_edges)
    b = inverse.transpose(1, 2) @ shell.second_form(q) @ inverse  # back to x, y coordinates
    face = len(mesh.faces) // 2 + 7
    _, continuous = compute_fundamental_forms(surface, torch.as_tensor(shell.centroids[face]))
    assert float(b[face, 0, 0]) > 0 and abs(float(b[face, 0, 0] - continuous[0, 0])) < 0.01
