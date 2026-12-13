import numpy as np
import pytest

from neuralstitches.app.arap import Arap
from neuralstitches.app.mesh import grid_mesh
from neuralstitches.app.session import DeformSession


def rotation_z(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def test_grid_mesh_counts_orientation_and_stitch_lines():
    mesh = grid_mesh(stitches=(3, 2), stitch_size=(1.4, 1.2), refine=5)
    assert mesh.vertices.shape == ((15 + 1) * (10 + 1), 3)
    assert len(mesh.faces) == 2 * 15 * 10
    assert np.allclose(mesh.vertices.max(0), [3 * 1.4, 2 * 1.2, 0])
    corners = mesh.vertices[mesh.faces]
    assert (np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])[:, 2] > 0).all()  # all face up
    # the stitch lines: 4 vertical lines of 10 edges and 3 horizontal lines of 15 edges
    assert len(mesh.stitch_lines) == 4 * 10 + 3 * 15
    assert np.allclose(np.unique(np.diff(mesh.vertices[mesh.stitch_lines], axis=1).round(9)[:, 0, :2].sum(1)), [0.24, 0.28])


def test_a_rigid_pose_is_a_fixed_point_with_zero_energy():
    mesh = grid_mesh(stitches=(3, 3), refine=3)
    arap = Arap(mesh.vertices, mesh.faces)
    tilt = np.array([[1, 0, 0], [0, np.cos(0.4), -np.sin(0.4)], [0, np.sin(0.4), np.cos(0.4)]])
    moved = mesh.vertices @ (rotation_z(0.7) @ tilt).T + np.array([1.0, -2.0, 0.5])
    fixed = [0, 5, len(mesh.vertices) - 1]
    arap.set_fixed(fixed)
    assert arap.energy(moved) < 1e-12
    assert np.allclose(arap.solve(moved[fixed], moved, iterations=3), moved, atol=1e-9)


def test_more_iterations_lower_the_energy_and_a_shift_is_reached():
    mesh = grid_mesh(stitches=(3, 3), refine=3)
    arap = Arap(mesh.vertices, mesh.faces)
    fixed = [0, 5, len(mesh.vertices) - 1]
    arap.set_fixed(fixed)
    shift = np.array([1.0, -2.0, 0.5])
    energies = [arap.energy(arap.solve(mesh.vertices[fixed] + shift, mesh.vertices, iterations=n)) for n in (1, 5, 25, 100)]
    assert all(a >= b for a, b in zip(energies, energies[1:])) and energies[-1] < 1e-2 * energies[0]
    assert np.abs(arap.solve(mesh.vertices[fixed] + shift, mesh.vertices, iterations=400) - (mesh.vertices + shift)).max() < 2e-2  # converges slowly


def test_the_handles_end_up_exactly_at_their_targets_and_the_energy_goes_down():
    mesh = grid_mesh(stitches=(4, 4), refine=3)
    arap = Arap(mesh.vertices, mesh.faces)
    corner = len(mesh.vertices) - 1
    arap.set_fixed([0, corner])
    target = np.array([[0, 0, 0], mesh.vertices[corner] + [0, 0, 2.0]])
    one = arap.solve(target, mesh.vertices, iterations=1)
    many = arap.solve(target, mesh.vertices, iterations=15)
    assert np.allclose(many[[0, corner]], target)
    assert arap.energy(many) <= arap.energy(one) + 1e-12
    # the lifted corner pulls the sheet up; the sheet does not stretch much (ARAP keeps edges nearly rigid)
    edge = lambda p: np.linalg.norm(p[mesh.faces[:, 0]] - p[mesh.faces[:, 1]], axis=1)
    assert 0.8 < (edge(many) / edge(mesh.vertices)).min() and (edge(many) / edge(mesh.vertices)).max() < 1.25


def test_a_dense_solve_of_the_global_step_agrees_with_the_factored_one():
    mesh = grid_mesh(stitches=(2, 2), refine=2)
    arap = Arap(mesh.vertices, mesh.faces)
    arap.set_fixed([0, 3])
    targets = np.array([[0, 0, 0], [1.0, 2.0, 3.0]])
    positions = np.array(mesh.vertices)
    positions[[0, 3]] = targets
    R = arap.rotations(positions)
    rest = arap.rest_edges
    rhs = arap.edge_sum @ (3 * arap.weights[..., None] * np.einsum("fab,ftb->fta", R[arap.faces].mean(1), rest)).reshape(-1, 3)
    L = arap.system.toarray()
    u = arap.unknown
    expected = np.linalg.solve(L[np.ix_(u, u)], rhs[u] - L[np.ix_(u, [0, 3])] @ targets)
    assert np.allclose(arap.solve(targets, positions, iterations=1)[u], expected)


def test_arap_needs_a_constraint():
    mesh = grid_mesh(stitches=(2, 2), refine=2)
    with pytest.raises(ValueError):
        Arap(mesh.vertices, mesh.faces).set_fixed([])


def test_session_drag_creates_a_handle_that_stays_and_the_surface_follows():
    mesh = grid_mesh(stitches=(3, 3), refine=3)
    session = DeformSession(mesh)
    session.toggle_pin(0)  # the corner is pinned
    last = len(mesh.vertices) - 1
    assert session.begin_drag(last)
    session.drag([0, 0, 1.5])
    session.end_drag()
    assert np.allclose(session.positions[last], mesh.vertices[last] + [0, 0, 1.5])
    assert np.allclose(session.positions[0], mesh.vertices[0])
    middle = len(mesh.vertices) // 2
    assert session.positions[middle, 2] > 0.1  # the middle was pulled up with the corner
    energy_with_handle = session.arap.energy(session.positions)
    session.remove(last)  # the surface relaxes: its energy goes down (with one pinned corner it settles into a rigid copy)
    assert session.arap.energy(session.positions) < 0.1 * energy_with_handle
    assert session.begin_drag(0) and not session.handles[0].pinned  # a pinned handle can be dragged: it becomes an ordinary one


def test_a_group_of_handles_moves_together_by_the_same_translation():
    mesh = grid_mesh(stitches=(3, 3), refine=3)
    session = DeformSession(mesh)
    session.toggle_pin(0)
    members = [5, 6, 7]
    for vertex in members:
        session.toggle_pin(vertex)
    assert session.select_group(members + [40])  # vertex 40 has no handle: ignored
    assert 40 not in session.handles and all(session.handles[v].group is not None and not session.handles[v].pinned for v in members)
    assert session.begin_drag(6)
    session.drag([0.0, 0.0, 2.0])
    session.end_drag()
    for vertex in members:
        assert np.allclose(session.positions[vertex], mesh.vertices[vertex] + [0, 0, 2.0])
    session.remove(5)  # removing one member removes the whole group
    assert set(session.handles) == {0}


def test_a_group_needs_two_handles_and_a_group_left_with_one_is_dissolved():
    mesh = grid_mesh(stitches=(3, 3), refine=3)
    session = DeformSession(mesh)
    for vertex in (0, 5, 6, 7):
        session.toggle_pin(vertex)
    assert not session.select_group([5, 99, 100])  # a single handle in the box: nothing happens
    assert all(h.group is None for h in session.handles.values())
    assert session.select_group([5, 6, 7])
    old_group = session.handles[5].group
    assert session.select_group([7, 0])  # 7 moves to the new group, leaving 5 and 6 together
    assert session.handles[5].group == session.handles[6].group == old_group != session.handles[7].group
    assert session.select_group([6, 0])  # now 5 is alone in the old group: dissolved
    assert session.handles[5].group is None


def test_reset_restores_the_rest_shape():
    mesh = grid_mesh(stitches=(2, 2), refine=2)
    session = DeformSession(mesh)
    session.toggle_pin(0)
    session.begin_drag(8)
    session.drag([0, 0, 1])
    session.reset()
    assert np.allclose(session.positions, mesh.vertices) and not session.handles


def dihedral_degrees(positions, faces):
    """The angle between the normals of every pair of neighbouring triangles."""
    corners = positions[faces]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    edges = {}
    for f, tri in enumerate(faces):
        for a, b in ((0, 1), (1, 2), (2, 0)):
            edges.setdefault(tuple(sorted((tri[a], tri[b]))), []).append(f)
    pairs = np.array([v for v in edges.values() if len(v) == 2])
    return np.degrees(np.arccos((normals[pairs[:, 0]] * normals[pairs[:, 1]]).sum(1).clip(-1, 1)))


def test_the_bending_term_is_zero_for_a_rigid_pose_of_the_flat_sheet():
    mesh = grid_mesh(stitches=(3, 3), refine=3)
    arap = Arap(mesh.vertices, mesh.faces, bending=5.0)
    tilt = np.array([[1, 0, 0], [0, np.cos(0.4), -np.sin(0.4)], [0, np.sin(0.4), np.cos(0.4)]])
    moved = mesh.vertices @ (rotation_z(0.7) @ tilt).T + np.array([1.0, -2.0, 0.5])
    fixed = [0, 5, len(mesh.vertices) - 1]
    arap.set_fixed(fixed)
    assert np.allclose(arap.solve(moved[fixed], moved, iterations=3), moved, atol=1e-9)  # still a fixed point
    assert np.abs(arap._bending_matrix @ mesh.vertices).max() < 1e-9  # no curvature in the flat rest sheet


def test_bending_makes_the_lifted_sheet_smoother():
    mesh = grid_mesh(stitches=(6, 6), refine=3)
    nx = 6 * 3 + 1
    middle = (nx // 2) * nx + nx // 2
    fixed = [0, nx - 1, nx * (nx - 1), nx * nx - 1, middle]
    target = mesh.vertices[fixed].copy()
    target[-1, 2] = 3.0
    smooth = {}
    for bending in (0.0, 10.0):
        arap = Arap(mesh.vertices, mesh.faces, bending=bending)
        arap.set_fixed(fixed)
        smooth[bending] = np.percentile(dihedral_degrees(arap.solve(target, mesh.vertices, iterations=60), mesh.faces), 95)
    assert smooth[10.0] < 0.8 * smooth[0.0]


def test_changing_the_bending_of_a_session_deforms_the_surface_again():
    mesh = grid_mesh(stitches=(4, 4), refine=3)
    session = DeformSession(mesh, bending=0.0)
    session.toggle_pin(0)
    last = len(mesh.vertices) - 1
    session.begin_drag(last)
    session.drag([0, 0, 2.0])
    session.end_drag()
    before = session.positions.copy()
    session.set_bending(10.0)
    assert not np.allclose(session.positions, before)
    assert np.allclose(session.positions[last], mesh.vertices[last] + [0, 0, 2.0])  # the handle stays where it is


def test_anchors_are_evenly_spaced_on_the_four_edges_and_hold_the_sheet():
    mesh = grid_mesh(stitches=(4, 3), refine=2)
    anchors = mesh.anchor_vertices(5)
    assert len(anchors) == 4 * 5 - 4  # the four corners belong to two edges
    assert set(anchors) <= set(mesh.boundary.tolist())
    for corner in (0, 8, len(mesh.vertices) - 9, len(mesh.vertices) - 1):  # the corners of the 9 x 7 vertex grid
        assert corner in anchors
    assert len(mesh.anchor_vertices(0)) == 0
    session = DeformSession(mesh, anchors=5)
    assert session.has_anchors and set(session.handles) == set(anchors.tolist())
    assert all(h.pinned for h in session.handles.values())
    middle = len(mesh.vertices) // 2
    session.begin_drag(middle)
    session.drag([0, 0, 1.0])
    session.end_drag()
    assert np.allclose(session.positions[anchors], mesh.vertices[anchors])  # the anchors stayed at their rest positions
    assert session.positions[middle, 2] > 0.5
    # the edges between the anchors are free, so the sheet can bend there
    assert not np.allclose(session.positions[mesh.boundary], mesh.vertices[mesh.boundary])


def test_an_anchor_can_be_dragged_removed_and_put_back():
    mesh = grid_mesh(stitches=(3, 3), refine=2)
    session = DeformSession(mesh, anchors=3)
    anchor = int(mesh.anchor_vertices(3)[1])
    assert session.begin_drag(anchor)  # a pinned handle can be dragged: it becomes an ordinary handle
    session.drag([0, 0, 1.0])
    session.end_drag()
    assert not session.handles[anchor].pinned and np.allclose(session.positions[anchor], mesh.vertices[anchor] + [0, 0, 1.0])
    session.remove(anchor)
    assert anchor not in session.handles and not session.has_anchors
    session.set_anchors(True)  # put back where the vertex is now
    assert session.has_anchors and session.handles[anchor].pinned
    session.set_anchors(False)
    assert not session.handles
    session.set_anchors(True)
    session.begin_drag(len(mesh.vertices) // 2)
    session.drag([0, 0, 1.0])
    session.end_drag()
    session.remove(len(mesh.vertices) // 2)
    assert session.has_anchors and len(session.handles) == len(mesh.anchor_vertices(3))
    session.reset()
    assert session.has_anchors and np.allclose(session.positions, mesh.vertices)


def test_align_puts_a_rigidly_moved_surface_back_in_the_frame_of_the_rest_sheet():
    mesh = grid_mesh(stitches=(3, 3), refine=2)
    session = DeformSession(mesh)
    session.toggle_pin(0)
    tilt = np.array([[1, 0, 0], [0, np.cos(0.4), -np.sin(0.4)], [0, np.sin(0.4), np.cos(0.4)]])
    rotation, shift = rotation_z(0.7) @ tilt, np.array([3.0, -2.0, 1.0])
    session.positions = mesh.vertices @ rotation.T + shift
    session.handles[0].target = session.positions[0].copy()
    session.align()
    assert np.allclose(session.positions, mesh.vertices, atol=1e-9)
    assert np.allclose(session.handles[0].target, mesh.vertices[0], atol=1e-9)  # the handles moved along
    energy = session.arap.energy(session.positions)
    session.align()
    assert np.isclose(session.arap.energy(session.positions), energy)  # the energy does not see rigid motions


def test_mesh_boundary_is_the_four_outer_edges():
    mesh = grid_mesh(stitches=(2, 3), refine=2)
    nx, ny = 4, 6
    assert len(mesh.boundary) == 2 * (nx + ny)
    x, y = mesh.vertices[mesh.boundary, 0], mesh.vertices[mesh.boundary, 1]
    on_edge = np.isclose(x, 0) | np.isclose(x, 2 * 1.4) | np.isclose(y, 0) | np.isclose(y, 3 * 1.2)
    assert on_edge.all()


def test_changing_the_bending_right_after_a_click_that_made_a_handle_does_not_crash():
    mesh = grid_mesh(stitches=(3, 3), refine=2)
    session = DeformSession(mesh, anchors=3)
    session.begin_drag(len(mesh.vertices) // 2)  # a click: a new handle, no solve yet
    session.end_drag()
    session.set_bending(7.0)  # used to fail: the system was factored for one handle fewer
    assert len(session.handles) == len(mesh.anchor_vertices(3)) + 1


def test_the_z_only_drag_follows_the_mouse_along_the_picture_of_the_z_axis():
    from neuralstitches.app.view import height_for_mouse

    axis = np.array([0.0, 40.0])  # one unit of z is 40 pixels up on the screen
    assert height_for_mouse(axis, (0, 80)) == pytest.approx(2.0)
    assert height_for_mouse(axis, (500, 0)) == pytest.approx(0.0)  # sideways mouse movement does nothing
    assert height_for_mouse(np.array([0.0, 0.0]), (0, 100)) == pytest.approx(1.0)  # seen from straight above: the vertical movement counts


def test_the_camera_is_kept_off_the_vertical():
    import math

    import vtk

    from neuralstitches.app.view import keep_off_the_poles

    camera = vtk.vtkCamera()
    camera.SetFocalPoint(0, 0, 0)
    camera.SetViewUp(0, 0, 1)
    camera.SetPosition(0.2, 0, 10)  # almost straight above the focal point (1 degree from vertical)
    assert math.degrees(math.acos(abs(camera.GetDirectionOfProjection()[2]))) < 2
    keep_off_the_poles(camera)
    assert math.degrees(math.acos(abs(camera.GetDirectionOfProjection()[2]))) >= 2.9
    camera.SetPosition(10, 0, 5)  # an ordinary view stays as it is
    before = camera.GetPosition()
    keep_off_the_poles(camera)
    assert camera.GetPosition() == pytest.approx(before)
