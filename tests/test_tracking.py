import numpy as np

from neuralstitches.app.mesh import grid_mesh
from neuralstitches.app.session import DeformSession
from neuralstitches.app.tracking import DeformationTracker, describe


def make(anchors=3):
    mesh = grid_mesh(stitches=(4, 4), refine=2)
    session = DeformSession(mesh, anchors=anchors)
    tracker = DeformationTracker(session)
    seen = []
    tracker.listeners.append(seen.append)
    return mesh, session, tracker, seen


def test_every_drag_step_reports_the_difference_to_the_previous_positions():
    mesh, session, tracker, seen = make()
    vertex = len(mesh.vertices) // 2
    session.begin_drag(vertex)
    before = session.positions.copy()
    session.drag([0, 0, 0.5])
    assert len(seen) == 1 and seen[0].event == "drag" and seen[0].vertices == [vertex]
    assert np.allclose(seen[0].u, session.positions - before)
    assert np.allclose(seen[0].u[vertex], [0, 0, 0.5])  # the dragged handle moved by exactly the drag
    mid = session.positions.copy()
    session.drag([0, 0, 0.7])
    assert np.allclose(seen[1].u, session.positions - mid) and np.allclose(seen[1].u[vertex], [0, 0, 0.2])  # a small step, not the total


def test_the_reported_fields_add_up_to_the_displacement_from_the_rest_shape():
    mesh, session, tracker, seen = make()
    session.begin_drag(len(mesh.vertices) // 2)
    for height in (0.2, 0.5, 0.9):
        session.drag([0, 0, height])
    session.end_drag()
    session.remove(len(mesh.vertices) // 2)
    assert np.allclose(sum(d.u for d in seen), tracker.total) and np.allclose(tracker.total, session.positions - mesh.vertices)
    assert [d.event for d in seen] == ["drag", "drag", "drag", "remove"]


def test_changes_that_move_nothing_are_not_reported_and_the_other_events_are():
    mesh, session, tracker, seen = make()
    session.toggle_pin(0)  # an anchor already there: removed -> the surface relaxes (nothing was deformed: no field)
    count = len(seen)
    session.begin_drag(len(mesh.vertices) // 2)
    session.end_drag()  # just grabbing and letting go
    assert len(seen) == count
    session.begin_drag(len(mesh.vertices) // 2)
    session.drag([0, 0, 1.0])
    session.end_drag()
    session.set_bending(5.0)
    session.reset()
    assert [d.event for d in seen[count:]] == ["drag", "bending", "reset"]
    assert np.allclose(tracker.total, 0)  # after the reset the surface is at rest again


def test_the_summary_line_names_the_vertices_and_the_biggest_displacement():
    mesh, session, tracker, seen = make()
    session.begin_drag(len(mesh.vertices) // 2)
    session.drag([0, 0, 0.5])
    text = describe(seen[-1], mesh.vertices)
    assert "drag" in text and f"vertex {len(mesh.vertices) // 2}" in text and "+0.5000" in text and "max |u| 0.5000" in text
