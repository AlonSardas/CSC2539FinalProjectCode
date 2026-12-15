import numpy as np
import torch

from neuralstitches.app.backprop import PatternUpdate, describe_update
from neuralstitches.app.mesh import grid_mesh
from neuralstitches.app.session import DeformSession
from neuralstitches.app.tracking import Deformation, DeformationTracker
from neuralstitches.network import DisplacementMLP


def make(size=3, seed=0, regularization=1e-6):
    torch.manual_seed(seed)
    model = DisplacementMLP(pattern_dim=size * size, domain_size=(size * 1.4, size * 1.2), zero_last_layer=False).double()
    with torch.no_grad():  # a fresh network ignores the pattern (those weights start at zero); a trained one does not
        model.hidden[0].weight[:, 2:].normal_(0, 0.6)
    mesh = grid_mesh(stitches=(size, size), refine=2)
    pattern = np.random.default_rng(seed).uniform(-0.5, 0.5, (size, size))
    return model, mesh, pattern, PatternUpdate(model, mesh.parameters, pattern, regularization)


def test_the_jacobian_is_the_derivative_of_the_network_and_backward_is_its_transpose():
    model, mesh, pattern, update = make()
    xy = torch.as_tensor(mesh.parameters)
    k, eps = 4, 1e-6
    s = torch.as_tensor(pattern).flatten().clone()
    plus, minus = s.clone(), s.clone()
    plus[k] += eps
    minus[k] -= eps
    with torch.no_grad():
        column = ((model(xy, plus) - model(xy, minus)) / (2 * eps)).numpy().reshape(-1)
    assert np.abs(column).max() > 1e-3 and np.allclose(update.jacobian[:, k], column, atol=1e-6)  # not trivially zero, and right
    u = np.random.default_rng(1).normal(size=(len(mesh.vertices), 3))
    assert np.allclose(update.backward(u).reshape(-1), update.jacobian.T @ u.reshape(-1))  # autograd's backward pass is J^T u


def test_dp_reproduces_a_displacement_that_the_pattern_can_make():
    # u = J dp0 for a dp0 along the directions the network responds to: solving for dp gives back dp0
    _, mesh, _, update = make(regularization=1e-10)
    U, s, Vt = np.linalg.svd(update.jacobian, full_matrices=False)
    dp0 = Vt[:4].T @ np.array([0.3, -0.2, 0.1, 0.25])  # in the span of the four strongest directions
    u = (update.jacobian @ dp0).reshape(-1, 3)
    assert np.allclose(update.solve(u).reshape(-1), dp0, atol=1e-5)
    assert np.allclose(update.jacobian @ update.solve(u).reshape(-1), u.reshape(-1), atol=1e-6)  # and its first-order surface change is u


def test_the_linearization_is_accurate_for_small_changes_of_the_pattern():
    model, mesh, pattern, update = make()
    xy = torch.as_tensor(mesh.parameters)
    direction = np.random.default_rng(2).normal(size=pattern.size)
    errors = []
    for scale in (0.1, 0.01):
        dp = scale * direction
        with torch.no_grad():
            exact = (model(xy, torch.as_tensor(pattern.flatten() + dp)) - model(xy, torch.as_tensor(pattern.flatten()))).numpy().reshape(-1)
        errors.append(np.linalg.norm(exact - update.jacobian @ dp) / np.linalg.norm(update.jacobian @ dp))
    assert errors[1] < 0.2 * errors[0] and errors[1] < 0.05  # the relative error falls with the size of the change


def test_changes_add_up_and_a_reset_brings_the_total_back_to_zero():
    model, mesh, pattern, update = make(size=4)
    session = DeformSession(mesh, anchors=3)
    tracker = DeformationTracker(session)
    tracker.listeners.append(update)
    called, steps = [], []
    update.listeners.append(called.append)
    update.listeners.append(lambda u: steps.append(u.last.copy()))
    session.begin_drag(len(mesh.vertices) // 2)
    for height in (0.1, 0.2, 0.3):
        session.drag([0, 0, height])
    session.end_drag()
    assert len(called) == 3 and np.abs(update.total).max() > 1e-6
    assert np.allclose(update.total, sum(steps)) and np.allclose(update.suggested, pattern + update.total)
    assert "backward" in describe_update(update) and 0 <= update.fit <= 1
    session.reset()
    assert np.abs(update.total).max() < 1e-9
    assert update.fit is None and "back at the start" in describe_update(update)  # the printer must cope with no fit after a reset


def test_every_step_linearizes_at_the_current_suggested_pattern():
    model, mesh, pattern, update = make(regularization=1e-6)
    xy = torch.as_tensor(mesh.parameters)
    at = lambda p: torch.func.jacfwd(lambda s: model(xy, s))(torch.as_tensor(p).flatten()).detach().numpy().reshape(-1, p.size)
    start_jacobian = update.jacobian.copy()
    u = np.random.default_rng(3).normal(scale=0.05, size=(len(mesh.vertices), 3))
    expected_first = np.linalg.solve(start_jacobian.T @ start_jacobian + 1e-6 * np.eye(pattern.size), start_jacobian.T) @ u.reshape(-1)
    update(Deformation("drag", [0], u))
    assert np.allclose(update.last.reshape(-1), expected_first)  # the first step uses J at the start pattern
    assert np.allclose(update.jacobian, at(update.suggested)) and not np.allclose(update.jacobian, start_jacobian)
    before = update.jacobian.copy()
    update(Deformation("drag", [0], u))
    expected_second = np.linalg.solve(before.T @ before + 1e-6 * np.eye(pattern.size), before.T) @ u.reshape(-1)
    assert np.allclose(update.last.reshape(-1), expected_second)  # the second uses J where the first step ended
    assert np.allclose(update.linear, start_jacobian @ expected_first + before @ expected_second)  # fit's first-order change is the steps' sum


def test_fit_says_how_much_of_the_displacement_the_pattern_can_produce():
    _, mesh, _, update = make(regularization=1e-10)
    assert update.fit is None  # nothing changed yet
    U, s, Vt = np.linalg.svd(update.jacobian, full_matrices=False)
    reachable = (U[:, 0] * s[0]).reshape(-1, 3)  # a displacement the pattern can make
    update(Deformation("drag", [0], reachable))
    assert update.fit > 0.999
    unreachable = np.linalg.svd(update.jacobian, full_matrices=True)[0][:, -1].reshape(-1, 3)  # orthogonal to everything J can make
    fresh = PatternUpdate(update.model, mesh.parameters, update.start, 1e-10)
    fresh(Deformation("drag", [0], unreachable))
    assert fresh.fit < 0.05


def test_the_prediction_is_the_network_on_the_suggested_pattern_and_the_actual_fit_uses_it():
    from neuralstitches.app.network_surface import predicted_positions

    model, mesh, pattern, update = make(regularization=1e-10)
    assert np.allclose(update.prediction, update.start_surface) and update.actual_fit is None  # nothing changed yet
    _, _, Vt = np.linalg.svd(update.jacobian, full_matrices=False)
    dp0 = 0.02 * (Vt[:3].T @ np.array([1.0, -1.0, 0.5]))  # a small change along strong directions
    xy = torch.as_tensor(mesh.parameters)
    with torch.no_grad():
        u = (model(xy, torch.as_tensor(pattern.flatten() + dp0)) - model(xy, torch.as_tensor(pattern.flatten()))).numpy()
    update(Deformation("drag", [0], u))
    assert np.allclose(update.prediction, predicted_positions(model, mesh.parameters, update.suggested))
    assert update.fit > 0.99 and update.actual_fit > 0.99  # in the linear regime both say the pattern change reproduces it
