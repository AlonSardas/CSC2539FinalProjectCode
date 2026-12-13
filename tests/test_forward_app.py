import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
import torch

pytest.importorskip("pyvistaqt")

from qtpy import QtCore, QtTest, QtWidgets  # noqa: E402

from neuralstitches.app import common  # noqa: E402
from neuralstitches.app.forward_window import ForwardWindow  # noqa: E402
from neuralstitches.app.mesh import grid_mesh  # noqa: E402
from neuralstitches.app.pattern_view import PatternView  # noqa: E402
from neuralstitches.network import DisplacementMLP  # noqa: E402


@pytest.fixture(scope="module")
def application():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def click_cell(view: PatternView, row: int, column: int) -> None:
    grid = view._grid_rect()
    Ny, Nx = view.pattern.shape
    position = QtCore.QPoint(int(grid.left() + (column + 0.5) * grid.width() / Nx), int(grid.bottom() - (row + 0.5) * grid.height() / Ny))
    QtTest.QTest.mouseClick(view, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, position)


def test_a_click_finds_the_cell_with_row_zero_at_the_bottom(application):
    view = PatternView(np.zeros((4, 6)))
    view.resize(500, 400)
    grid = view._grid_rect()
    assert view.cell_at(grid.left() + 1, grid.bottom() - 1) == (0, 0)
    assert view.cell_at(grid.right() - 1, grid.top() + 1) == (3, 5)
    assert view.cell_at(grid.left() - 5, grid.top()) is None


def test_painting_knit_purl_and_a_value_changes_the_pattern_and_the_surface(application):
    torch.manual_seed(0)
    model = DisplacementMLP(pattern_dim=9, domain_size=(3 * 1.4, 3 * 1.2), zero_last_layer=False).double()
    with torch.no_grad():
        model.hidden[0].weight[:, 2:].normal_(0, 0.6)  # a fresh network ignores the pattern
    window = ForwardWindow(model, grid_mesh((3, 3), (1.4, 1.2), 2), (3, 3), (1.4, 1.2), [])
    window.show()
    before = window.view.surface.points.copy()
    click_cell(window.heatmap, 1, 2)
    assert window.pattern[1, 2] == 1.0 and np.count_nonzero(window.pattern) == 1  # knit is the default brush
    assert not np.allclose(window.view.surface.points, before)  # the network was asked again
    window.modes["purl"].setChecked(True)
    click_cell(window.heatmap, 0, 0)
    assert window.pattern[0, 0] == -1.0
    window.value_box.setValue(0.4)  # choosing a value switches to the value brush
    click_cell(window.heatmap, 2, 2)
    assert window.modes["value"].isChecked() and window.pattern[2, 2] == pytest.approx(0.4)
    window.value_box.setValue(3.0)
    click_cell(window.heatmap, 2, 0)
    assert window.heatmap.marks[2, 0] and "outside" in window.range_label.text()  # beyond the range the network was trained on
    window.clear()
    assert not window.pattern.any()
    window.close()


def test_the_check_button_saves_the_pattern_and_starts_check_app(monkeypatch, tmp_path):
    started = []
    monkeypatch.setattr(common.subprocess, "Popen", lambda command: started.append(command))
    pattern = np.array([[1.0, -1.0], [0.5, 0.0]])
    path = common.start_check_window(pattern, common.check_options("some/run", (1.4, 1.2), 5))
    assert np.array_equal(np.load(path), pattern)
    assert started[0][1:4] == ["-m", "neuralstitches.app.check_app", str(path)]
    assert started[0][4:] == ["--run", "some/run", "--stitch-size", "1.4", "1.2", "--snapshot", "5"]
