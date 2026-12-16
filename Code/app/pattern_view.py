import numpy as np
from matplotlib import colormaps
from qtpy import QtCore, QtGui, QtWidgets


class PatternView(QtWidgets.QWidget):
    """A grid of stitch values as a heatmap with the colours of the pattern viewers (coolwarm: low blue, high red), and a colour bar.

    By default the values are a stitch pattern from -1 (purl, blue) to +1 (knit, red). With another value_range and tick_labels
    the same widget shows any per-stitch quantity. Row 0 is at the bottom, as the y axis of the 3D view. Every cell is a stitch,
    drawn with the size ratio dx : dy.
    """

    KNIT_PURL = ("+1  knit", "0", "-1  purl")
    cell_picked = QtCore.Signal(int, int)  # (row, column) of the cell under the mouse while the left button is down; only if paintable
    stroke_started = QtCore.Signal()  # the left button went down: a new click or drag begins; only if paintable

    def __init__(self, pattern: np.ndarray, stitch_size: tuple[float, float] = (1.4, 1.2), value_range: tuple[float, float] = (-1.0, 1.0),
                 tick_labels: tuple[str, str, str] = KNIT_PURL, parent=None):
        super().__init__(parent)
        self.pattern = np.asarray(pattern, dtype=float)
        self.stitch_size, self.value_range, self.tick_labels = stitch_size, value_range, tick_labels
        self.marks: np.ndarray | None = None  # (Ny, Nx) bool: the cells that get a black X
        self.outside_colors: tuple[str, str] | None = None  # colours of the values above the range and below it, instead of the end colours
        self.paintable = False  # True: left-click and drag over the cells emit cell_picked
        self.setMinimumSize(260, 200)

    def set_pattern(self, pattern: np.ndarray, value_range: tuple[float, float] | None = None, tick_labels: tuple[str, str, str] | None = None,
                    marks: np.ndarray | None = None) -> None:
        self.pattern = np.asarray(pattern, dtype=float)
        self.marks = None if marks is None else np.asarray(marks, dtype=bool)
        self.value_range = value_range or self.value_range
        self.tick_labels = tick_labels or self.tick_labels
        self.update()

    def color(self, value: float) -> QtGui.QColor:
        """The colour of a value: coolwarm over the value range, values outside it clipped."""
        low, high = self.value_range
        if self.outside_colors is not None and (value > high + 1e-9 or value < low - 1e-9):
            return QtGui.QColor(self.outside_colors[0] if value > high else self.outside_colors[1])
        r, g, b, _ = colormaps["coolwarm"](float(np.clip((value - low) / (high - low), 0, 1)))
        return QtGui.QColor.fromRgbF(r, g, b)

    def color_at(self, row: int, column: int) -> QtGui.QColor:
        return self.color(self.pattern[row, column])

    def _grid_rect(self) -> QtCore.QRectF:
        """The largest rectangle with the proportions of the sheet that fits in the area left of the colour bar."""
        Ny, Nx = self.pattern.shape
        width, height = Nx * self.stitch_size[0], Ny * self.stitch_size[1]
        area = QtCore.QRectF(14, 14, self.width() - 100, self.height() - 28)
        scale = min(area.width() / width, area.height() / height)
        return QtCore.QRectF(area.left(), area.top(), width * scale, height * scale)

    def cell_at(self, x: float, y: float) -> tuple[int, int] | None:
        """(row, column) of the cell at the widget position (x, y), None outside the grid; row 0 is at the bottom."""
        Ny, Nx = self.pattern.shape
        grid = self._grid_rect()
        if not grid.contains(QtCore.QPointF(x, y)):
            return None
        column = min(int((x - grid.left()) / grid.width() * Nx), Nx - 1)
        row = min(int((grid.bottom() - y) / grid.height() * Ny), Ny - 1)
        return row, column

    def _pick(self, event) -> None:
        if self.paintable and event.buttons() & QtCore.Qt.LeftButton:
            cell = self.cell_at(event.pos().x(), event.pos().y())
            if cell is not None:
                self.cell_picked.emit(*cell)

    def mousePressEvent(self, event) -> None:
        if self.paintable and event.button() == QtCore.Qt.LeftButton:
            self.stroke_started.emit()
        self._pick(event)

    def mouseMoveEvent(self, event) -> None:
        self._pick(event)

    def paintEvent(self, _event) -> None:
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, False)
        Ny, Nx = self.pattern.shape
        grid = self._grid_rect()
        cell_w, cell_h = grid.width() / Nx, grid.height() / Ny
        painter.setPen(QtGui.QPen(QtGui.QColor("#ffffff"), 1))
        for row in range(Ny):
            for column in range(Nx):
                cell = QtCore.QRectF(grid.left() + column * cell_w, grid.bottom() - (row + 1) * cell_h, cell_w, cell_h)  # row 0 at the bottom
                painter.setBrush(self.color_at(row, column))
                painter.drawRect(cell)
                if self.marks is not None and self.marks[row, column]:  # a black X: this cell is flagged
                    painter.save()
                    painter.setPen(QtGui.QPen(QtGui.QColor("#111111"), 2))
                    inset = 0.18
                    a = cell.adjusted(cell_w * inset, cell_h * inset, -cell_w * inset, -cell_h * inset)
                    painter.drawLine(a.topLeft(), a.bottomRight())
                    painter.drawLine(a.bottomLeft(), a.topRight())
                    painter.restore()
        painter.setPen(QtGui.QPen(QtGui.QColor("#1b2a41"), 2))
        painter.setBrush(QtCore.Qt.NoBrush)
        painter.drawRect(grid)
        label_height = 22
        bar = QtCore.QRectF(grid.right() + 24, grid.top() + label_height, 20, grid.height() - 2 * label_height)  # room above and below for the end labels
        gradient = QtGui.QLinearGradient(bar.bottomLeft(), bar.topLeft())
        for stop in np.linspace(0, 1, 9):
            gradient.setColorAt(stop, self.color(self.value_range[0] + stop * (self.value_range[1] - self.value_range[0])))
        painter.setBrush(gradient)
        painter.setPen(QtGui.QPen(QtGui.QColor("#1b2a41"), 2))
        painter.drawRect(bar)
        painter.setPen(QtGui.QColor("#1b2a41"))
        high, middle, low = self.tick_labels
        width = self.width() - grid.right() - 8
        text_box = QtCore.QRectF(grid.right() + 4, 0, width, label_height)
        painter.drawText(text_box.translated(0, bar.top() - label_height), QtCore.Qt.AlignHCenter | QtCore.Qt.AlignBottom, high)  # the high end above the bar
        painter.drawText(text_box.translated(0, bar.bottom() + 2), QtCore.Qt.AlignHCenter | QtCore.Qt.AlignTop, low)  # the low end below it
        painter.drawLine(QtCore.QPointF(bar.right(), bar.center().y()), QtCore.QPointF(bar.right() + 5, bar.center().y()))
        painter.drawText(QtCore.QPointF(bar.right() + 8, bar.center().y() + 4), middle)
