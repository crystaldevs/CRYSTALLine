"""The Undo Tree panel: every step drawn as a tree, and a click to go back to any.

One node per step, joined to the step it came from, newest at the top. An undo
followed by a new change starts a branch in a column of its own, and the old
one stays: a click on any node goes back to it. The way from the first step to
the one on screen is drawn in the accent colour, the step itself larger.

:func:`describe` names a step from the two snapshots either side of it, so the
places that record steps need not say what they did.
"""

from __future__ import annotations

import time
from dataclasses import fields
from typing import Callable, Optional, Tuple

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QVBoxLayout, QWidget

# Display settings worth a name of their own; the rest are named from the field.
_DISPLAY_NAMES = {
    "atom_scale": "Atom size",
    "atom_radii": "Atomic radii",
    "atom_colors": "Element colours",
    "atom_opacity": "Atom opacity",
    "atom_label_size": "Label size",
    "atom_label_color": "Label colour",
    "bond_radius": "Bond thickness",
    "bond_tolerance": "Bond tolerance",
    "hydrogen_bond_width": "Hydrogen bond width",
    "cell_line_width": "Cell line width",
    "polyhedra_opacity": "Polyhedra opacity",
    "polyhedra_min_vertices": "Minimum coordination",
    "polyhedra_edge_width": "Polyhedra edge width",
    "background_color": "Background",
    "parallel_projection": "Projection",
    "sphere_detail": "Sphere detail",
    "surface_finish": "Finish",
    "light_direction": "Light direction",
    "silhouette_width": "Silhouette",
    "silhouette_color": "Silhouette colour",
    "adp_probability": "Ellipsoid probability",
    "adp_opacity": "Ellipsoid opacity",
    "adp_temperature_index": "Ellipsoid temperature",
    "mode_arrow_scale": "Arrow size",
}
_SHOWN_NAMES = {
    "show_atom_labels": "labels",
    "show_bonds": "bonds",
    "show_hydrogen_bonds": "hydrogen bonds",
    "show_cell": "cell",
    "show_lattice_vectors": "a/b/c axes",
    "show_orientation_axes": "x/y/z axes",
    "show_polyhedra": "polyhedra",
    "show_adp_ellipsoids": "ellipsoids",
    "show_mode_arrows": "mode arrows",
}


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def _display_change(before, after) -> Tuple[str, Optional[tuple]]:
    """The name of a display change, and the key that merges repeats of it."""
    changed = [f.name for f in fields(after) if getattr(before, f.name) != getattr(after, f.name)]
    if not changed:
        return "", None
    if len(changed) > 2:
        from crystalline.viz import styles

        if set(changed) <= set(styles.STYLE_FIELDS):
            key = styles.style_of(after)
            name = next((label for k, label, _ in styles.STYLES if k == key), styles.CUSTOM_LABEL)
            return f"Style: {name}", None
        return "Display settings", None
    names = []
    for name in changed:
        if name in _SHOWN_NAMES:
            names.append(("Show " if getattr(after, name) else "Hide ") + _SHOWN_NAMES[name])
        else:
            names.append(_DISPLAY_NAMES.get(name, name.replace("_", " ").capitalize()))
    return ", ".join(names), ("display", tuple(changed))


def describe(before, after) -> Tuple[str, Optional[tuple]]:
    """Name the step from snapshot ``before`` to ``after``: ``(label, merge key)``.

    The snapshots are the window's (see ``main_window._Snapshot``): the shown
    atoms, how they were derived, the display settings and the polyhedra chosen.
    """
    if before is None:
        return "Opened", None
    if tuple(before.supercell) != tuple(after.supercell):
        return "Supercell " + "×".join(str(int(n)) for n in after.supercell), None
    if before.view is not after.view:
        return f"{str(after.view.value).capitalize()} cell", None
    if bool(before.boundary) != bool(after.boundary):
        return ("Boundary atoms shown" if after.boundary else "Boundary atoms hidden"), None
    if before.source != after.source or before.unit_cell != after.unit_cell:
        return "Lattice parameters", None
    old, new = before.shown, after.shown
    if old is not None and new is not None and old != new:
        if len(new) > len(old):
            return f"Added {_plural(len(new) - len(old), 'atom')}", None
        if len(new) < len(old):
            return f"Deleted {_plural(len(old) - len(new), 'atom')}", None
        swapped = int(np.count_nonzero(old.numbers != new.numbers))
        if swapped:
            return f"Changed element of {_plural(swapped, 'atom')}", None
        moved = int(np.count_nonzero(np.linalg.norm(old.positions - new.positions, axis=1) > 1e-6))
        if moved:
            return f"Moved {_plural(moved, 'atom')}", None
        return "Cell", None
    if getattr(before, "centres", None) != getattr(after, "centres", None):
        centres = after.centres
        if centres is None:
            return "Polyhedra around all atoms", None
        return f"Polyhedra around {_plural(len(centres), 'atom')}", None
    if getattr(before, "display", None) is not None and getattr(after, "display", None) is not None:
        label, merge = _display_change(before.display, after.display)
        if label:
            return label, merge
    return "Change", None


class _Graph(QWidget):
    """The tree drawn: a node per step, a column per branch, newest at the top.

    The first line of changes takes the left-hand column. A branch, started
    by an undo and a new change, takes the leftmost column free over the rows
    it spans; a column comes free again above the last step drawn in it.
    """

    step_chosen = Signal(int)

    ROW = 26        # px per step
    LANE = 18       # px per column
    MARGIN = 12     # px around the drawing
    RADIUS = 4.5    # a step's node
    CURRENT = 6.5   # the node of the step on screen

    def __init__(self, parent=None, clock: Callable[[], float] = time.time) -> None:
        super().__init__(parent)
        self._clock = clock
        self._made = {}
        self._rows = []        # (step, lane), newest first
        self._lanes = 0
        self._current = None
        self._on_path = set()
        self.setMouseTracking(True)
        self._hover = None

    # ── layout ─────────────────────────────────────────────────────────
    def show_history(self, history) -> None:
        steps = list(history.steps())
        self._current = history.current
        self._on_path = {step.id for step in history.path()}
        # A line is a step and the first children after it. Each line takes
        # the lowest column free over the rows it spans, from the step it
        # branches off (where its edge leaves) to its last step.
        lane_of, spans = {}, []   # spans[column]: [(first row, last row), …]
        for step in sorted(steps, key=lambda s: s.id):
            parent = step.parent
            if parent is not None and parent.children[0] is step:
                lane_of[step.id] = lane_of[parent.id]
                continue
            last = step
            while last.children:
                last = last.children[0]
            span = (step.id if parent is None else parent.id, last.id)
            lane = next((column for column, taken in enumerate(spans)
                         if all(b < span[0] or span[1] < a for a, b in taken)), None)
            if lane is None:
                lane = len(spans)
                spans.append([])
            spans[lane].append(span)
            lane_of[step.id] = lane
        for step in steps:
            self._made.setdefault(step.id, self._clock())
        self._rows = [(step, lane_of[step.id]) for step in sorted(steps, key=lambda s: -s.id)]
        self._lanes = max(lane_of.values(), default=0) + 1
        self.setMinimumHeight(2 * self.MARGIN + self.ROW * len(self._rows))
        self.updateGeometry()
        self.update()

    def _centre(self, row: int, lane: int):
        from PySide6.QtCore import QPointF

        return QPointF(self.MARGIN + lane * self.LANE + self.LANE / 2,
                       self.MARGIN + row * self.ROW + self.ROW / 2)

    def row_of(self, step_id: int) -> Optional[int]:
        return next((i for i, (step, _) in enumerate(self._rows) if step.id == step_id), None)

    def sizeHint(self):
        from PySide6.QtCore import QSize

        return QSize(240, 2 * self.MARGIN + self.ROW * max(len(self._rows), 1))

    # ── drawing ────────────────────────────────────────────────────────
    def paintEvent(self, _event) -> None:
        from PySide6.QtCore import QPointF, QRectF
        from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
        from PySide6.QtWidgets import QApplication

        from crystalline.ui import theme

        palette = theme.active_palette(QApplication.instance())
        accent, text, muted = QColor(palette.accent), QColor(palette.text), QColor(palette.text_muted)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        index = {step.id: (row, lane) for row, (step, lane) in enumerate(self._rows)}

        if self._hover is not None and self._hover < len(self._rows):
            band = QColor(palette.accent_soft)
            painter.fillRect(QRectF(0, self.MARGIN + self._hover * self.ROW,
                                    self.width(), self.ROW), band)

        # Edges first, under the nodes: up from the parent, across, and up.
        for row, (step, lane) in enumerate(self._rows):
            if step.parent is None:
                continue
            prow, plane = index[step.parent.id]
            start, end = self._centre(prow, plane), self._centre(row, lane)
            on_path = step.id in self._on_path
            pen = QPen(accent if on_path else muted, 2.0 if on_path else 1.2)
            painter.setPen(pen)
            path = QPainterPath(start)
            if lane != plane:
                turn = start.y() - self.ROW / 2
                path.cubicTo(QPointF(start.x(), turn), QPointF(end.x(), start.y()),
                             QPointF(end.x(), turn))
            path.lineTo(end)
            painter.setBrush(Qt.NoBrush)
            painter.drawPath(path)

        label_x = self.MARGIN + self._lanes * self.LANE + 8
        font = QFont(self.font())
        bold = QFont(font)
        bold.setBold(True)
        metrics_width = self.width() - label_x - self.MARGIN
        for row, (step, lane) in enumerate(self._rows):
            centre = self._centre(row, lane)
            current = self._current is not None and step.id == self._current.id
            on_path = step.id in self._on_path
            if current:
                painter.setPen(QPen(accent, 2.0))
                painter.setBrush(accent)
                painter.drawEllipse(centre, self.CURRENT, self.CURRENT)
            elif on_path:
                painter.setPen(QPen(accent, 1.5))
                painter.setBrush(accent)
                painter.drawEllipse(centre, self.RADIUS, self.RADIUS)
            else:
                painter.setPen(QPen(muted, 1.5))
                painter.setBrush(QColor(palette.surface))
                painter.drawEllipse(centre, self.RADIUS, self.RADIUS)

            when = time.strftime("%H:%M", time.localtime(self._made.get(step.id, self._clock())))
            painter.setFont(font)
            painter.setPen(muted)
            time_width = painter.fontMetrics().horizontalAdvance(when)
            top = centre.y() - self.ROW / 2
            painter.drawText(QRectF(self.width() - self.MARGIN - time_width, top, time_width,
                                    self.ROW), Qt.AlignVCenter | Qt.AlignRight, when)
            painter.setFont(bold if current else font)
            painter.setPen(text if (current or on_path) else muted)
            room = max(metrics_width - time_width - 8, 10)
            label = painter.fontMetrics().elidedText(step.label, Qt.ElideRight, int(room))
            painter.drawText(QRectF(label_x, top, room, self.ROW),
                             Qt.AlignVCenter | Qt.AlignLeft, label)
        painter.end()

    # ── pointing ───────────────────────────────────────────────────────
    def _row_at(self, y: float) -> Optional[int]:
        row = int((y - self.MARGIN) // self.ROW)
        return row if 0 <= row < len(self._rows) and y >= self.MARGIN else None

    def mouseMoveEvent(self, event) -> None:
        row = self._row_at(event.position().y())
        if row != self._hover:
            self._hover = row
            if row is None:
                self.setToolTip("")
            else:
                step = self._rows[row][0]
                self.setToolTip(step.label)
            self.update()

    def leaveEvent(self, _event) -> None:
        self._hover = None
        self.update()

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.LeftButton:
            return
        row = self._row_at(event.position().y())
        if row is not None:
            self.step_chosen.emit(self._rows[row][0].id)


class HistoryPanel(QWidget):
    """The undo tree of the file on screen; a click on a step goes back to it."""

    step_chosen = Signal(int)

    def __init__(self, parent=None, *, clock: Callable[[], float] = time.time) -> None:
        super().__init__(parent)
        from PySide6.QtWidgets import QFrame, QScrollArea

        self._graph = _Graph(self, clock)
        self._graph.step_chosen.connect(self.step_chosen)
        self._scroll = QScrollArea(self)
        self._scroll.setWidget(self._graph)
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._scroll)

    def show_history(self, history) -> None:
        """Show ``history``'s steps, the current one marked and scrolled to."""
        self._graph.show_history(history)
        current = history.current
        if current is not None:
            row = self._graph.row_of(current.id)
            self._scroll.ensureVisible(0, int(self._graph._centre(row, 0).y()), 0, self._graph.ROW)

    def rows(self) -> list:
        """``(column, label, current)`` per row, newest first: what is drawn, for tests."""
        current = self._graph._current
        return [(lane, step.label, current is not None and step.id == current.id)
                for step, lane in self._graph._rows]

    def click_step(self, step_id: int) -> None:
        """Click on the row of ``step_id``, as the mouse would: for tests."""
        from PySide6.QtCore import QPoint
        from PySide6.QtTest import QTest

        row = self._graph.row_of(step_id)
        QTest.mouseClick(self._graph, Qt.LeftButton, Qt.NoModifier,
                         self._graph._centre(row, 0).toPoint() + QPoint(60, 0))


__all__ = ["HistoryPanel", "describe"]
