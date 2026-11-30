"""The window painted again, as a whole, when it reaches a screen of another density.

Moved between a Retina screen and an ordinary one, macOS keeps an image of the
window at the old pixel ratio over its top-left corner until the window is
painted as a whole, and painting it while the change is delivered is too early.
"""

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from _window import close_window, make_window  # noqa: E402

pytestmark = pytest.mark.skipif(
    getattr(QEvent, "DevicePixelRatioChange", None) is None,
    reason="Qt older than 6.6 has no event for a change of pixel ratio",
)


@pytest.fixture
def window(monkeypatch, tmp_path):
    made = make_window(monkeypatch, tmp_path)
    yield made
    close_window(made)


def test_a_change_of_pixel_ratio_paints_the_window_on_the_next_turn(window, monkeypatch):
    painted = []
    monkeypatch.setattr(window, "update", lambda *args: painted.append(args))

    QApplication.sendEvent(window, QEvent(QEvent.DevicePixelRatioChange))
    assert painted == []                    # not while the change is delivered

    QApplication.processEvents()
    assert painted == [()]                  # the whole window, once


def test_other_events_paint_nothing_extra(window, monkeypatch):
    painted = []
    monkeypatch.setattr(window, "update", lambda *args: painted.append(args))

    QApplication.sendEvent(window, QEvent(QEvent.ToolTipChange))
    QApplication.processEvents()
    assert painted == []
