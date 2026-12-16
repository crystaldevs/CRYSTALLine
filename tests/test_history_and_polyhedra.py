"""The undo tree in the real window, and polyhedra drawn around chosen atoms."""

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyvista")

from crystalline.core.bonds import replicate_polyhedra  # noqa: E402

import sample_data as sample  # noqa: E402

_COESITE = "coesite/coesite_ela.out"


@pytest.fixture
def window(monkeypatch, tmp_path):
    from _window import close_window, make_window

    made = make_window(monkeypatch, tmp_path)
    yield made
    close_window(made)


@pytest.fixture
def silica(window):
    """Coesite open in the window: every Si sits in a tetrahedron."""
    from _window import open_file

    path = sample.path(_COESITE)
    if path is None:
        pytest.skip("sample output not available")
    open_file(window, path)
    window.viewport.renderer.run_in_background = None   # polyhedra found at once
    return window


def _silicons(window):
    return [i for i, z in enumerate(window.structure.numbers) if z == 14]


def _hull_count(window):
    """How many polyhedra are drawn: the mesh holds one connected piece per hull."""
    actor = window.viewport.renderer._polyhedra_actor
    if actor is None:
        return 0
    mesh = window.viewport.renderer._polyhedra_mesh_obj
    return mesh.connectivity().point_data["RegionId"].max() + 1


def _select(window, indices):
    window.structure_panel.set_selection(indices)


# ── which centres get a polyhedron ────────────────────────────────────────
def test_replicate_keeps_only_the_chosen_centres():
    cell = np.eye(3) * 4.0
    ligands = np.array([[1.0, 0, 0], [-1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])
    analysed = [(14, np.zeros(3), ligands)]
    shown = np.array([[0.0, 0, 0], [4.0, 0, 0], [2.0, 2.0, 2.0]])
    numbers = np.array([14, 14, 8])
    assert len(replicate_polyhedra(analysed, cell, shown, numbers)) == 2
    only = replicate_polyhedra(analysed, cell, shown, numbers, only={1})
    assert len(only) == 1 and np.allclose(only[0][1], ligands + [4.0, 0, 0])
    assert replicate_polyhedra(analysed, cell, shown, numbers, only={2}) == []


def test_polyhedra_around_the_selection_only(silica):
    window = silica
    everything = None
    window._set_polyhedra_centres(None)
    everything = _hull_count(window)
    chosen = _silicons(window)[:2]
    _select(window, chosen)

    window._polyhedra_around_selection()

    assert window.viewport.renderer.polyhedra_centres == tuple(chosen)
    assert _hull_count(window) == 2 < everything
    assert window.display_panel.settings().show_polyhedra
    _select(window, [])
    assert _hull_count(window) == 2, "the choice stays when the selection goes"


def test_choosing_polyhedra_is_one_step_that_also_switches_them_on(silica):
    window = silica
    assert not window.viewport.renderer.settings.show_polyhedra
    _select(window, _silicons(window)[:1])
    window._polyhedra_around_selection()
    assert window._history.current.label == "Polyhedra around 1 atom"

    window._undo()

    assert window.viewport.renderer.polyhedra_centres is None
    assert not window.viewport.renderer.settings.show_polyhedra
    assert not window.display_panel.settings().show_polyhedra


def test_add_remove_and_all(silica):
    window = silica
    si = _silicons(window)
    _select(window, si[:1])
    window._polyhedra_around_selection()
    _select(window, si[1:3])
    window._polyhedra_add_selection()
    assert window._polyhedra_centres == tuple(si[:3])
    _select(window, si[1:2])
    window._polyhedra_remove_selection()
    assert window._polyhedra_centres == (si[0], si[2])
    window._polyhedra_around_all()
    assert window.viewport.renderer.polyhedra_centres is None


def test_deleting_atoms_renumbers_the_chosen_ones(silica):
    window = silica
    si = _silicons(window)
    keep = si[-1]
    _select(window, [keep])
    window._polyhedra_around_selection()
    window._set_editing(True)
    _select(window, [0, 1])
    window._delete_selected()
    assert window._polyhedra_centres == (keep - 2,)
    assert window.structure.numbers[keep - 2] == 14
    window._undo()
    assert window._polyhedra_centres == (keep,)


def test_the_choice_survives_a_supercell(silica):
    window = silica
    si = _silicons(window)[0]
    position = window.structure.positions[si].copy()
    _select(window, [si])
    window._polyhedra_around_selection()

    window._set_supercell((2, 1, 1))
    window._apply_cell_view()

    (centre,) = window._polyhedra_centres
    assert np.allclose(window.structure.positions[centre], position)
    window._undo()
    assert window._polyhedra_centres == (si,)


# ── the history ───────────────────────────────────────────────────────────
def test_a_display_change_is_a_step_with_a_name(silica):
    window = silica
    panel = window.display_panel
    before = panel.settings().atom_scale
    panel._atom_scale.setValue(before + 0.2)
    panel._emit()
    assert window._history.current.label == "Atom size"

    window._undo()

    assert window.viewport.renderer.settings.atom_scale == pytest.approx(before)
    assert panel.settings().atom_scale == pytest.approx(before)


def test_the_theme_moving_the_ground_is_no_step(silica, monkeypatch):
    from PySide6.QtWidgets import QApplication

    from crystalline.ui import theme

    window = silica
    steps = len(window._history)
    other = theme.DARK if theme.active_palette(QApplication.instance()) is theme.LIGHT else theme.LIGHT
    monkeypatch.setattr(theme, "active_palette", lambda _app=None: other)

    window._follow_theme_background()

    assert window.viewport.renderer.settings.background_color == other.scene
    assert len(window._history) == steps
    assert window._history.baseline.display.background_color == other.scene


def test_a_branch_left_by_an_undo_is_drawn_and_can_be_gone_back_to(silica):
    window = silica
    window._set_editing(True)
    _select(window, [0])
    window._delete_selected()                     # first line
    after_a = len(window.structure)
    window._undo()
    _select(window, [0])
    window._duplicate_selected()                  # a branch
    panel = window._history_panel
    # newest at the top; the branch in a column of its own; the current step marked
    assert panel.rows() == [(1, "Added 1 atom", True),
                            (0, "Deleted 1 atom", False),
                            (0, "Opened", False)]

    deleted = next(s for s in window._history.steps() if s.label == "Deleted 1 atom")
    panel.click_step(deleted.id)

    assert len(window.structure) == after_a
    assert (0, "Deleted 1 atom", True) in panel.rows()


def test_branches_from_one_fork_each_take_a_column():
    from crystalline.core.undo import UndoHistory
    from crystalline.ui.history_panel import HistoryPanel

    h = UndoHistory()
    h.reset("s0")
    h.record("a", "a")
    h.undo()
    h.record("b", "b")          # branch from s0: column 1
    h.undo()
    h.record("c", "c")          # another from s0: its edge would run beside b's
    panel = HistoryPanel()
    panel.show_history(h)
    columns = {label: column for column, label, _ in panel.rows()}
    assert columns["Opened"] == 0 and columns["a"] == 0
    assert columns["b"] == 1 and columns["c"] == 2, "every branch from one fork has its own column"


def test_the_undo_tree_is_a_panel_that_starts_hidden(window):
    docks = dict(window._panel_docks())
    assert docks["Undo Tree"].isHidden()
    window._panel_actions["Undo Tree"].trigger()
    assert not docks["Undo Tree"].isHidden()
    assert docks["Undo Tree"].titleBarWidget() is not None, "named by its tab, like the others"


def test_opening_a_file_forgets_the_chosen_polyhedra(silica):
    from _window import open_file

    window = silica
    _select(window, _silicons(window)[:1])
    window._polyhedra_around_selection()
    open_file(window, sample.path(_COESITE), front=False)
    # the tab in front is untouched; a file opened into it starts afresh
    assert window._polyhedra_centres is not None
    window._fill_tab(window._tab, sample.path(_COESITE),
                     __import__("crystalline.ui.main_window", fromlist=["x"])._read_file(
                         sample.path(_COESITE)))
    assert window._polyhedra_centres is None
    assert window.viewport.renderer.polyhedra_centres is None
