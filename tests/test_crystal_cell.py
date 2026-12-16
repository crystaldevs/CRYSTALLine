"""The cell CRYSTAL reads k-points in, and the paths written in it.

A k-point in a deck is three numbers, and they are fractions of CRYSTAL's own
primitive reciprocal cell. Another primitive cell of the same lattice makes the
same numbers another point, and nothing in the run says so. The checks here are
of the points themselves, as vectors, not of the numbers that write them.
"""

import numpy as np
import pytest

pytest.importorskip("spglib")
pytest.importorskip("pymatgen")

from ase import Atoms  # noqa: E402
from ase.build import bulk, make_supercell  # noqa: E402
from ase.geometry import cellpar_to_cell  # noqa: E402
from ase.spacegroup import crystal  # noqa: E402

from crystalline.core import crystal_points as convention  # noqa: E402
from crystalline.core.brillouin import basis_change  # noqa: E402
from crystalline.core.cells import (  # noqa: E402
    CellView, as_view, complete_boundary, own_atoms, tile_supercell, to_analysis_cell,
)
from crystalline.core.crystal_cell import (  # noqa: E402
    cell_of_run, cell_written, change_of_cell,
)
from crystalline.core.crystal_input import GeometryOptions  # noqa: E402
from crystalline.core.properties_input import (  # noqa: E402
    BandOptions, PropertiesSpec, band_path, build_properties_input,
)
from crystalline.core.structure import RUN_CELL_KEY, Structure  # noqa: E402

_SITES = [(0.11, 0.23, 0.31), (0.4, 0.07, 0.19)]


def _crystal(number, *cellpar) -> Structure:
    """A conventional cell of space group ``number``, with two atoms anywhere."""
    return Structure.from_ase(crystal(["C", "N"], _SITES, spacegroup=number,
                                      cellpar=list(cellpar)))


def _amm2() -> Structure:
    return _crystal(38, 2.57605, 8.23369, 4.57247, 90, 90, 90)


def _from_run(structure: Structure) -> Structure:
    """``structure`` as read from the output of a run that held it."""
    atoms = structure.to_ase()
    atoms.info[RUN_CELL_KEY] = tuple(map(tuple, np.asarray(atoms.cell)))
    return Structure.from_ase(atoms)


def _metric(cell) -> np.ndarray:
    cell = np.asarray(cell, dtype=float)
    return cell @ cell.T


def _vector(structure: Structure, point) -> np.ndarray:
    """A k-point as a vector, in 1/Å."""
    return np.asarray(point, dtype=float) @ np.linalg.inv(np.asarray(structure.cell)).T


# ── the cell ──────────────────────────────────────────────────────────────
# Conventional and primitive lattice parameters as CRYSTAL prints them.
@pytest.mark.parametrize("number, conventional, primitive", [
    (38, (2.57605, 8.23369, 4.57247, 90, 90, 90),
     (2.57605, 4.70906, 4.70906, 121.90988, 90, 90)),
    (15, (7.17766, 12.50736, 7.15888, 90, 119.18411, 90),
     (7.21028, 7.21028, 7.15888, 75.95372, 104.04628, 59.70085)),
    (8, (12.22741, 7.10899, 9.17028, 90, 115.8591, 90),
     (7.0719, 7.0719, 9.17028, 67.84815, 112.15185, 119.65273)),
    (167, (4.70228, 4.70228, 12.64173, 90, 90, 120),
     (5.01274, 5.01274, 5.01274, 55.94314, 55.94314, 55.94314)),
])
def test_the_cell_is_the_one_crystal_prints(number, conventional, primitive):
    held = cell_written(_crystal(number, *conventional))
    assert np.allclose(_metric(held.cell), _metric(cellpar_to_cell(primitive)), atol=2e-3)


def test_with_the_symmetry_off_the_cell_is_kept_as_it_is():
    """Every atom in P1: there is no centring for CRYSTAL to take out."""
    cubic = Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64, cubic=True))
    held = cell_written(cubic, GeometryOptions(use_symmetry=False))
    assert np.allclose(held.cell, cubic.cell)
    assert len(cell_written(cubic)) == 2


def test_a_supercell_asked_for_in_the_deck_is_the_cell_held():
    rocksalt = Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64))
    held = cell_written(rocksalt, GeometryOptions(supercell=[[2, 0, 0], [0, 1, 0], [0, 0, 1]]))
    assert len(held) == 4
    assert np.linalg.norm(held.cell[0]) == pytest.approx(2 * np.linalg.norm(held.cell[1]))


@pytest.mark.parametrize("boundary", [True, False], ids=["boundary", "own atoms"])
@pytest.mark.parametrize("repeats", [(1, 1, 1), (2, 1, 1)], ids=["one cell", "tiled"])
@pytest.mark.parametrize("view", list(CellView), ids=lambda view: view.name.lower())
def test_a_run_is_read_in_its_own_cell_whatever_is_on_screen(view, repeats, boundary):
    """Either cell may be drawn, tiled, with its boundary completed, and then
    folded back for the builders; the wavefunction is the run's all along. An
    A-centred run written standard would be in other axes."""
    run = _from_run(cell_written(_amm2()))
    unit = as_view(run, view)
    drawn = tile_supercell(unit, repeats)[0]
    drawn = complete_boundary(drawn)[0] if boundary else own_atoms(drawn)
    held = cell_of_run(to_analysis_cell(drawn, unit.cell),
                       GeometryOptions(cell_setting="standard"))
    assert np.allclose(held.cell, run.cell, atol=1e-6)
    assert len(held) == len(run)


def test_a_run_on_a_supercell_keeps_the_supercell():
    doubled = make_supercell(bulk("Cu", "sc", a=3.0), [[2, 0, 0], [0, 1, 0], [0, 0, 1]])
    run = _from_run(Structure.from_ase(doubled))
    assert np.allclose(cell_of_run(run).cell, doubled.cell)


def test_a_lattice_edited_since_is_no_longer_the_runs():
    run = _from_run(_crystal(38, 4, 8, 6, 90, 90, 90))
    atoms = run.to_ase()
    atoms.set_cell(np.asarray(atoms.cell) * 1.05, scale_atoms=True)
    edited = Structure.from_ase(atoms)
    assert np.allclose(cell_of_run(edited).cell, cell_written(edited).cell)
    assert len(cell_of_run(edited)) == len(edited) // 2


# ── points carried between cells ──────────────────────────────────────────
def test_a_cell_is_related_to_itself_by_nothing():
    """However symmetric: a cube's axes could be swapped, and are not."""
    for lattice in ("fcc", "bcc", "sc"):
        structure = Structure.from_ase(bulk("Cu", lattice, a=3.6))
        assert np.allclose(basis_change(structure, structure), np.eye(3))


def test_axes_of_nearly_one_length_are_not_confused():
    one = Structure.from_ase(Atoms("H", cell=[5.000, 5.002, 7.0], pbc=True))
    other = Structure.from_ase(Atoms("H", cell=[5.002, 5.000, 7.0], pbc=True))
    assert np.allclose(np.abs(basis_change(one, other)), [[0, 1, 0], [1, 0, 0], [0, 0, 1]])


def test_a_point_stays_where_it_is_in_a_supercell():
    small = Structure.from_ase(Atoms("H", cell=[3.0, 4.0, 5.0], pbc=True))
    large = tile_supercell(small, (2, 1, 1))[0]
    point = np.array([0.5, 0.25, 0.0])
    moved = point @ change_of_cell(large, small)
    assert np.allclose(_vector(large, moved), _vector(small, point))
    assert np.allclose(moved @ change_of_cell(small, large), point)


def test_two_crystals_have_no_point_in_common():
    one = Structure.from_ase(Atoms("H", cell=[3.0, 4.0, 5.0], pbc=True))
    other = Structure.from_ase(Atoms("H", cell=[3.3, 4.1, 5.7], pbc=True))
    assert change_of_cell(one, other) is None


# ── the conventional path ─────────────────────────────────────────────────
@pytest.mark.parametrize("structure", [
    _crystal(16, 7, 6, 5, 90, 90, 90),
    _crystal(75, 6, 6, 9, 90, 90, 90),
    _crystal(168, 7, 7, 9, 90, 90, 120),
    Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64, cubic=True)),
    # An fcc cell cut on other axes than CRYSTAL's, as a run given them has it.
    Structure.from_ase(make_supercell(bulk("Cu", "fcc", a=3.6),
                                      [[1, 0, 0], [0, 1, 0], [-1, 1, 1]])),
], ids=["orthorhombic", "tetragonal", "hexagonal", "fcc", "fcc recut"])
def test_a_path_is_the_standard_one_whatever_the_axes(structure):
    """Corner for corner as far from Γ as in pymatgen's own cell, which the
    choice of axes cannot change."""
    from pymatgen.io.ase import AseAtomsAdaptor
    from pymatgen.symmetry.bandstructure import HighSymmKpath

    held = structure if len(structure) == 1 else cell_written(structure)
    _labels, segments = band_path(held)
    standard = HighSymmKpath(AseAtomsAdaptor.get_structure(held.to_ase()))
    reciprocal = np.linalg.inv(standard.prim.lattice.matrix).T
    expected = [np.linalg.norm(np.asarray(standard.kpath["kpoints"][label]) @ reciprocal)
                for walk in standard.kpath["path"] for pair in zip(walk, walk[1:])
                for label in pair]
    found = [np.linalg.norm(_vector(held, point)) for segment in segments for point in segment]
    assert found == pytest.approx(expected, abs=1e-4)


def test_an_fcc_cell_on_other_axes_keeps_its_letters():
    """CRYSTAL's L, (½,½,½), is L in the cell CRYSTAL makes. Cut otherwise, those
    numbers can be X."""
    recut = Structure.from_ase(make_supercell(bulk("Cu", "fcc", a=3.6),
                                              [[1, 0, 0], [0, 1, 0], [-1, 1, 1]]))
    table = convention.points_for(recut)
    assert np.linalg.norm(_vector(recut, table["X"])) == pytest.approx(1 / 3.6)
    assert np.linalg.norm(_vector(recut, table["L"])) == pytest.approx(np.sqrt(3) / 2 / 3.6)


def test_a_centred_crystal_held_whole_has_the_whole_cells_zone():
    """A run in P1 on the conventional cell of rocksalt: its k-points are in a
    cubic zone, and X, W and K of the fcc one are not corners of it."""
    run = _from_run(Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64, cubic=True)))
    labels, _segments = band_path(cell_of_run(run))
    assert {name for pair in labels for name in pair} == {"G", "X", "M", "R"}


def test_a_deck_for_a_cif_is_written_in_the_primitive_cell():
    """The conventional cell on screen is cubic; the points are the fcc ones."""
    cubic = Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64, cubic=True))
    deck = build_properties_input(cubic, PropertiesSpec(band=BandOptions(enabled=True)))
    assert "(G X W K G L U W L K | U X)" in deck.splitlines()[1]
    assert deck.splitlines()[3] == "0 0 0 4 0 4   G X"


def test_a_slab_in_a_sixty_degree_cell_is_written_at_a_hundred_and_twenty():
    """A hexagonal layer group is given by its a alone, and CRYSTAL puts the
    second vector at 120°."""
    cell = [[2.46, 0, 0], [1.23, 2.46 * np.sqrt(3) / 2, 0], [0, 0, 20]]
    graphene = Structure.from_ase(Atoms("C2", cell=cell, pbc=(True, True, False),
                                        scaled_positions=[(1 / 3, 1 / 3, .5), (2 / 3, 2 / 3, .5)]))
    held = cell_written(graphene)
    assert _metric(held.cell)[0, 1] == pytest.approx(-2.46 ** 2 / 2, abs=1e-3)
    labels, segments = band_path(held)
    corner = next(segment[1] for pair, segment in zip(labels, segments) if pair[1] == "K")
    assert np.linalg.norm(_vector(held, corner)) == pytest.approx(2 / 3 / 2.46, abs=1e-4)


# ── the builders ──────────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def qapp():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _typed(editor, start: str, end: str) -> None:
    editor._from.setCurrentText(start)
    editor._to.setCurrentText(end)
    editor.add_typed_segment()


def test_a_point_chosen_by_letter_reaches_the_deck_as_that_point(qapp):
    """PVDF: an A-centred crystal, whose Z is along the first axis. In the
    standard cell it is along the last, and (0,0,½) here is S."""
    from crystalline.ui.panels.properties_builder import PropertiesBuilderDialog

    run = _from_run(cell_written(_amm2()))
    dialog = PropertiesBuilderDialog(run)
    editor = dialog._path_editor
    editor.conventional.setChecked(False)
    editor._list.clear()
    _typed(editor, "Z", "R")
    _typed(editor, "S", "Y")
    written = dialog._preview.toPlainText().splitlines()[3:5]
    assert written == ["1 0 0 1 1 0   Z R", "0 1 0 0 1 1   S Y"]


def test_a_phonon_path_follows_the_cell_the_deck_is_written_in(qapp):
    """A 7 × 6 × 5 Å cell written as it is, then sorted by length: one walk, with
    the numbers and the letters of each."""
    from crystalline.ui.panels.input_builder import InputBuilderDialog, _TASKS

    dialog = InputBuilderDialog(_crystal(16, 7, 6, 5, 90, 90, 90), cell_choice="computed")
    dialog._task.setCurrentIndex([kind for _, kind in _TASKS].index("DISPERSION"))
    dialog._disp_bands.setChecked(True)
    editor = dialog._disp_bands_editor
    editor.conventional.setChecked(False)
    editor._list.clear()
    _typed(editor, "Γ", "X")
    _typed(editor, "X", "1/2 1/4 0")

    def path():
        lines = dialog._preview.toPlainText().splitlines()
        start = lines.index("BANDS")
        return lines[start + 1].split()[0], lines[start + 3:start + 5], editor.labels()

    as_held = ("4", ["0 0 0 2 0 0", "2 0 0 2 1 0"], [("G", "X"), ("X", "(0.5 0.25 0)")])
    assert path() == as_held
    dialog._cell.setCurrentIndex(dialog._cell.findData("standard"))
    assert path() == ("4", ["0 0 0 0 0 2", "0 0 2 0 1 2"],
                      [("G", "Z"), ("Z", "(0 0.25 0.5)")])
    dialog._cell.setCurrentIndex(dialog._cell.findData("computed"))
    assert path() == as_held


def test_a_path_is_kept_only_in_a_cell_it_can_be_put_in(qapp):
    from crystalline.ui.panels.band_path_editor import BandPathEditor

    editor = BandPathEditor(cell_written(_amm2()), conventional=False)
    _typed(editor, "Γ", "Z")
    editor.set_structure(_crystal(75, 6, 6, 9, 90, 90, 90))
    assert editor.segments() == []
    assert editor.error.text()
