"""Which primitive cell CRYSTAL holds a structure in.

CRYSTAL works in a primitive cell, and reads every k-point in that cell's
reciprocal basis: ``1 0 0`` over 2 is a different point of the zone in another
primitive cell of the same lattice. It keeps the cell it derives from the deck,
which need not be the one pymatgen or ASE calls standard: in an A-centred
crystal the axis without centring comes first, where the standard cell puts it
last.

So a path is drawn, named and written in one cell, the one found here, and the
functions that do so (:mod:`crystalline.core.brillouin`,
:mod:`crystalline.core.crystal_points`,
:func:`crystalline.core.properties_input.band_path`) take that cell and are
literal about it.

There are two ways to know it:

* :func:`cell_written` — from the deck. CRYSTAL is given a conventional cell
  and a group, and applies the matrix of the group's centring (manual,
  Appendix A.5).
* :func:`cell_of_run` — from the run, for a ``.d3``, which reads the
  wavefunction of a run already done. An output prints the cell, and the
  structure read from it carries it.

Qt-free, like the rest of ``core``.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from crystalline.core.structure import Structure

# The primitive vectors, as rows, in terms of the conventional ones. These are
# the manual's matrices "P → A" and so on (Table A.1) transposed, since it
# writes the vectors as columns.
PRIMITIVE_VECTORS: Dict[str, np.ndarray] = {
    "A": np.array([[1, 0, 0], [0, .5, .5], [0, -.5, .5]]),
    "B": np.array([[.5, 0, -.5], [0, 1, 0], [.5, 0, .5]]),
    "C": np.array([[.5, .5, 0], [-.5, .5, 0], [0, 0, 1]]),
    "F": np.array([[0, .5, .5], [.5, 0, .5], [.5, .5, 0]]),
    "I": np.array([[-.5, .5, .5], [.5, -.5, .5], [.5, .5, -.5]]),
    "R": np.array([[2, 1, 1], [-1, 1, 1], [-1, -2, 1]]) / 3.0,
}

# How far from a whole number an entry of the matrix between two cells of one
# lattice may be: the precision an output prints its cell with, and some margin.
_WHOLE = 1e-4


def cell_written(structure: Structure, geometry=None) -> Structure:
    """The primitive cell CRYSTAL makes of the deck written for ``structure``.

    ``geometry`` is the :class:`~crystalline.core.crystal_input.GeometryOptions`
    of that deck; by default, the cell as held, in the symmetry it has. A
    polymer or a molecule comes back as it is.
    """
    from crystalline.core.cell_setting import DEFAULT_CHOICE
    from crystalline.core.crystal_input import GeometryOptions

    if geometry is None:
        geometry = GeometryOptions(cell_setting=DEFAULT_CHOICE,
                                   kept_rotations=tuple(structure.reduced_symmetry))
    periodic = int(sum(bool(p) for p in structure.pbc))
    if len(structure) == 0 or periodic not in (2, 3):
        return structure
    try:
        cell = (_crystal_cell if periodic == 3 else _slab_cell)(structure, geometry)
        if geometry.supercell is not None:
            from ase.build import make_supercell

            cell = Structure.from_ase(make_supercell(cell.to_ase(), geometry.supercell))
        return cell
    except Exception:  # noqa: BLE001 - the cell as held is the usable answer
        return structure


def cell_of_run(structure: Structure, geometry=None) -> Structure:
    """The primitive cell of the run a ``.d3`` for ``structure`` would read.

    The cell the output printed, if the structure came from one and its lattice
    is still that run's. Otherwise the run has yet to be done, and the cell is
    the one its deck will give (:func:`cell_written`).
    """
    run = structure.run_cell
    if run is not None and abs(np.linalg.det(run)) > 1e-8:
        repeats = np.asarray(structure.cell, dtype=float) @ np.linalg.inv(run)
        if np.allclose(repeats, np.round(repeats), atol=_WHOLE):
            if np.allclose(repeats, np.eye(3), atol=_WHOLE):
                return structure
            return _folded(structure, run)
    return cell_written(structure, geometry)


def change_of_cell(new: Structure, old: Structure) -> Optional[np.ndarray]:
    """The matrix taking ``old``'s fractional k-points to ``new``'s: ``f @ matrix``.

    For two primitive cells of one lattice, however each is turned in space, or
    a cell and a supercell of it drawn on the same axes. ``None`` for any other
    pair, whose zones have nothing to do with each other.
    """
    from crystalline.core.brillouin import basis_change

    change = basis_change(new, old)
    if change is not None:
        return change
    first, second = np.asarray(new.cell, dtype=float), np.asarray(old.cell, dtype=float)
    if abs(np.linalg.det(first)) < 1e-8 or abs(np.linalg.det(second)) < 1e-8:
        return None
    repeats = first @ np.linalg.inv(second)
    for matrix in (repeats, np.linalg.inv(repeats)):
        if np.allclose(matrix, np.round(matrix), atol=_WHOLE):
            # k · a for each vector a of the new cell, as combinations of the old.
            return repeats.T
    return None


# ── plumbing ──────────────────────────────────────────────────────────────
def _crystal_cell(structure: Structure, geometry) -> Structure:
    from crystalline.core.crystal_input import written_crystal

    written = written_crystal(structure, geometry)
    return _primitive(written.cell, written.centring)


def _slab_cell(structure: Structure, geometry) -> Structure:
    """A slab's, in its layer group's cell or, written in p1, in its own."""
    from ase import Atoms

    from crystalline.core import slab_symmetry
    from crystalline.core.crystal_input import slab_axes

    pbc = (True, True, False)
    if geometry.use_symmetry:
        symmetry = slab_symmetry.analyse(structure, geometry.symprec)
        if symmetry is not None and slab_symmetry.regenerates(symmetry):
            cell = Structure.from_ase(Atoms(
                numbers=symmetry.numbers, cell=symmetry.lattice,
                scaled_positions=symmetry.positions, pbc=pbc))
            return _primitive(cell, symmetry.symbol[0].upper())
    cell, positions = slab_axes(structure)
    return Structure.from_ase(Atoms(numbers=structure.numbers, cell=cell,
                                    positions=positions, pbc=pbc))


def _primitive(cell: Structure, centring: str) -> Structure:
    matrix = PRIMITIVE_VECTORS.get(centring)
    if matrix is None:
        return cell
    return _folded(cell, matrix @ np.asarray(cell.cell, dtype=float))


def _folded(structure: Structure, cell: np.ndarray) -> Structure:
    """``structure``'s atoms in ``cell``, a smaller cell of the same crystal."""
    from crystalline.core.cells import to_analysis_cell

    return to_analysis_cell(structure, cell)


__all__ = ["PRIMITIVE_VECTORS", "cell_of_run", "cell_written", "change_of_cell"]
