"""The first Brillouin zone, and the special points on it.

The zone is the Wigner–Seitz cell of the reciprocal lattice: the set of points
closer to the origin than to any other reciprocal lattice point. That is exactly
a Voronoi cell, so it is computed as one rather than by the case-by-case
constructions crystallography books give per Bravais lattice — those are a table
of fourteen special cases, and this is one function that is right for all of
them, including the triclinic ones no book draws.

Everything here is in cartesian reciprocal space (1/Angstrom, without the 2π —
the same convention as the fractional coordinates a k-path is written in), and
Qt- and PyVista-free like the rest of ``core``.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from crystalline.core.lattice_planes import reciprocal_lattice
from crystalline.core.structure import Structure

# The two cells a Brillouin zone can be asked for. They are genuinely different
# pictures of the same crystal: MgO's primitive (fcc) zone is the truncated
# octahedron every band structure is plotted on, while its conventional (cubic)
# zone is a cube — the *folded* zone of a lattice four times smaller, on which
# the fcc labels L, W and K do not exist at all.
PRIMITIVE = "primitive"
CONVENTIONAL = "conventional"

# Reciprocal lattice points out to this many cells in each direction are fed to
# the Voronoi construction. The first zone is bounded by the perpendicular
# bisectors to the *nearest* neighbours, and for any lattice — however oblique —
# those lie within two cells; three is margin.
_NEIGHBOUR_RANGE = 2

# Two zone vertices closer than this (1/Angstrom) are the same vertex. Voronoi
# output repeats them per face, and a hair of floating-point difference would
# otherwise leave a mesh full of near-duplicate points.
_MERGE_TOLERANCE = 1e-6


def zone_lattice(structure: Structure, setting: str = PRIMITIVE) -> Structure:
    """The cell whose zone is drawn — resolve it once, then use it throughout.

    Everything else here is *literal*: it uses the lattice of the structure it
    is handed and nothing else. That is the whole defence against the mistake
    this function exists to prevent — drawing the zone from one cell while
    labelling it from another, which silently produces a cube with fcc points
    floating outside it.

    ``PRIMITIVE`` gives the standard primitive cell that the high-symmetry
    labels are defined on, whatever setting the file was written in; it is the
    zone of the actual Bravais lattice, and the one to compare with a textbook.
    ``CONVENTIONAL`` gives the crystallographic cell's own, smaller zone.

    A structure that cannot be classified is returned untouched — an
    unclassifiable lattice still has a perfectly good Wigner–Seitz cell.
    """
    if not structure.is_periodic or is_planar(structure) or is_linear(structure):
        # A slab has no "primitive standard" cell in this sense: its symmetry
        # is a layer group, and running it through a 3D standardiser would
        # rebuild it around the vacuum vector. A polymer is worse still: its
        # symmetry is a rod group, and the standardiser — which only knows
        # about 3D lattices — reads the two 500 Å directions CRYSTAL writes
        # across a chain as lattice vectors and hands back a tetragonal cell.
        # The zone then drawn is a needle along the wrong axis, carrying 3D
        # labels (M, A, Z, R) the chain has no such points for.
        return structure
    if setting == CONVENTIONAL:
        from crystalline.core.cells import to_conventional

        try:
            return to_conventional(structure)
        except Exception:  # noqa: BLE001 - the original cell is a usable answer
            return structure
    try:
        from pymatgen.io.ase import AseAtomsAdaptor
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

        pmg = AseAtomsAdaptor.get_structure(structure.to_ase())
        primitive = SpacegroupAnalyzer(pmg, symprec=1e-2).get_primitive_standard_structure()
        return Structure.from_ase(AseAtomsAdaptor.get_atoms(primitive))
    except Exception:  # noqa: BLE001
        return structure


def reciprocal_cell(structure: Structure) -> np.ndarray:
    """The reciprocal lattice vectors as rows, without the 2π.

    With this convention a k-point's fractional coordinates multiply these rows
    directly, which is how every path in this app is expressed.
    """
    try:
        return reciprocal_lattice(structure.cell)
    except ValueError:
        raise ValueError("This structure has no usable lattice.") from None


def periodic_axes(structure: Structure) -> List[int]:
    """Which cell vectors are real. A slab has two; the third is vacuum."""
    return [index for index, periodic in enumerate(structure.pbc) if periodic]


def is_planar(structure: Structure) -> bool:
    """Exactly two periodic directions — the zone is a polygon, not a solid."""
    return len(periodic_axes(structure)) == 2


def is_linear(structure: Structure) -> bool:
    """Exactly one periodic direction — the zone is a segment, not a solid."""
    return len(periodic_axes(structure)) == 1


def brillouin_zone(structure: Structure) -> Tuple[np.ndarray, List[List[int]]]:
    """The first Brillouin zone as ``(vertices, faces)``.

    ``faces`` indexes into ``vertices``, each face a closed polygon wound in
    order so it can be drawn directly. Raises ``ValueError`` for a structure
    with no lattice.

    A slab gets a *polygon*: one face, lying in the plane of its two real
    reciprocal vectors. Its zone is two-dimensional, and building it from the
    full 3×3 cell would use the vacuum as a lattice vector — giving a thin
    solid whose thickness is an artefact of how much empty space was left
    around the layer.

    A polymer gets a *segment*, for the same reason twice over: built from the
    full cell, its zone came out as a needle a five-hundredth of an inverse
    ångström across, which is the width of the vacuum CRYSTAL writes across a
    chain and nothing about the crystal.
    """
    if is_linear(structure):
        return _linear_zone(structure)
    if is_planar(structure):
        return _planar_zone(structure)
    from scipy.spatial import Voronoi

    reciprocal = reciprocal_cell(structure)
    span = range(-_NEIGHBOUR_RANGE, _NEIGHBOUR_RANGE + 1)
    offsets = np.array([(i, j, k) for i in span for j in span for k in span], dtype=float)
    points = offsets @ reciprocal
    origin = int(np.argmin(np.linalg.norm(points, axis=1)))

    voronoi = Voronoi(points)
    # Every ridge with the origin on one side is a face of its Voronoi cell.
    raw_faces = [
        ridge for pair, ridge in zip(voronoi.ridge_points, voronoi.ridge_vertices)
        if origin in pair and -1 not in ridge
    ]
    if not raw_faces:
        raise ValueError("Could not construct the Brillouin zone for this lattice.")

    used = sorted({index for face in raw_faces for index in face})
    vertices, remap = _merged(voronoi.vertices[used], used)
    faces = []
    for face in raw_faces:
        polygon = _ordered([remap[index] for index in face], vertices)
        if len(polygon) >= 3:
            faces.append(polygon)
    return vertices, faces


def plane_reciprocal(structure: Structure) -> np.ndarray:
    """The two in-plane reciprocal vectors of a slab, as cartesian rows.

    Defined by ``b_i · a_j = δ_ij`` within the plane — the 2D counterpart of
    the 3D convention here, and nothing to do with the vacuum direction.
    """
    cell = np.asarray(structure.cell, dtype=float)
    axes = periodic_axes(structure)
    plane = cell[axes]                                  # (2, 3)
    metric = plane @ plane.T
    if abs(np.linalg.det(metric)) < 1e-12:
        raise ValueError("This slab has no usable lattice.")
    return np.linalg.inv(metric) @ plane                # (2, 3), rows are b1, b2


def line_reciprocal(structure: Structure) -> np.ndarray:
    """The one reciprocal vector of a polymer, as a cartesian row (1, 3).

    Defined by ``b · a = 1`` along the chain — the 1D counterpart of the
    convention used for a crystal and a slab, and nothing to do with the two
    directions the chain does not repeat in.
    """
    cell = np.asarray(structure.cell, dtype=float)
    axis = periodic_axes(structure)[0]
    vector = cell[axis]
    length = float(vector @ vector)
    if length < 1e-12:
        raise ValueError("This polymer has no usable lattice.")
    return (vector / length).reshape(1, 3)


def _linear_zone(structure: Structure) -> Tuple[np.ndarray, List[List[int]]]:
    """The Wigner-Seitz cell of a 1D reciprocal lattice: the segment ±b/2.

    Returned as two vertices and one two-point "face", which draws as the line
    it is; the caller fills a polygon only when it has three corners or more.
    """
    b = line_reciprocal(structure)[0]
    return np.array([-b / 2.0, b / 2.0]), [[0, 1]]


def _planar_zone(structure: Structure) -> Tuple[np.ndarray, List[List[int]]]:
    """The Wigner–Seitz cell of a 2D reciprocal lattice: one polygon."""
    from scipy.spatial import Voronoi

    reciprocal = plane_reciprocal(structure)
    # An orthonormal frame in the plane, so the Voronoi construction can be
    # done in two dimensions and mapped back.
    first = reciprocal[0] / np.linalg.norm(reciprocal[0])
    normal = np.cross(reciprocal[0], reciprocal[1])
    normal = normal / np.linalg.norm(normal)
    second = np.cross(normal, first)
    frame = np.vstack([first, second])                  # (2, 3)

    span = range(-_NEIGHBOUR_RANGE, _NEIGHBOUR_RANGE + 1)
    offsets = np.array([(i, j) for i in span for j in span], dtype=float)
    points3d = offsets @ reciprocal
    flat = points3d @ frame.T
    origin = int(np.argmin(np.linalg.norm(flat, axis=1)))

    voronoi = Voronoi(flat)
    region = voronoi.regions[voronoi.point_region[origin]]
    if not region or -1 in region:
        raise ValueError("Could not construct the Brillouin zone for this slab.")
    corners = voronoi.vertices[region]
    # Wind them, then lift back into three dimensions.
    angles = np.arctan2(corners[:, 1], corners[:, 0])
    corners = corners[np.argsort(angles)]
    vertices = corners @ frame
    return vertices, [list(range(len(vertices)))]


def _merged(points: np.ndarray, used: List[int]) -> Tuple[np.ndarray, Dict[int, int]]:
    """Collapse coincident vertices, returning the survivors and an index map."""
    unique: List[np.ndarray] = []
    remap: Dict[int, int] = {}
    for position, original in zip(points, used):
        for index, kept in enumerate(unique):
            if np.linalg.norm(position - kept) < _MERGE_TOLERANCE:
                remap[original] = index
                break
        else:
            remap[original] = len(unique)
            unique.append(position)
    return np.asarray(unique, dtype=float), remap


def _ordered(indices: List[int], vertices: np.ndarray) -> List[int]:
    """Wind a face's vertices into polygon order.

    Voronoi hands back the vertices of a ridge as a set, in no particular
    order; drawn as given they make a star rather than a polygon. They are
    coplanar, so sorting them by angle about their own centroid, in the plane's
    own basis, is enough.
    """
    indices = list(dict.fromkeys(indices))
    if len(indices) < 3:
        return indices
    points = vertices[indices]
    centre = points.mean(axis=0)
    spokes = points - centre
    normal = np.cross(spokes[0], spokes[1])
    if np.linalg.norm(normal) < 1e-12:  # degenerate: leave it alone
        return indices
    normal /= np.linalg.norm(normal)
    axis1 = spokes[0] / np.linalg.norm(spokes[0])
    axis2 = np.cross(normal, axis1)
    angles = np.arctan2(spokes @ axis2, spokes @ axis1)
    return [indices[i] for i in np.argsort(angles)]


def special_points(structure: Structure) -> Dict[str, Tuple[float, float, float]]:
    """The lattice's labelled high-symmetry points, in fractional coordinates.

    ``G`` for Γ, as CRYSTAL writes it. Empty when the lattice cannot be
    classified — the caller then has a zone to click on but no labels for it,
    which is still usable.

    Literal about the cell it is given: the points come back in *this*
    structure's own reciprocal basis, so they always land on the zone
    :func:`brillouin_zone` draws for the same structure. Ask for the labels of
    a cell and you are drawing another one and they will not match — see
    :func:`zone_lattice`, which is how a caller chooses.
    """
    try:
        atoms = structure.to_ase()
        # ``pbc`` is what tells ASE this is a 2D lattice. Without it a slab is
        # read as a very tall crystal and offered A, L and H — points along a
        # k_z that a slab does not have.
        points = atoms.cell.bandpath(pbc=atoms.pbc).special_points
        named = {
            _tidy(label): tuple(float(v) for v in point)
            for label, point in points.items()
        }
        # ASE names points after the standard tables; CRYSTAL has its own, and
        # this app writes CRYSTAL's decks and reads its output. Only for a
        # crystal: CRYSTAL's tables are of the 3D Bravais lattices, and a slab
        # keeps the 2D names ASE gives it.
        if all(bool(flag) for flag in atoms.pbc):
            from crystalline.core.crystal_points import align

            named = align(named, structure)
        return named
    except Exception:  # noqa: BLE001 - no labels is a usable state, a crash is not
        return {}


# How far, in whole cells, the vectors of one primitive cell are looked for as
# combinations of another's. Two reasonably reduced cells of one lattice are
# within a cell or two of each other; three is margin.
_BASIS_RANGE = 3


def basis_change(structure: Structure, lattice: Structure) -> Optional[np.ndarray]:
    """The matrix taking ``lattice``'s fractional reciprocal coordinates to ``structure``'s.

    Both are primitive cells of one lattice, the second possibly turned in
    space, so each of its vectors is a whole-number combination of the first's:
    ``A_lattice = M A_structure``, up to that turn. ``M`` is found from the
    lengths and angles alone, which the turn leaves as they are, and a point
    at ``f`` in the second's reciprocal basis is at ``f M⁻ᵀ`` in the first's.
    ``None`` if no such ``M`` is found.

    A lattice's own symmetry gives several, which lead to equivalent points.
    The one kept leaves the axes as they are where it can, and the coordinates
    positive where it cannot.
    """
    own = np.asarray(structure.cell, dtype=float)
    other = np.asarray(lattice.cell, dtype=float)
    metric, target = own @ own.T, other @ other.T
    # Relative to the vectors compared: a slab's formal axis is 500 Å long.
    scale = np.sqrt(np.outer(np.diag(target), np.diag(target)))
    tolerance = 1e-3 * scale
    steps = np.arange(-_BASIS_RANGE, _BASIS_RANGE + 1)
    combinations = np.array(np.meshgrid(steps, steps, steps, indexing="ij")).reshape(3, -1).T
    lengths = np.einsum("ij,jk,ik->i", combinations, metric, combinations)
    rows = [combinations[np.abs(lengths - target[i, i]) < tolerance[i, i]] for i in range(3)]
    found = []
    for first in rows[0]:
        for second in rows[1]:
            if abs(first @ metric @ second - target[0, 1]) > tolerance[0, 1]:
                continue
            for third in rows[2]:
                matrix = np.array([first, second, third], dtype=float)
                misfit = float(np.max(np.abs(matrix @ metric @ matrix.T - target) / scale))
                if misfit < 1e-3 and abs(abs(np.linalg.det(matrix)) - 1.0) < 1e-6:
                    found.append((misfit, np.linalg.inv(matrix).T))
    if not found:
        return None
    # Two axes of nearly one length match either way round, so the choice is
    # only among the matches as good as the best.
    best = min(misfit for misfit, _change in found)
    return min((change for misfit, change in found if misfit <= best + 1e-5),
               key=lambda change: (int(np.sum(change < -1e-9)), float(np.sum(np.abs(change))),
                                   float(np.sum(np.abs(change - np.eye(3))))))


def display_label(label: str) -> str:
    """``G`` -> ``Γ``, for anything a person reads.

    The stored label stays ``G`` because that is what goes into a deck: a
    CRYSTAL title record is echoed back through Fortran I/O, and there is
    nothing to gain by sending two bytes of UTF-8 through it. On screen there
    is no such constraint, and the point is called Gamma.
    """
    return "Γ" if label == "G" else str(label)


def _tidy(label: str) -> str:
    name = str(label).replace("\\", "").strip()
    return "G" if name.lower() == "gamma" else name


def to_cartesian(structure: Structure, fractional) -> np.ndarray:
    """Fractional reciprocal coordinates -> cartesian, for drawing.

    A slab's points are given on its two real reciprocal vectors, so they are
    placed with those — not with a 3×3 inverse that carries a component along
    the vacuum.
    """
    fractional = np.asarray(fractional, dtype=float)
    if is_planar(structure):
        return fractional[..., :2] @ plane_reciprocal(structure)
    return fractional @ reciprocal_cell(structure)


def nearest_special_point(
    structure: Structure, cartesian, tolerance: Optional[float] = None
) -> Optional[str]:
    """The label of the special point nearest ``cartesian``, if one is close.

    ``tolerance`` defaults to a tenth of the zone's own size, so "close" scales
    with the lattice instead of being an absolute distance that means something
    different for every crystal.
    """
    points = special_points(structure)
    if not points:
        return None
    target = np.asarray(cartesian, dtype=float)
    reciprocal = reciprocal_cell(structure)
    if tolerance is None:
        tolerance = 0.1 * float(np.linalg.norm(reciprocal, axis=1).max())
    best, best_distance = None, np.inf
    for label, fractional in points.items():
        distance = float(np.linalg.norm(np.asarray(fractional) @ reciprocal - target))
        if distance < best_distance:
            best, best_distance = label, distance
    return best if best_distance <= tolerance else None


__all__ = [
    "basis_change",
    "CONVENTIONAL",
    "PRIMITIVE",
    "brillouin_zone",
    "display_label",
    "nearest_special_point",
    "reciprocal_cell",
    "special_points",
    "to_cartesian",
    "zone_lattice",
]
