"""Tunable appearance settings for :class:`~crystalline.viz.renderer.StructureRenderer`.

A plain, Qt-free dataclass so the renderer stays UI-agnostic and the values are
easy to unit-test and to drive from a settings dialog.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple



@dataclass(frozen=True)
class RenderSettings:
    """How the structure is drawn. All fields have sensible ball-and-stick defaults."""

    # atoms
    atom_scale: float = 0.5      # sphere radius as a fraction of the radius below
    # Which radius a sphere is a fraction of: "covalent", or "vdw" (van der
    # Waals) for space-filling pictures at a scale of 1.
    atom_radii: str = "covalent"
    # Segments around each sphere. 0 lets the atom count decide: fewer for a
    # large cell, where every one costs, and facets show at the edges.
    sphere_detail: int = 0
    # How atoms and ellipsoids catch the light: "matte", "satin" or "glossy".
    surface_finish: str = "satin"
    atom_opacity: float = 1.0    # 1 = opaque, <1 = translucent
    # Per-element colour overrides as an immutable tuple of ``(atomic_number, "#rrggbb")``
    # pairs (kept hashable so the frozen dataclass stays well-behaved); elements
    # absent here keep their default Jmol colour.
    atom_colors: Tuple[Tuple[int, str], ...] = field(default_factory=tuple)

    # bonds — one colour for every bond; no per-bond colouring
    show_bonds: bool = True
    bond_radius: float = 0.06    # Angstrom
    bond_tolerance: float = 1.15  # bonded if dist < tolerance * (r_i + r_j)
    bond_color: str = "#888888"

    # hydrogen bonds — dashed D–H···A contacts, drawn by default
    show_hydrogen_bonds: bool = True
    hydrogen_bond_color: str = "#4aa3df"
    hydrogen_bond_width: float = 2.0   # screen pixels

    # cell / gizmo
    show_cell: bool = True
    cell_color: str = "#3355aa"
    cell_line_width: float = 2.0       # screen pixels
    show_lattice_vectors: bool = True

    # phonon displacement arrows: the selected mode's eigenvector drawn on the
    # atoms, so a mode reads in a still image instead of only while animating.
    # Off by default — the animation is the primary view, and arrows on top of
    # it are clutter until asked for.
    #
    # Arrows are drawn at one length by default: they mark the *direction* each
    # atom moves, and letting them shrink with each atom's share leaves the
    # interesting small contributions invisible. ``mode_arrow_proportional``
    # gives the other reading, where an arrow's length is the atom's share of
    # the motion — the one that matters away from Gamma, where the arrows are
    # all a still picture has to show that the mode is a *wave*: same direction
    # cell after cell, amplitude swelling and reversing along q.
    #
    # ``mode_arrow_phase_colors`` colours each arrow by the Bloch phase of the
    # cell its atom sits in. Away from Gamma that phase is the *only* thing
    # distinguishing one cell from the next — the amplitude is identical
    # everywhere — so it is what a still image of a travelling wave has to show;
    # the colour cycles once per wavelength. It replaces the flat arrow colour,
    # and does nothing at Gamma, where there is one phase for the whole cell.
    show_mode_arrows: bool = False
    mode_arrow_scale: float = 1.2   # Angstrom: arrow length, or the longest one
    mode_arrow_proportional: bool = False
    mode_arrow_phase_colors: bool = False
    mode_arrow_color: str = "#d62728"

    # thermal ellipsoids (ADP): the surface enclosing `adp_probability` of each
    # atom's displacement distribution, drawn at one of the temperatures the
    # output reported. Off unless the loaded file actually carries ADPs.
    # Off here because most files carry no ADPs at all; the Display panel
    # switches it on when a file that has them is opened.
    show_adp_ellipsoids: bool = False
    # ORTEP and structure reports draw 50%; 99% is the default here because
    # computed ADPs are small enough that the conventional surface is hard to
    # see on screen. Same tensor either way — only how far out it is drawn.
    adp_probability: float = 0.99
    adp_opacity: float = 0.85
    adp_temperature_index: int = 0   # which reported temperature to draw

    # atom labels (element symbols drawn at each atom, capped for large cells)
    show_atom_labels: bool = False
    atom_label_size: int = 16  # point size of the element-symbol labels
    # "" follows the background — black on a light one, white on a dark one. A
    # fixed near-black was unreadable on the dark ground the app switches to.
    atom_label_color: str = ""

    # coordination polyhedra (VESTA-style), off until asked for: they hide the
    # atoms they enclose, and a first look at a structure is usually the atoms
    show_polyhedra: bool = False
    polyhedra_opacity: float = 0.3  # translucent enough to see the atoms inside
    polyhedra_min_vertices: int = 4  # only draw around atoms with >= this many bonds
    polyhedra_edge_width: float = 1.5  # screen pixels; 0 draws no outline

    # geometry-measurement overlays (Geometry panel): dot markers and
    # distance/angle paths, each independently coloured. A plane fitted to atoms
    # is a lattice plane now, coloured in the Geometry panel's plane list.
    measure_point_color: str = "#ff7f0e"  # dot markers
    measure_line_color: str = "#ff7f0e"   # distance / angle / dihedral paths

    # point-symmetry elements (Point symmetry panel), drawn with the same three
    # shapes as the measurements but in their own colours, so an axis is never
    # mistaken for a measured distance. Deliberately unlike the palette above.
    symmetry_axis_color: str = "#9467bd"   # rotation and rotoinversion axes
    symmetry_plane_color: str = "#17becf"  # mirror planes
    symmetry_point_color: str = "#e377c2"  # the centre of inversion

    # scene / camera
    background_color: str = "white"
    parallel_projection: bool = True    # orthographic by default; perspective when False
    show_orientation_axes: bool = False  # the little xyz marker in the corner
    # Shadows (ambient occlusion), 0 to 1: how strongly atoms shade their
    # neighbours, so a crevice is darker than a surface that faces the viewer.
    # 0 is off, and the default: it changes how every picture looks.
    shadows: float = 0.0
    # The lights: "standard", "soft" (even, leaving the shading to shadows) or
    # "strong" (most of it from one light), and where the main light comes
    # from, "above" being the standard place.
    lighting: str = "standard"
    light_direction: str = "above"
    # Silhouettes: lines along the edges of atoms and bonds as seen, this many
    # screen points wide at any zoom; 0 draws none.
    silhouette_width: float = 0.0
    silhouette_color: str = "#000000"


__all__ = ["RenderSettings"]
