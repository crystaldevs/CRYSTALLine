"""Tests for StructureRenderer's cell wireframe (off-screen PyVista)."""

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("pyvista")
pytest.importorskip("ase")

import pyvista as pv  # noqa: E402
from ase import Atoms  # noqa: E402
from ase.build import bulk  # noqa: E402

from crystalline.core.structure import Structure  # noqa: E402
from crystalline.viz.renderer import StructureRenderer, _bonded_pairs, _cell_edges  # noqa: E402
from crystalline.viz.render_settings import RenderSettings  # noqa: E402


def _outline_extent(renderer):
    lo = np.array(renderer._cell_actor.GetBounds()).reshape(3, 2)
    return lo[:, 1] - lo[:, 0]


def test_a_held_view_draws_nothing_until_it_is_let_go():
    """What an animation export needs: a second VTK render window draws the
    frames, and the two must not draw at once — interleaved, they corrupt the
    state the live one shares, and the next draw after the export segfaults in
    C++, with nothing in Python to catch.

    Against a stand-in: a real Viewport needs a GL context, and building one
    here takes the whole test session down with it.
    """
    import inspect

    from crystalline.ui.viewport import Viewport

    class _Interactor:
        def __init__(self):
            self.updates = True

        def setUpdatesEnabled(self, on):
            self.updates = bool(on)

        def updatesEnabled(self):
            return self.updates

        def isVisible(self):
            return False          # nothing to schedule on the way out

    class _View:
        held = Viewport.held
        _draw_held = Viewport._draw_held
        _wait_out_resize = Viewport._wait_out_resize
        _size_unconfirmed = Viewport._size_unconfirmed

        def __init__(self):
            self.interactor = _Interactor()
            self._suspended = False
            self._render_held = False
            self._drawn = self._resized = False
            self._native_size = None

    view = _View()
    with view.held():
        assert view._suspended                        # renders asked for are held
        assert not view.interactor.updatesEnabled()   # and so are Qt's own repaints

    assert not view._suspended
    assert view.interactor.updatesEnabled()
    assert view._render_held                          # what was asked for is still owed

    # And the render request itself honours it — that is the half a stub cannot
    # reach, since the hook is made in __init__.
    assert "if self._suspended:" in inspect.getsource(Viewport.__init__)


def test_what_was_owed_while_a_view_was_held_is_drawn_once_it_is_let_go():
    """The hold only defers: one draw is made on the way out, by the same path
    that catches up a view that was hidden — there is one of those, and both
    ways in go through it."""
    from crystalline.ui.viewport import Viewport

    drawn = []

    class _Interactor:
        def setUpdatesEnabled(self, _on):
            pass

        def isVisible(self):
            return True

    class _View:
        held = Viewport.held
        _draw_held = Viewport._draw_held
        _wait_out_resize = Viewport._wait_out_resize
        _size_unconfirmed = Viewport._size_unconfirmed

        def __init__(self):
            self.interactor = _Interactor()
            self._suspended = False
            self._render_held = False
            self._drawn = self._resized = False
            self._native_size = None
            self._render_now = lambda: drawn.append("drew")

    view = _View()
    with view.held():
        pass
    assert drawn == []                 # not during the block, and not from inside it

    view._draw_held()                  # a turn later, as held() schedules it

    assert drawn == ["drew"]
    assert not view._render_held       # and nothing is owed twice
    view._draw_held()
    assert drawn == ["drew"]


# ── a view resized and drawn in the same pass ─────────────────────────────
def _resizing_view():
    """The draw paths of a Viewport, on a stand-in whose draws are counted."""
    from crystalline.ui.viewport import Viewport

    class _Interactor:
        def isVisible(self):
            return True

    class _View:
        draw_now = Viewport.draw_now
        _draw_held = Viewport._draw_held
        _draw_queued = Viewport._draw_queued
        _wait_out_resize = Viewport._wait_out_resize
        _size_unconfirmed = Viewport._size_unconfirmed
        _resize_settled = Viewport._resize_settled

        def __init__(self):
            self.interactor = _Interactor()
            self._suspended = False
            self._render_held = self._render_queued = False
            self._drawn = self._resized = False
            self._native_size = None
            self.drawn = []
            self._render_now = lambda: self.drawn.append("queued draw")

    return _View()


def test_a_view_resized_this_turn_draws_on_the_next(monkeypatch):
    """VTK takes a new size at once; the surface macOS shows it on catches up
    a turn later, and a frame drawn in between is shown stretched. Brucite
    came up squeezed that way: its Phonons panel narrowed the view, and the
    first frame was drawn 22 ms later in the same pass."""
    from crystalline.ui import viewport

    view = _resizing_view()
    monkeypatch.setattr(viewport.BasePlotter, "render",
                        lambda _interactor: view.drawn.append("drawn now"))
    view._drawn = True
    view._resized = True                       # as the Resize event marks it

    view.draw_now()
    view._render_queued = True
    view._draw_queued()
    assert view.drawn == []                    # neither path draws into the old size

    view._resize_settled()                     # the next turn
    assert view.drawn == ["queued draw"]       # once
    assert not view._resized and not view._render_held


def test_a_view_that_has_never_drawn_still_draws_at_once(monkeypatch):
    """What draw_now is for: a new window is white until something is drawn,
    and that white reached the screen across a dark window. With nothing of
    its own on screen yet, it has nothing to show stretched either."""
    from crystalline.ui import viewport

    view = _resizing_view()
    monkeypatch.setattr(viewport.BasePlotter, "render",
                        lambda _interactor: view.drawn.append("drawn now"))
    view._resized = True                       # a new view is resized as it is shown

    view.draw_now()

    assert view.drawn == ["drawn now"]
    assert view._drawn


def test_a_resize_of_the_view_is_what_marks_it():
    import inspect

    from crystalline.ui.viewport import Viewport

    source = inspect.getsource(Viewport.eventFilter)
    assert "QEvent.Resize" in source and "_resize_settled" in source


def test_reference_cell_outlines_original_not_supercell():
    base = bulk("NaCl", "rocksalt", a=5.64)
    supercell = Structure.from_ase(base.repeat((2, 2, 1)))
    renderer = StructureRenderer(pv.Plotter(off_screen=True))

    # Default: the wireframe follows the (super)cell that owns the atoms.
    renderer.set_reference_cell(None)
    renderer.set_structure(supercell)
    supercell_extent = _outline_extent(renderer)

    # With a reference cell, the wireframe shrinks to the original unit cell
    # while all supercell atoms remain on screen.
    renderer.set_reference_cell(np.asarray(base.cell))
    renderer.set_structure(supercell)
    unit_extent = _outline_extent(renderer)

    assert renderer.atom_count == 4 * len(base)  # 2×2×1 supercell atoms still shown
    assert np.all(unit_extent < supercell_extent - 1e-6)  # smaller outline


def test_cell_edges_scale_with_periodic_dimension():
    a, b, c = np.eye(3)
    assert _cell_edges([a]).n_lines == 1  # 1D polymer: a single segment
    assert _cell_edges([a, b]).n_lines == 4  # 2D slab: a parallelogram
    assert _cell_edges([a, b, c]).n_lines == 12  # 3D crystal: the full box


def test_slab_cell_box_is_flat_not_500_angstroms():
    """A 2D slab must outline its in-plane cell, not a box stretched along the
    formal 500 Å vacuum vector CRYSTAL writes for the aperiodic direction."""
    from ase.build import fcc111

    slab = fcc111("Pt", size=(2, 2, 3), vacuum=0.0)
    cell = np.asarray(slab.get_cell(), dtype=float)
    cell[2] = [0.0, 0.0, 500.0]  # CRYSTAL's aperiodic placeholder
    slab.set_cell(cell)
    slab.set_pbc((True, True, False))

    renderer = StructureRenderer(pv.Plotter(off_screen=True))
    renderer.set_structure(Structure.from_ase(slab))

    extent = _outline_extent(renderer)
    assert extent[2] < 1.0  # the box has no depth along the non-periodic axis
    assert extent[0] > 1.0 and extent[1] > 1.0  # but spans the periodic plane


def test_the_abc_gizmo_lives_in_screen_space_not_in_the_scene():
    """It is pinned to a viewport corner, so it stays put whatever the camera
    does. As a scene actor it moved with every view change — the three axis
    alignments each put it somewhere different, which is what a gizmo must not
    do. Being in screen space, it contributes no actors to the renderer."""
    renderer = StructureRenderer(pv.Plotter(off_screen=True))
    periodic = Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64))

    renderer.set_structure(periodic)

    assert renderer._orientation_widget is not None
    # an arrow and a label per periodic direction, plus the invisible prop that
    # widens the bounds so the labels aren't clipped at the viewport edge
    assert renderer._lattice_marker().assembly.GetParts().GetNumberOfItems() == 3 * 2 + 1


def test_the_gizmo_shows_one_arrow_per_periodic_direction():
    """A slab must not sprout a c arrow along CRYSTAL's 500 Å vacuum vector."""
    from ase.build import fcc111

    slab = fcc111("Pt", size=(2, 2, 2), vacuum=0.0)
    cell = np.asarray(slab.get_cell(), dtype=float)
    cell[2] = [0.0, 0.0, 500.0]
    slab.set_cell(cell)
    slab.set_pbc((True, True, False))
    renderer = StructureRenderer(pv.Plotter(off_screen=True))

    renderer.set_structure(Structure.from_ase(slab))

    assert renderer._lattice_marker().assembly.GetParts().GetNumberOfItems() == 2 * 2 + 1  # a and b only


def _marker_props(marker):
    parts = marker.assembly.GetParts()
    parts.InitTraversal()
    return [parts.GetNextProp() for _ in range(parts.GetNumberOfItems())]


def _letter_centres(marker):
    """Where each letter was put by the last ``face``: its matrix's translation."""
    return [np.array([actor.GetUserMatrix().GetElement(row, 3) for row in range(3)])
            for actor, _tip, _w, _h in marker.letters._letters]


def _screen(vector, camera):
    """``vector`` as seen on screen: its part across the line of sight."""
    forward = np.array(camera.GetDirectionOfProjection())
    forward /= np.linalg.norm(forward)
    return vector - (vector @ forward) * forward


def test_the_gizmo_letters_are_geometry_not_screen_text():
    """Screen text is laid out in pixels, and a supersampled export, rendered
    in tiles, scaled it a second time: the letters came out three times too
    large beside arrows that kept their size. As meshes in the marker's own
    space they scale with the arrows, whatever the export does."""
    import vtk

    renderer = StructureRenderer(pv.Plotter(off_screen=True))
    renderer.set_structure(Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64)))
    props = _marker_props(renderer._lattice_marker())

    assert not any(isinstance(p, vtk.vtkActor2D) for p in props)
    assert all(isinstance(p, vtk.vtkActor) for p in props)
    assert len(renderer._lattice_marker().letters) == 3


@pytest.mark.parametrize("azimuth, elevation", [(35, 25), (-60, 10), (150, -40)])
def test_each_letter_sits_beyond_its_own_tip_on_screen(azimuth, elevation):
    """Centred on the line its arrow makes on screen, past the tip: read as
    the continuation of its own axis, never as a neighbour's. Its letters used
    to be drawn up and to the right of the tip whichever way the axis pointed,
    which put them beside, or on, the wrong arrow."""
    plotter = pv.Plotter(off_screen=True)
    renderer = StructureRenderer(plotter)
    renderer.set_structure(Structure.from_ase(bulk("ZnO", "wurtzite", a=3.25, c=5.2)))
    camera = plotter.camera
    camera.Azimuth(azimuth)
    camera.Elevation(elevation)
    camera.OrthogonalizeViewUp()
    marker = renderer._lattice_marker()

    marker.letters.face(camera)

    for (_actor, tip, _w, _h), centre in zip(marker.letters._letters, _letter_centres(marker)):
        along = _screen(tip, camera)
        if np.linalg.norm(along) < 0.35 * np.linalg.norm(tip):
            continue    # nearly head-on: eased aside on purpose (see the next test)
        offset = _screen(centre - tip, camera)
        unit = along / np.linalg.norm(along)
        assert offset @ unit > 0                                   # past the tip
        assert np.linalg.norm(offset - (offset @ unit) * unit) < 1e-6 * np.linalg.norm(offset) + 1e-9


def test_a_letter_turns_to_face_the_camera():
    """Never edge-on, as fixed 3D text would be when its axis points at the viewer."""
    plotter = pv.Plotter(off_screen=True)
    renderer = StructureRenderer(plotter)
    renderer.set_structure(Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64)))
    marker = renderer._lattice_marker()
    marker.letters.face(plotter.camera)

    forward = np.array(plotter.camera.GetDirectionOfProjection())
    for actor, _tip, _w, _h in marker.letters._letters:
        normal = np.array([actor.GetUserMatrix().GetElement(row, 2) for row in range(3)])
        assert normal @ forward == pytest.approx(-1.0)              # facing the viewer


def test_a_head_on_axis_puts_its_letter_where_the_others_are_not():
    """Looking down a, its arrow is a dot at the origin, where b and c start.
    Its letter goes to the side they leave empty, not on top of them."""
    plotter = pv.Plotter(off_screen=True)
    renderer = StructureRenderer(plotter)
    renderer.set_structure(Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64, cubic=True)))
    plotter.view_vector((-1.0, 0.0, 0.0), viewup=(0.0, 0.0, 1.0))   # down a
    marker = renderer._lattice_marker()

    marker.letters.face(plotter.camera)

    camera = plotter.camera
    a_letter = _screen(_letter_centres(marker)[0], camera)
    for _actor, tip, _w, _h in marker.letters._letters[1:]:
        assert a_letter @ _screen(tip, camera) < 0                 # away from b and from c


def test_both_corner_markers_are_drawn_to_one_plan():
    """The a/b/c gizmo and the x/y/z marker are drawn alike. pyvista's stock
    marker is thin line shafts, small cones and black letters, unlike the
    gizmo, so both are built here, and only the letters tell them apart."""
    renderer = StructureRenderer(pv.Plotter(off_screen=True))
    renderer.set_structure(Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64)))
    lattice, cartesian = renderer._lattice_marker(), renderer._cartesian_marker()

    arrows = [[p for p in _marker_props(m)[0::2][:3]] for m in (lattice, cartesian)]
    for ours, theirs in zip(*arrows):
        assert ours.GetProperty().GetColor() == theirs.GetProperty().GetColor()
        assert ours.GetMapper().GetInput().n_points == theirs.GetMapper().GetInput().n_points
        assert ours.GetProperty().GetLighting() == theirs.GetProperty().GetLighting()
    # Letters drawn at one size: the same font height for each.
    sizes = [[actor.GetMapper().GetInput().bounds for actor, *_ in m.letters._letters]
             for m in (lattice, cartesian)]
    assert all(b[3] - b[2] > 0 for marker in sizes for b in marker)


def test_the_gizmo_letters_are_coloured_like_their_own_arrows():
    """The stock letters are black. Here each takes its axis's colour, which
    works because it stands clear of the arrow rather than across it."""
    from crystalline.viz.renderer import _LATTICE_COLORS, _hex_to_rgb

    renderer = StructureRenderer(pv.Plotter(off_screen=True))
    renderer.set_structure(Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64)))

    for (actor, *_), colour in zip(renderer._lattice_marker().letters._letters, _LATTICE_COLORS):
        assert actor.GetProperty().GetColor() == pytest.approx(
            tuple(c / 255.0 for c in _hex_to_rgb(colour)))


def test_a_non_periodic_structure_has_no_gizmo():
    renderer = StructureRenderer(pv.Plotter(off_screen=True))
    mol = Structure.empty()
    mol.add_atom("O", [0.0, 0.0, 0.0])
    mol.add_atom("H", [0.96, 0.0, 0.0])

    renderer.set_structure(mol)  # no lattice to point at, no crash

    assert renderer._lattice_marker() is None


def test_settings_toggle_bonds_cell_and_polyhedra():
    nacl = Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64, cubic=True))
    renderer = StructureRenderer(pv.Plotter(off_screen=True))
    renderer.set_structure(nacl)
    assert renderer._bond_actor is not None
    # Polyhedra are off until asked for: they enclose the atoms they are built
    # from, so a first look at a structure would be a first look at solids.
    assert renderer._polyhedra_actor is None

    renderer.set_settings(RenderSettings(show_polyhedra=True))
    assert renderer._polyhedra_actor is not None  # octahedra drawn

    renderer.set_settings(
        RenderSettings(show_bonds=False, show_cell=False, show_polyhedra=False)
    )
    assert renderer._bond_actor is None and renderer._cell_actor is None
    assert renderer._polyhedra_actor is None


class _Held:
    """A stand-in for a view's background runner: holds each job until released."""

    def __init__(self):
        self.jobs = []

    def __call__(self, job, done):
        self.jobs.append((job, done))

    def release(self, index=0):
        job, done = self.jobs.pop(index)
        done(job())


def _held_renderer():
    renderer = StructureRenderer(pv.Plotter(off_screen=True))
    held = _Held()
    renderer.run_in_background = held
    renderer.set_structure(Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64, cubic=True)))
    return renderer, held


def test_ticking_polyhedra_does_not_wait_for_the_analysis():
    """CrystalNN takes a second or more on a few hundred atoms, plus its import
    the first time: run where the view runs things, the scene is drawn at once
    and the polyhedra join it when the analysis is done."""
    renderer, held = _held_renderer()

    renderer.set_settings(RenderSettings(show_polyhedra=True))
    assert renderer._polyhedra_actor is None          # not yet: the scene did not wait
    assert renderer._bond_actor is not None           # the rest of it is there
    assert len(held.jobs) == 1

    held.release()
    assert renderer._polyhedra_actor is not None      # and now they are


def test_an_analysis_is_asked_for_once_and_then_reused():
    renderer, held = _held_renderer()
    renderer.set_settings(RenderSettings(show_polyhedra=True))
    renderer.set_settings(RenderSettings(show_polyhedra=True, polyhedra_opacity=0.5))
    assert len(held.jobs) == 1                        # the same geometry: one job

    held.release()
    renderer.set_settings(RenderSettings(show_polyhedra=True, polyhedra_opacity=0.8))
    assert not held.jobs and renderer._polyhedra_actor is not None   # from the cache


def test_polyhedra_turned_off_meanwhile_are_not_drawn_when_ready():
    renderer, held = _held_renderer()
    renderer.set_settings(RenderSettings(show_polyhedra=True))
    renderer.set_settings(RenderSettings(show_polyhedra=False))

    held.release()

    assert renderer._polyhedra_actor is None
    renderer.set_settings(RenderSettings(show_polyhedra=True))
    assert renderer._polyhedra_actor is not None and not held.jobs   # but kept for later


def test_an_analysis_overtaken_by_an_edit_does_not_draw_the_old_geometry():
    renderer, held = _held_renderer()
    renderer.set_settings(RenderSettings(show_polyhedra=True))
    structure = renderer._structure
    structure.move_atom(0, structure.positions[0] + [0.3, 0.0, 0.0])
    renderer.refresh()
    assert len(held.jobs) == 2                        # one per geometry

    held.release(0)                                   # the old one comes back first
    assert renderer._polyhedra_actor is None
    held.release(0)
    assert renderer._polyhedra_actor is not None


def test_polyhedron_outline_shows_real_edges_only():
    """A cubic 8-coordination hull outlines its 12 edges — the triangulation's
    6 coplanar face diagonals must not show (they do unless the hull's simplices
    are consistently wound)."""
    from crystalline.viz.renderer import _POLYHEDRA_EDGE_ANGLE, _hull_mesh

    cube = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float)
    mesh = _hull_mesh([(20, cube)], {})
    edges = mesh.extract_feature_edges(
        feature_angle=_POLYHEDRA_EDGE_ANGLE,
        boundary_edges=False,
        non_manifold_edges=False,
        manifold_edges=False,
    )
    assert edges.n_cells == 12


def test_edge_sharing_polyhedra_keep_their_shared_edge():
    """Neighbouring polyhedra share ligand atoms; welding those points would fuse
    the two solids and drop the shared edge out of the outline."""
    from crystalline.viz.renderer import _POLYHEDRA_EDGE_ANGLE, _hull_mesh

    octa = np.array(
        [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=float
    )
    shifted = octa + np.array([2.0, 0.0, 0.0])  # shares the [1,0,0] vertex
    mesh = _hull_mesh([(11, octa), (11, shifted)], {})
    edges = mesh.extract_feature_edges(
        feature_angle=_POLYHEDRA_EDGE_ANGLE,
        boundary_edges=False,
        non_manifold_edges=False,
        manifold_edges=False,
    )
    assert edges.n_cells == 24  # 12 per octahedron, none lost to the shared vertex


def test_polyhedra_get_an_outline_actor_and_a_translucent_default():
    nacl = Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64, cubic=True))
    assert RenderSettings().polyhedra_opacity == 0.3  # see through to the atoms inside

    renderer = StructureRenderer(pv.Plotter(off_screen=True))
    renderer.set_structure(nacl)
    renderer.set_settings(RenderSettings(show_polyhedra=True))
    assert renderer._polyhedra_edge_actor is not None
    assert renderer._polyhedra_edge_actor.GetMapper().GetInput().GetNumberOfCells() > 0

    renderer.set_settings(RenderSettings(show_polyhedra=False))
    assert renderer._polyhedra_edge_actor is None  # outline goes with the polyhedra


def test_measurement_annotations_are_drawn_and_survive_a_rebuild():
    from crystalline.core import measure as measure_mod

    water = Structure.empty()
    water.add_atom("O", [0.0, 0.0, 0.0])
    water.add_atom("H", [0.96, 0.0, 0.0])
    water.add_atom("H", [-0.24, 0.93, 0.0])

    renderer = StructureRenderer(pv.Plotter(off_screen=True))
    renderer.set_structure(water)
    assert renderer._annotation_actors == []  # nothing measured yet

    positions, symbols = water.positions, water.symbols
    renderer.set_annotations(
        [
            measure_mod.measure(positions, symbols, [0, 1]),        # distance
            measure_mod.measure(positions, symbols, [1, 0, 2]),     # angle
            measure_mod.measure(positions, symbols, [0]),           # point
        ]
    )
    drawn = len(renderer._annotation_actors)
    assert drawn >= 4  # two paths, a point marker, and the labels

    # An edit or a settings change clears the plotter — annotations must come back.
    renderer.set_settings(RenderSettings(show_bonds=False))
    assert len(renderer._annotation_actors) == drawn

    renderer.set_annotations([])
    assert renderer._annotation_actors == []


def test_point_annotation_has_no_floating_label():
    """A point carries no label — its coordinates are in the list — only the marker is drawn."""
    from crystalline.core import measure as measure_mod

    water = Structure.empty()
    water.add_atom("O", [0.0, 0.0, 0.0])
    water.add_atom("H", [0.96, 0.0, 0.0])
    water.add_atom("H", [-0.24, 0.93, 0.0])
    renderer = StructureRenderer(pv.Plotter(off_screen=True))
    renderer.set_structure(water)

    renderer.set_annotations([measure_mod.measure(water.positions, water.symbols, [0])])
    assert len(renderer._annotation_actors) == 1  # just the marker, no label actor


def test_measurement_colours_come_from_settings():
    from crystalline.core import measure as measure_mod

    water = Structure.empty()
    water.add_atom("O", [0.0, 0.0, 0.0])
    water.add_atom("H", [0.96, 0.0, 0.0])
    renderer = StructureRenderer(
        pv.Plotter(off_screen=True), RenderSettings(measure_line_color="#ff0000")
    )
    renderer.set_structure(water)
    renderer.set_annotations([measure_mod.measure(water.positions, water.symbols, [0, 1])])

    line_actor = renderer._annotation_actors[0]
    assert np.allclose(line_actor.GetProperty().GetColor(), (1.0, 0.0, 0.0), atol=1e-3)


def test_a_measurement_line_is_drawn_as_thick_as_it_says():
    import dataclasses

    from crystalline.core import measure as measure_mod

    water = Structure.empty()
    water.add_atom("O", [0.0, 0.0, 0.0])
    water.add_atom("H", [0.96, 0.0, 0.0])
    renderer = StructureRenderer(pv.Plotter(off_screen=True))
    renderer.set_structure(water)
    distance = measure_mod.measure(water.positions, water.symbols, [0, 1])

    def drawn_thickness():
        tube = renderer._annotation_actors[0].GetMapper().GetInput()
        return np.ptp(np.array(tube.GetBounds()).reshape(3, 2)[1:], axis=1).max()

    renderer.set_annotations([distance])
    assert drawn_thickness() == pytest.approx(measure_mod.DEFAULT_THICKNESS, rel=0.05)
    renderer.set_annotations([dataclasses.replace(distance, thickness=0.4)])
    assert drawn_thickness() == pytest.approx(0.4, rel=0.05)


def test_per_item_measurement_colour_overrides_the_group_default():
    import dataclasses

    from crystalline.core import measure as measure_mod

    water = Structure.empty()
    water.add_atom("O", [0.0, 0.0, 0.0])
    water.add_atom("H", [0.96, 0.0, 0.0])
    renderer = StructureRenderer(
        pv.Plotter(off_screen=True), RenderSettings(measure_line_color="#ff0000")
    )
    renderer.set_structure(water)

    dist = measure_mod.measure(water.positions, water.symbols, [0, 1])
    recoloured = dataclasses.replace(dist, color="#00ff00")  # this item is green
    renderer.set_annotations([recoloured])

    colour = renderer._annotation_actors[0].GetProperty().GetColor()
    assert np.allclose(colour, (0.0, 1.0, 0.0), atol=1e-3)  # the item's colour, not the red default


def test_hydrogen_bonds_follow_a_phonon_animation():
    """The H-bond overlay must move with the atoms during animation (via
    ``update_positions``), not stay pinned to the equilibrium geometry."""
    dimer = Structure.empty()
    for sym, pos in (
        ("O", [0, 0, 0]), ("H", [0.97, 0, 0]), ("H", [-0.3, 0.9, 0]),
        ("O", [2.8, 0, 0]), ("H", [3.77, 0.2, 0]), ("H", [2.5, -0.9, 0]),
    ):
        dimer.add_atom(sym, pos)
    renderer = StructureRenderer(pv.Plotter(off_screen=True))
    renderer.set_structure(dimer)
    assert renderer._hbond_actor is not None  # the O–H···O contact is drawn
    before = np.array(renderer._hbond_actor.GetBounds())

    moved = dimer.positions.copy()
    moved[3:] += [0.6, 0.0, 0.0]  # push the acceptor water away
    renderer.update_positions(moved)
    after = np.array(renderer._hbond_actor.GetBounds())
    assert not np.allclose(before, after)  # the dashed bond followed the atoms

    far = dimer.positions.copy()
    far[3:] += [3.0, 0.0, 0.0]  # far enough that it's no longer a hydrogen bond
    renderer.update_positions(far)
    assert renderer._hbond_actor is None


def test_annotations_never_become_pick_targets():
    """Picking must still hit atoms, not a measurement drawn over them."""
    from crystalline.core import measure as measure_mod

    water = Structure.empty()
    water.add_atom("O", [0.0, 0.0, 0.0])
    water.add_atom("H", [0.96, 0.0, 0.0])

    renderer = StructureRenderer(pv.Plotter(off_screen=True))
    renderer.set_structure(water)
    renderer.set_annotations([measure_mod.measure(water.positions, water.symbols, [0, 1])])
    assert renderer._annotation_actors
    for actor in renderer._annotation_actors:
        assert actor.GetPickable() == 0


def test_polyhedra_follow_the_atoms_during_animation():
    """A phonon animation moves atoms via update_positions; the coordination
    polyhedra (and their outline) have to travel with their ligands."""
    from crystalline.core.cells import CellView, as_view, complete_boundary, tile_supercell

    src = Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64, cubic=True))
    analysis, _ = tile_supercell(as_view(src, CellView.CRYSTALLOGRAPHIC), (1, 1, 1), None)
    packed, _ = complete_boundary(analysis, None)

    renderer = StructureRenderer(pv.Plotter(off_screen=True))
    renderer.set_settings(RenderSettings(show_polyhedra=True))
    renderer.set_structure(packed, bond_structure=analysis)
    assert renderer._polyhedra_follow is not None  # every vertex matched an atom
    faces_before = renderer._polyhedra_mesh_obj.points.copy()
    edges_before = renderer._polyhedra_edge_mesh.points.copy()

    # A rigid shift of every atom must shift every hull vertex by exactly that.
    shift = np.array([0.13, -0.07, 0.21])
    renderer.update_positions(packed.positions + shift)
    assert np.allclose(renderer._polyhedra_mesh_obj.points - faces_before, shift)
    assert np.allclose(renderer._polyhedra_edge_mesh.points - edges_before, shift)

    # A per-atom displacement lands each vertex on its own displaced atom.
    rng = np.random.default_rng(0)
    displaced = packed.positions + rng.normal(scale=0.05, size=packed.positions.shape)
    renderer.update_positions(displaced)
    index, offset = renderer._polyhedra_follow
    assert np.allclose(renderer._polyhedra_mesh_obj.points, displaced[index] + offset)


def test_polyhedra_are_drawn_on_boundary_completed_images():
    """The displayed cell is boundary-completed, so a corner cation appears at
    several cell positions; each of those must be coordinated, not just the one
    atom the (pre-packing) analysis cell knows about."""
    from crystalline.core.cells import CellView, as_view, complete_boundary, tile_supercell

    src = Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64, cubic=True))
    analysis, _ = tile_supercell(as_view(src, CellView.CRYSTALLOGRAPHIC), (1, 1, 1), None)
    packed, _ = complete_boundary(analysis, None)
    assert len(packed) > len(analysis)  # genuinely packed with image atoms

    renderer = StructureRenderer(pv.Plotter(off_screen=True))
    renderer.set_settings(RenderSettings(show_polyhedra=True))
    renderer.set_structure(packed, bond_structure=analysis)

    from crystalline.core.bonds import connectivity

    analysed = connectivity(analysis, RenderSettings().polyhedra_min_vertices)
    centres = {int(z) for z, _c, _l in analysed.polyhedra}
    shown_centres = sum(int((packed.numbers == z).sum()) for z in centres)
    assert shown_centres > len(analysed.polyhedra)  # the bug: images were left bare

    # every shown centre contributes a hull, so the mesh spans the packed cell
    mesh_extent = np.array(renderer._polyhedra_actor.GetBounds()).reshape(3, 2)
    atoms_extent = np.array([packed.positions.min(axis=0), packed.positions.max(axis=0)]).T
    assert np.all(mesh_extent[:, 0] <= atoms_extent[:, 0] + 1e-6)
    assert np.all(mesh_extent[:, 1] >= atoms_extent[:, 1] - 1e-6)


def test_scene_settings_and_atom_labels():
    nacl = Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64, cubic=True))
    renderer = StructureRenderer(pv.Plotter(off_screen=True))
    renderer.set_structure(nacl)
    assert renderer._label_actor is None  # labels off by default

    renderer.set_settings(
        RenderSettings(
            show_atom_labels=True,
            background_color="black",
            parallel_projection=True,
            show_orientation_axes=True,
        )
    )
    assert renderer._label_actor is not None  # element labels drawn
    assert renderer.plotter.camera.GetParallelProjection() == 1  # orthographic applied


def test_every_3d_label_is_in_one_face():
    """Atom labels used VTK's built-in Arial while the symmetry labels beside
    them were DejaVu Sans, which has the Greek and Å the others need."""
    from crystalline.viz.fonts import unicode_font

    renderer = StructureRenderer(pv.Plotter(off_screen=True))
    renderer.set_structure(Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64, cubic=True)))
    renderer.set_settings(RenderSettings(show_atom_labels=True))

    text = renderer._label_actor.GetMapper().GetInputAlgorithm().GetTextProperty()
    assert text.GetFontFile() == unicode_font()


def test_default_projection_is_parallel():
    # New structures render orthographic (parallel) by default.
    assert RenderSettings().parallel_projection is True
    renderer = StructureRenderer(pv.Plotter(off_screen=True))
    renderer.set_structure(Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64)))
    assert renderer.plotter.camera.GetParallelProjection() == 1


def test_refresh_preserves_zoom_under_parallel_projection():
    """Editing (e.g. deleting an atom) rebuilds the scene; the user's zoom must
    survive. Under parallel projection zoom is the camera's parallel scale, which
    ``camera_position`` doesn't carry — so a naive save/restore let the auto-fit
    zoom back out on every edit."""
    renderer = StructureRenderer(pv.Plotter(off_screen=True))  # parallel by default
    structure = Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64).repeat((2, 2, 2)))
    renderer.set_structure(structure)

    renderer.plotter.camera.Zoom(2.5)  # user zooms in
    zoomed = renderer.plotter.camera.GetParallelScale()

    structure.remove_atoms([0])  # an edit -> refresh() rebuilds the scene
    renderer.refresh()

    assert np.isclose(renderer.plotter.camera.GetParallelScale(), zoomed)


def test_atom_labels_suppressed_for_large_cells():
    big = Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64).repeat((6, 6, 6)))  # 432 atoms
    renderer = StructureRenderer(pv.Plotter(off_screen=True))
    renderer.set_structure(big)
    renderer.set_settings(RenderSettings(show_atom_labels=True))
    assert renderer.atom_count > 400
    assert renderer._label_actor is None  # too many atoms to label legibly


def test_atom_colour_overrides_apply_per_element():
    from crystalline.viz.renderer import _hex_to_rgb

    assert list(_hex_to_rgb("#ff8800")) == [255, 136, 0]
    assert list(_hex_to_rgb("#f80")) == [255, 136, 0]  # short form

    nacl = Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64, cubic=True))
    renderer = StructureRenderer(pv.Plotter(off_screen=True))
    renderer.set_structure(nacl)
    renderer.set_settings(RenderSettings(atom_colors=((11, "#ff0000"),)))  # Na -> red
    rgb = renderer._rgb_for(np.array([11, 17, 11]))
    assert list(rgb[0]) == [255, 0, 0] and list(rgb[2]) == [255, 0, 0]  # both Na red
    assert list(rgb[1]) != [255, 0, 0]  # Cl keeps its Jmol colour


def test_selected_group_moves_together_on_drag():
    # A non-periodic cluster (no periodic images to confuse the group).
    s = Structure.empty()
    for k in range(6):
        s.add_atom("C", [k * 1.6, 0.0, 0.0])
    renderer = StructureRenderer(pv.Plotter(off_screen=True))
    renderer.set_structure(s)

    # With no selection, only the grabbed atom's (empty) image set moves with it.
    assert renderer.active_move_group(2) == []

    # Selecting {2,3,4} and grabbing 3 drags the whole selection as one piece.
    renderer.highlight([2, 3, 4])
    assert renderer.active_move_group(3) == [2, 4]
    assert renderer.active_move_group(0) == []  # grabbing outside the selection

    renderer.preview_atom_position(3, np.array([3 * 1.6, 0.0, 2.0]))  # shift +2 in z
    for i in (2, 3, 4):
        assert np.isclose(renderer.rendered_atom_position(i)[2], 2.0)
    for i in (0, 1, 5):
        assert np.isclose(renderer.rendered_atom_position(i)[2], 0.0)  # untouched


def test_bonds_draw_with_a_single_fixed_colour():
    nacl = Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64, cubic=True))
    renderer = StructureRenderer(pv.Plotter(off_screen=True))
    renderer.set_structure(nacl)
    assert renderer._bond_actor is not None  # bonds still drawn, just no colour options


def test_hydrogen_bonds_drawn_by_default_and_toggle_off():
    from ase import Atoms

    dimer = Structure.from_ase(Atoms(
        "OH2OH2",
        positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0],
                   [2.85, 0, 0], [3.81, 0.2, 0], [2.61, -0.93, 0]],
        pbc=False,
    ))
    renderer = StructureRenderer(pv.Plotter(off_screen=True))
    assert RenderSettings().show_hydrogen_bonds is True  # on by default
    renderer.set_structure(dimer)
    assert renderer._hbond_actor is not None  # the O–H···O contact is drawn

    renderer.set_settings(RenderSettings(show_hydrogen_bonds=False))
    assert renderer._hbond_actor is None


def test_hydrogen_bonds_follow_the_atoms_during_animation():
    """Animation moves atoms via ``update_positions`` (no full rebuild); the
    hydrogen bonds must move with them and vanish when the contact breaks."""
    from ase import Atoms

    dimer = Structure.from_ase(Atoms(
        "OH2OH2",
        positions=[[0, 0, 0], [0.97, 0, 0], [-0.3, 0.9, 0],
                   [2.8, 0, 0], [3.77, 0.2, 0], [2.5, -0.9, 0]],
        pbc=False,
    ))
    renderer = StructureRenderer(pv.Plotter(off_screen=True))
    renderer.set_structure(dimer)
    xmax_before = renderer._hbond_actor.GetBounds()[1]

    moved = dimer.positions.copy()
    moved[3:] += [0.6, 0.0, 0.0]  # push the acceptor water out along +x
    renderer.update_positions(moved)
    assert renderer._hbond_actor.GetBounds()[1] > xmax_before  # the bond stretched with it

    far = dimer.positions.copy()
    far[3:] += [3.0, 0.0, 0.0]  # break the contact entirely
    renderer.update_positions(far)
    assert renderer._hbond_actor is None


def test_dashed_lines_breaks_a_segment_into_pieces():
    from crystalline.viz.renderer import _dashed_lines

    seg = np.array([[[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]]])  # one 3 Å segment
    solid = _dashed_lines(seg, dash=3.0, gap=0.0)
    dashed = _dashed_lines(seg, dash=0.3, gap=0.2)
    assert dashed.n_lines > solid.n_lines  # dashing yields many short line cells
    assert _dashed_lines(np.empty((0, 2, 3)), 0.3, 0.2) is None  # nothing to draw


def test_view_up_vector_is_orthonormal_to_direction():
    from crystalline.ui.viewport import Viewport

    cell = np.array([[4.0, 0.0, 0.0], [1.0, 3.5, 0.0], [0.5, 0.4, 5.0]])
    for axis in range(3):
        direction = cell[axis] / np.linalg.norm(cell[axis])
        up = Viewport._up_for(direction, cell, axis)
        assert abs(np.dot(up, direction)) < 1e-9  # perpendicular to the view direction
        assert abs(np.linalg.norm(up) - 1.0) < 1e-9  # unit length
    # No cell → a world axis not parallel to the view direction.
    up = Viewport._up_for(np.array([0.0, 0.0, 1.0]), None, 2)
    assert abs(np.dot(up, [0.0, 0.0, 1.0])) < 1e-9


def test_bonds_drop_cation_cation_pairs():
    # Two Na (both cations) close together must NOT bond; Na-Cl must.
    na2 = Structure.empty()
    na2.add_atom("Na", [0, 0, 0])
    na2.add_atom("Na", [2.5, 0, 0])
    i, j = _bonded_pairs(na2.positions, na2.numbers, 1.15)
    assert len(i) == 0  # cation-cation excluded

    nacl = Structure.empty()
    nacl.add_atom("Na", [0, 0, 0])
    nacl.add_atom("Cl", [2.5, 0, 0])
    i, j = _bonded_pairs(nacl.positions, nacl.numbers, 1.15)
    assert len(i) == 1  # cation-anion kept


def test_periodic_images_move_together_on_preview():
    # A cell with an atom and its exact lattice image, a distinct same-element
    # atom, and a different element sitting on a lattice point.
    s = Structure.empty()
    s.set_cell(np.diag([5.0, 5.0, 5.0]), periodic=True)
    s.add_atom("Na", [0.0, 0.0, 0.0])  # 0
    s.add_atom("Na", [5.0, 0.0, 0.0])  # 1: periodic image of 0 (a-translation)
    s.add_atom("Na", [2.0, 2.0, 2.0])  # 2: a distinct Na, not an image
    s.add_atom("Cl", [0.0, 5.0, 0.0])  # 3: on a lattice point but different element
    renderer = StructureRenderer(pv.Plotter(off_screen=True))
    renderer.set_structure(s)

    assert renderer.periodic_image_indices(0) == [1]
    assert renderer.periodic_image_indices(2) == []  # no image of the interior atom

    # Previewing a drag of atom 0 shifts its image 1 by the same vector; the
    # unrelated atoms stay put.
    renderer.preview_atom_position(0, np.array([0.5, 0.0, 0.0]))
    assert np.allclose(renderer.rendered_atom_position(0), [0.5, 0.0, 0.0])
    assert np.allclose(renderer.rendered_atom_position(1), [5.5, 0.0, 0.0])
    assert np.allclose(renderer.rendered_atom_position(2), [2.0, 2.0, 2.0])
    assert np.allclose(renderer.rendered_atom_position(3), [0.0, 5.0, 0.0])


def test_periodic_images_span_a_supercell_via_reference_cell():
    base = bulk("NaCl", "rocksalt", a=5.64)
    supercell = Structure.from_ase(base.repeat((2, 2, 2)))  # 16 atoms
    renderer = StructureRenderer(pv.Plotter(off_screen=True))
    # The reference cell (original unit cell) defines the periodicity, so each
    # site has one image per supercell tile.
    renderer.set_reference_cell(np.asarray(base.cell))
    renderer.set_structure(supercell)

    images = renderer.periodic_image_indices(0)
    assert len(images) == 7  # 2×2×2 tiles → 8 copies of the site, minus itself
    assert all(supercell.numbers[i] == supercell.numbers[0] for i in images)


# ── phonon displacement arrows ────────────────────────────────────────────
def _two_atoms() -> Structure:
    s = Structure.empty()
    s.set_cell(np.eye(3) * 8, periodic=False)
    s.add_atom("C", [4.0, 4.0, 4.0])
    s.add_atom("O", [5.2, 4.0, 4.0])
    return s


def test_moving_atoms_to_where_they_are_drawn_does_nothing(monkeypatch):
    """Opening a file asked for that twice — an animation stopped that was not
    playing, a mode parked at rest — and each re-glyphed every atom and worked
    every bond out again."""
    renderer = StructureRenderer(pv.Plotter(off_screen=True))
    renderer.set_structure(_two_atoms())
    work = []
    monkeypatch.setattr(renderer, "_reglyph_atoms", lambda: work.append("reglyph"))
    here = renderer._positions.copy()

    renderer.update_positions(here)
    assert work == []                                       # nothing moved
    renderer.update_positions(here + 6e-17)                 # a mode at rest: cos(π/2) ≠ 0
    assert work == []

    renderer.set_bond_reference(here)                       # bonds fixed to where they are
    renderer.update_positions(here)
    assert work == []                                       # still nothing to do

    renderer.set_bond_reference(here + [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    renderer.update_positions(here)                          # same atoms, other bonding
    assert work == ["reglyph"]

    renderer.update_positions(here + 0.1)                   # and a real move is drawn
    assert work == ["reglyph", "reglyph"]


def test_a_rebuild_remembers_what_it_bonded_from(monkeypatch):
    """A rebuild takes its bond pairs from the reference when one is set, so that
    is what it has to record as the geometry on screen — not where the atoms are.
    Recording the atoms, a reference moved onto them read as no change at all,
    and the bonds of the geometry it replaced stayed on screen."""
    renderer = StructureRenderer(pv.Plotter(off_screen=True))
    renderer.set_structure(_two_atoms())
    here = renderer._positions.copy()
    apart = here + [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]]

    renderer.set_bond_reference(apart)       # bonds worked out from the atoms pulled apart
    renderer.refresh()                       # a rebuild: a setting changed, say
    work = []
    monkeypatch.setattr(renderer, "_reglyph_atoms", lambda: work.append("reglyph"))

    renderer.set_bond_reference(here)        # ...and now from where they actually are
    renderer.update_positions(here)          # atoms unmoved, but the bonding has changed

    assert work == ["reglyph"]


def _arrow_extent(renderer):
    """Longest side of the arrow actor's bounding box, in Angstrom."""
    bounds = np.array(renderer._arrow_actor.GetBounds()).reshape(3, 2)
    return float((bounds[:, 1] - bounds[:, 0]).max())


_ARROWS_ON = RenderSettings(show_mode_arrows=True, show_polyhedra=False)


def _arrow_renderer(settings: RenderSettings = _ARROWS_ON, structure=None):
    renderer = StructureRenderer(pv.Plotter(off_screen=True), settings)
    renderer.set_structure(structure if structure is not None else _two_atoms())
    return renderer


def test_arrows_are_off_until_asked_for():
    """The animation is the primary view; arrows on top of it are opt-in."""
    assert RenderSettings().show_mode_arrows is False

    renderer = StructureRenderer(pv.Plotter(off_screen=True))  # stock settings
    renderer.set_structure(_two_atoms())
    renderer.set_mode_vectors(np.array([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]]))

    assert renderer._arrow_actor is None


def test_mode_vectors_are_drawn_and_cleared():
    renderer = _arrow_renderer()
    assert renderer._arrow_actor is None  # nothing to show until a mode is chosen

    renderer.set_mode_vectors(np.array([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]]))
    assert renderer._arrow_actor is not None

    renderer.set_mode_vectors(None)
    assert renderer._arrow_actor is None


def test_every_arrow_is_drawn_at_the_same_length():
    """Arrows mark direction, not distance. Two atoms 10 Å apart moving apart by
    very different amounts must still get identically-sized arrows — so the span
    they cover is the separation plus two whole arrows, not one and a fraction."""
    structure = Structure.empty()
    structure.set_cell(np.eye(3) * 40, periodic=False)
    structure.add_atom("C", [0.0, 0.0, 0.0])
    structure.add_atom("C", [0.0, 0.0, 10.0])
    renderer = _arrow_renderer(
        RenderSettings(show_mode_arrows=True, show_polyhedra=False, mode_arrow_scale=2.0),
        structure,
    )

    # the far atom barely moves; its arrow must be as long as the near one's
    renderer.set_mode_vectors(np.array([[0.0, 0.0, -1.0], [0.0, 0.0, 0.2]]))

    assert _arrow_extent(renderer) == pytest.approx(10.0 + 2 * 2.0, abs=0.05)


def test_arrow_length_ignores_the_eigenvector_norm():
    """Eigenvectors are normalised over the whole cell, so their absolute size
    means nothing on screen: the setting alone fixes the drawn length."""
    renderer = _arrow_renderer(
        RenderSettings(show_mode_arrows=True, show_polyhedra=False, mode_arrow_scale=2.0)
    )

    renderer.set_mode_vectors(np.array([[0.0, 0.01, 0.0], [0.0, 0.0, 0.0]]))
    tiny = _arrow_extent(renderer)
    renderer.set_mode_vectors(np.array([[0.0, 100.0, 0.0], [0.0, 0.0, 0.0]]))
    huge = _arrow_extent(renderer)

    assert tiny == pytest.approx(huge, abs=1e-6)  # same drawn size either way
    assert huge == pytest.approx(2.0, abs=0.05)   # and it is the requested scale


def test_atoms_barely_involved_in_the_mode_get_no_arrow():
    """With every arrow the same length, an atom that hardly moves would
    otherwise be flagged as strongly as the one carrying the mode."""
    renderer = _arrow_renderer(
        RenderSettings(show_mode_arrows=True, show_polyhedra=False, mode_arrow_scale=2.0)
    )

    # second atom at 0.1% of the first: below the cut-off, so one arrow only
    renderer.set_mode_vectors(np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 0.001]]))

    assert _arrow_extent(renderer) == pytest.approx(2.0, abs=0.05)


def test_a_mismatched_or_null_mode_draws_no_arrows():
    """The shown structure can be swapped (supercell, cell view) under a
    selected mode; and an all-zero eigenvector has no direction to draw."""
    renderer = _arrow_renderer()

    renderer.set_mode_vectors(np.ones((5, 3)))  # five vectors, two atoms
    assert renderer._arrow_actor is None

    renderer.set_mode_vectors(np.zeros((2, 3)))
    assert renderer._arrow_actor is None


def test_arrows_can_be_switched_off_in_the_display_settings():
    renderer = _arrow_renderer()
    renderer.set_mode_vectors(np.array([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]]))
    assert renderer._arrow_actor is not None

    renderer.set_settings(RenderSettings(show_mode_arrows=False))
    assert renderer._arrow_actor is None

    renderer.set_settings(RenderSettings(show_mode_arrows=True))
    assert renderer._arrow_actor is not None  # and come back with the setting


def test_arrows_travel_with_the_atoms_during_an_animation():
    structure = _two_atoms()
    renderer = _arrow_renderer(structure=structure)
    renderer.set_mode_vectors(np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]))
    before = np.array(renderer._arrow_actor.GetBounds()).reshape(3, 2)[2]  # z range

    renderer.update_positions(structure.positions + np.array([0.0, 0.0, 3.0]))
    after = np.array(renderer._arrow_actor.GetBounds()).reshape(3, 2)[2]

    assert after == pytest.approx(before + 3.0, abs=1e-6)


# ── thermal ellipsoids (ADP) ──────────────────────────────────────────────
_ADP_ON = RenderSettings(show_adp_ellipsoids=True, show_polyhedra=False)
# A realistic room-temperature ADP: ~0.1 Å r.m.s. displacement.
_TYPICAL_ADP = np.diag([0.012, 0.008, 0.020])


def _adp_renderer(settings: RenderSettings = _ADP_ON, structure=None):
    renderer = StructureRenderer(pv.Plotter(off_screen=True), settings)
    renderer.set_structure(structure if structure is not None else _two_atoms())
    return renderer


def test_tensors_rebuild_the_scene_only_when_ellipsoids_are_drawn(monkeypatch):
    """Opening a file pushes its tensors — most often none — whether or not the
    ellipsoids are on; with them off nothing on screen changes, and the scene
    used to be built a second time for it."""
    tensors = np.tile(_TYPICAL_ADP, (2, 1, 1))
    off = _adp_renderer(RenderSettings(show_adp_ellipsoids=False))
    rebuilds = []
    monkeypatch.setattr(off, "_rebuild", lambda: rebuilds.append("off"))
    off.set_adp_tensors(None)
    off.set_adp_tensors(tensors)                     # stored, not drawn
    assert rebuilds == [] and off._adp_tensors is not None

    on = _adp_renderer()
    monkeypatch.setattr(on, "_rebuild", lambda: rebuilds.append("on"))
    on.set_adp_tensors(None)                         # none before, none now
    assert rebuilds == []
    on.set_adp_tensors(tensors)                      # drawn: rebuilt
    on.set_adp_tensors(None)                         # taken away: rebuilt
    assert rebuilds == ["on", "on"]


def test_ellipsoids_replace_the_atom_spheres():
    """The ellipsoid *is* the atom, as in ORTEP. Keeping the covalent-radius
    sphere as well would bury it — a 50% ellipsoid is a couple of tenths of an
    Angstrom across, the drawn atom several times that."""
    renderer = _adp_renderer()
    assert renderer._atom_actor is not None and renderer._adp_actor is None

    renderer.set_adp_tensors(np.tile(_TYPICAL_ADP, (2, 1, 1)))

    assert renderer._adp_actor is not None
    assert renderer._atom_actor is None  # every atom became an ellipsoid


def test_an_ellipsoid_is_picked_as_its_atom():
    """Picking must keep working when the sphere it used to hit is gone."""
    renderer = _adp_renderer()
    renderer.set_adp_tensors(np.tile(_TYPICAL_ADP, (2, 1, 1)))

    assert renderer.pick_atom_index(renderer._adp_actor, [5.2, 4.0, 4.0]) == 1
    assert renderer.pick_atom_index(renderer._adp_actor, [4.0, 4.0, 4.0]) == 0
    assert renderer.pick_atom_index(None, [4.0, 4.0, 4.0]) is None


def test_the_drawn_ellipsoid_has_the_tensor_s_size_and_orientation():
    """A tensor stretched along z must draw an ellipsoid stretched along z, at
    the semi-axis length the probability asks for."""
    structure = Structure.empty()
    structure.set_cell(np.eye(3) * 30, periodic=False)
    structure.add_atom("C", [0.0, 0.0, 0.0])
    probability = 0.5  # pinned, not the app default, so the arithmetic is explicit
    renderer = _adp_renderer(
        RenderSettings(show_adp_ellipsoids=True, show_polyhedra=False,
                       adp_probability=probability),
        structure,
    )

    renderer.set_adp_tensors(np.array([np.diag([0.01, 0.01, 0.04])]))

    from crystalline.core.adp import probability_scale

    extent = np.array(renderer._adp_actor.GetBounds()).reshape(3, 2)
    span = extent[:, 1] - extent[:, 0]
    expected = 2 * probability_scale(probability) * np.sqrt([0.01, 0.01, 0.04])
    assert np.allclose(span, expected, rtol=0.02)


def test_a_higher_probability_draws_a_bigger_ellipsoid():
    renderer = _adp_renderer(
        RenderSettings(show_adp_ellipsoids=True, show_polyhedra=False, adp_probability=0.5)
    )
    renderer.set_adp_tensors(np.tile(_TYPICAL_ADP, (2, 1, 1)))
    at_50 = np.array(renderer._adp_actor.GetBounds()).reshape(3, 2)

    renderer.set_settings(RenderSettings(show_adp_ellipsoids=True, show_polyhedra=False,
                                         adp_probability=0.99))
    at_99 = np.array(renderer._adp_actor.GetBounds()).reshape(3, 2)

    span_50 = (at_50[:, 1] - at_50[:, 0]).max()
    span_99 = (at_99[:, 1] - at_99[:, 0]).max()
    assert span_99 > span_50


def test_tensors_that_do_not_match_the_geometry_are_kept_but_not_drawn():
    """Switching cell view or supercell must not silently discard the file's
    ADPs, but must not draw them against the wrong atoms either."""
    renderer = _adp_renderer()

    renderer.set_adp_tensors(np.tile(_TYPICAL_ADP, (7, 1, 1)))  # seven tensors, two atoms

    assert renderer._adp_actor is None
    assert renderer._atom_actor is not None      # atoms stay drawn as spheres
    assert renderer._adp_tensors is not None     # ...and the tensors are still held


def test_an_atom_with_a_vanishing_tensor_keeps_its_sphere():
    """A null or clamped-flat tensor would render as an invisible speck; that
    atom is better drawn the ordinary way than not at all."""
    renderer = _adp_renderer()

    renderer.set_adp_tensors(np.array([_TYPICAL_ADP, np.zeros((3, 3))]))

    assert list(renderer._ellipsoid_atoms()) == [True, False]
    assert renderer._adp_actor is not None   # the first atom
    assert renderer._atom_actor is not None  # the second


def test_switching_ellipsoids_off_brings_the_spheres_back():
    renderer = _adp_renderer()
    renderer.set_adp_tensors(np.tile(_TYPICAL_ADP, (2, 1, 1)))
    assert renderer._atom_actor is None

    renderer.set_settings(RenderSettings(show_adp_ellipsoids=False))
    assert renderer._adp_actor is None
    assert renderer._atom_actor is not None

    renderer.set_adp_tensors(None)
    assert renderer._adp_actor is None


def test_ellipsoids_travel_with_the_atoms_during_an_animation():
    """A vibration moves the atoms; their displacement tensors don't change. So
    each ellipsoid must slide onto its own atom keeping its shape — not stay
    behind at the equilibrium site, and not be rebuilt every frame."""
    structure = _two_atoms()
    renderer = _adp_renderer(structure=structure)
    renderer.set_adp_tensors(np.array([_TYPICAL_ADP, _TYPICAL_ADP * 2]))
    equilibrium = structure.positions.copy()
    before = np.array(renderer._adp_mesh_obj.points)
    index, _offset = renderer._adp_follow

    # a per-atom displacement, as an eigenvector gives: the two atoms move
    # differently, so a rigid shift of the whole mesh would not do
    shift = np.array([[0.0, 0.0, 0.7], [0.3, 0.0, -0.2]])
    renderer.update_positions(equilibrium + shift)

    after = np.array(renderer._adp_mesh_obj.points)
    for atom in np.unique(index):
        vertices = index == atom
        assert np.allclose(after[vertices] - before[vertices], shift[atom])
        # shape and orientation untouched: only the centre moved
        assert np.allclose(
            after[vertices] - after[vertices].mean(axis=0),
            before[vertices] - before[vertices].mean(axis=0),
        )


def test_ellipsoids_return_to_rest_when_the_animation_stops():
    structure = _two_atoms()
    renderer = _adp_renderer(structure=structure)
    renderer.set_adp_tensors(np.tile(_TYPICAL_ADP, (2, 1, 1)))
    equilibrium = structure.positions.copy()
    at_rest = np.array(renderer._adp_mesh_obj.points)

    renderer.update_positions(equilibrium + np.array([[0.0, 0.0, 0.5], [0.0, 0.0, -0.5]]))
    renderer.update_positions(equilibrium)

    assert np.allclose(np.array(renderer._adp_mesh_obj.points), at_rest)


def test_atoms_still_drawn_as_spheres_animate_alongside_their_ellipsoid_neighbours():
    """A mixed cell — one atom with a usable tensor, one without — must animate
    as a whole, the sphere and the ellipsoid moving together."""
    structure = _two_atoms()
    renderer = _adp_renderer(structure=structure)
    renderer.set_adp_tensors(np.array([_TYPICAL_ADP, np.zeros((3, 3))]))
    assert renderer._adp_actor is not None and renderer._atom_actor is not None

    sphere_before = np.array(renderer._atom_actor.GetBounds()).reshape(3, 2)[2]
    ellipsoid_before = np.array(renderer._adp_actor.GetBounds()).reshape(3, 2)[2]

    renderer.update_positions(structure.positions + np.array([0.0, 0.0, 0.6]))

    assert np.allclose(
        np.array(renderer._atom_actor.GetBounds()).reshape(3, 2)[2], sphere_before + 0.6
    )
    assert np.allclose(
        np.array(renderer._adp_actor.GetBounds()).reshape(3, 2)[2], ellipsoid_before + 0.6
    )


def test_an_ellipsoid_can_be_grabbed_and_dragged_like_an_atom():
    """With ADPs shown the ellipsoid *is* the atom: it is what the user clicks,
    so it has to be what follows the cursor. Its sphere isn't even drawn."""
    structure = _two_atoms()
    renderer = _adp_renderer(structure=structure)
    renderer.set_adp_tensors(np.tile(_TYPICAL_ADP, (2, 1, 1)))
    assert renderer._atom_actor is None  # nothing but ellipsoids to grab

    # a click on the ellipsoid resolves to the atom underneath it
    assert renderer.pick_atom_index(renderer._adp_actor, structure.positions[1]) == 1

    index, _offset = renderer._adp_follow
    before = np.array(renderer._adp_mesh_obj.points)
    renderer.preview_atom_position(1, structure.positions[1] + np.array([0.0, 0.0, 2.0]))
    after = np.array(renderer._adp_mesh_obj.points)

    assert np.allclose(after[index == 1] - before[index == 1], [0.0, 0.0, 2.0])
    assert np.allclose(after[index == 0], before[index == 0])  # the other atom stays put


def test_dragging_carries_the_whole_move_group_s_ellipsoids():
    """Periodic images move with the atom they copy, so their ellipsoids must too
    — otherwise the boundary images tear away from their atoms."""
    from crystalline.core.cells import complete_boundary

    nacl = Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64, cubic=True))
    packed, _modes = complete_boundary(nacl)
    renderer = _adp_renderer(structure=packed)
    renderer.set_adp_tensors(np.tile(_TYPICAL_ADP, (len(packed), 1, 1)))
    group = renderer.active_move_group(0)
    assert group, "this cell should have periodic images to move as a group"

    index, _offset = renderer._adp_follow
    before = np.array(renderer._adp_mesh_obj.points)
    renderer.preview_atom_position(0, packed.positions[0] + np.array([0.0, 0.0, 1.5]))
    after = np.array(renderer._adp_mesh_obj.points)

    for atom in (0, *group):
        assert np.allclose(after[index == atom] - before[index == atom], [0.0, 0.0, 1.5])
    untouched = [a for a in np.unique(index) if a not in (0, *group)]
    for atom in untouched:
        assert np.allclose(after[index == atom], before[index == atom])


def test_a_dragged_ellipsoid_keeps_its_own_shape():
    """Moving an atom doesn't change its displacement tensor, and two atoms with
    different tensors must not end up sharing one."""
    structure = _two_atoms()
    renderer = _adp_renderer(structure=structure)
    renderer.set_adp_tensors(
        np.array([np.diag([0.02, 0.005, 0.005]), np.diag([0.005, 0.02, 0.005])])
    )

    def shapes():
        index, _offset = renderer._adp_follow
        points = np.array(renderer._adp_mesh_obj.points)
        return [np.ptp(points[index == a], axis=0) for a in (0, 1)]

    before = shapes()
    renderer.preview_atom_position(1, structure.positions[1] + np.array([0.0, 0.0, 3.0]))
    after = shapes()

    assert all(np.allclose(b, a) for b, a in zip(before, after))
    assert not np.allclose(after[0], after[1])  # still distinguishable from each other


def test_polyhedra_stand_down_while_ellipsoids_are_shown():
    """A translucent coordination solid swallows a 0.1 Å ellipsoid whole, so the
    two are never drawn together — but the setting is untouched, and the
    polyhedra come back the moment the ellipsoids go."""
    nacl = Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64, cubic=True))
    renderer = StructureRenderer(
        pv.Plotter(off_screen=True),
        RenderSettings(show_polyhedra=True, show_adp_ellipsoids=True),
    )
    renderer.set_structure(nacl)
    assert renderer._polyhedra_actor is not None  # no ADPs yet, so polyhedra draw

    renderer.set_adp_tensors(np.tile(_TYPICAL_ADP, (len(nacl), 1, 1)))
    assert renderer._adp_actor is not None
    assert renderer._polyhedra_actor is None
    assert renderer._polyhedra_edge_actor is None  # the outline goes with them
    assert renderer.settings.show_polyhedra is True  # the user's setting is intact

    renderer.set_adp_tensors(None)
    assert renderer._polyhedra_actor is not None


def test_hiding_the_ellipsoids_brings_the_polyhedra_back():
    nacl = Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64, cubic=True))
    renderer = StructureRenderer(
        pv.Plotter(off_screen=True),
        RenderSettings(show_polyhedra=True, show_adp_ellipsoids=True),
    )
    renderer.set_structure(nacl)
    renderer.set_adp_tensors(np.tile(_TYPICAL_ADP, (len(nacl), 1, 1)))
    assert renderer._polyhedra_actor is None

    renderer.set_settings(RenderSettings(show_polyhedra=True, show_adp_ellipsoids=False))

    assert renderer._adp_actor is None
    assert renderer._polyhedra_actor is not None


def test_appearance_only_settings_skip_the_rebuild():
    """The Display dock streams settings on every slider tick, and a rebuild on a
    large cell is not cheap. Opacities, the background and the projection change
    nothing any mesh depends on, so they are pushed onto the actors in place."""
    nacl = Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64, cubic=True))
    renderer = StructureRenderer(pv.Plotter(off_screen=True))
    renderer.set_structure(nacl)

    rebuilds = []
    renderer._rebuild = lambda: rebuilds.append(1)

    base = renderer.settings
    for changed in (
        dict(atom_opacity=0.4),
        dict(polyhedra_opacity=0.9),
        dict(background_color="#202020"),
        dict(parallel_projection=not base.parallel_projection),
    ):
        renderer.set_settings(replace(base, **changed))
        assert rebuilds == [], changed

    # ...and the opacity really reached the actor, rather than being dropped.
    renderer.set_settings(replace(base, atom_opacity=0.25))
    assert renderer._atom_actor.GetProperty().GetOpacity() == pytest.approx(0.25)

    # Anything geometric still rebuilds, including a re-push of identical
    # settings (which is how staged ADP tensors get drawn).
    for changed in (dict(atom_scale=0.7), dict(show_bonds=False),
                    dict(polyhedra_min_vertices=6), {}):
        rebuilds.clear()
        renderer.set_settings(replace(base, **changed))
        assert rebuilds == [1], changed


def test_dragging_a_large_cell_does_not_rescan_hydrogen_bonds():
    """The scan is by far the costliest part of drawing hydrogen bonds (~140 ms on
    a 2400-atom hydrated cell), so the live paths cap it at _LIVE_HBOND_MAX_ATOMS.
    The drag path used to skip that cap and pay it on every mouse-move event."""
    from crystalline.core import bonds
    from crystalline.viz.renderer import _LIVE_HBOND_MAX_ATOMS

    def water_box(n_waters):
        positions, symbols = [], []
        side = float(n_waters) ** (1 / 3) * 4.0
        rng = np.random.default_rng(0)
        for _ in range(n_waters):
            o = rng.random(3) * side
            positions += [o, o + [0.96, 0, 0], o + [-0.24, 0.93, 0]]
            symbols += ["O", "H", "H"]
        return Structure.from_ase(
            Atoms(symbols, positions=positions, cell=np.eye(3) * side * 1.3, pbc=True)
        )

    scans = []
    real_pairs = bonds.hydrogen_bond_pairs
    bonds.hydrogen_bond_pairs = lambda *a, **k: (scans.append(1), real_pairs(*a, **k))[1]
    try:
        for n_waters, expect_scan in ((20, True), (_LIVE_HBOND_MAX_ATOMS, False)):
            structure = water_box(n_waters)
            renderer = StructureRenderer(pv.Plotter(off_screen=True))
            renderer.set_structure(structure)
            target = renderer.atom_position(0)
            scans.clear()
            renderer.preview_atom_position(0, target + 0.05)
            assert bool(scans) is expect_scan, (n_waters, scans)
    finally:
        bonds.hydrogen_bond_pairs = real_pairs


def test_the_ellipsoid_mask_is_not_recomputed_for_every_frame():
    """Which atoms get an ellipsoid depends on the tensors and the probability,
    never on where the atoms are — but it is consulted on every re-glyph, i.e.
    once per animation frame and per drag mouse-move."""
    nacl = Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64, cubic=True))
    renderer = StructureRenderer(
        pv.Plotter(off_screen=True),
        RenderSettings(show_adp_ellipsoids=True, show_polyhedra=False),
    )
    renderer.set_structure(nacl)
    renderer.set_adp_tensors(np.tile(_TYPICAL_ADP, (len(nacl), 1, 1)))

    computed = []
    real_compute = renderer._compute_ellipsoid_atoms
    renderer._compute_ellipsoid_atoms = lambda: (computed.append(1), real_compute())[1]

    positions = np.asarray(nacl.positions, dtype=float)
    for step in range(3):
        renderer.update_positions(positions + 0.01 * step)
    assert computed == []  # served from the cache throughout

    # New tensors decide anew, so the cache must not survive them.
    renderer.set_adp_tensors(np.tile(_TYPICAL_ADP * 4.0, (len(nacl), 1, 1)))
    renderer.update_positions(positions)
    assert computed == [1]


def test_moving_atoms_reuses_the_atom_actor_instead_of_rebuilding_it():
    """A live position change keeps every sphere's size, colour and triangulation
    and moves only its centre, so it writes the mesh's points rather than
    dropping the actor and re-glyphing. That teardown was the largest single
    cost of an animation frame (~10 ms even at 64 atoms, nearly all of it
    pipeline overhead), and it is what made the whole UI sluggish while a phonon
    animation ran."""
    nacl = Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64, cubic=True))
    renderer = StructureRenderer(pv.Plotter(off_screen=True))
    renderer.set_structure(nacl)

    actor = renderer._atom_actor
    mesh = renderer._atom_mesh_obj
    assert actor is not None and mesh is not None
    points_before = np.array(mesh.points)
    colours_before = np.array(mesh["rgb"])

    shift = np.array([0.0, 0.0, 0.7])
    renderer.update_positions(np.asarray(nacl.positions, dtype=float) + shift)

    assert renderer._atom_actor is actor          # same actor, not a replacement
    assert renderer._atom_mesh_obj is mesh        # and the same mesh
    assert np.allclose(mesh.points, points_before + shift)  # every vertex followed
    assert np.array_equal(mesh["rgb"], colours_before)      # colours untouched


def test_a_changed_atom_count_still_rebuilds_the_glyph():
    """The follow map is only valid for the atoms it was built from; anything
    that invalidates it has to fall back to a real rebuild rather than index
    out of range."""
    structure = Structure.empty()
    for k in range(4):
        structure.add_atom("C", [k * 1.6, 0.0, 0.0])
    renderer = StructureRenderer(pv.Plotter(off_screen=True))
    renderer.set_structure(structure)
    n_before = renderer._atom_mesh_obj.n_points

    structure.add_atom("O", [0.0, 2.0, 0.0])  # -> listener -> refresh -> rebuild
    renderer.refresh()

    assert renderer._atom_mesh_obj.n_points > n_before
    assert renderer.atom_count == 5
    renderer.update_positions(np.asarray(structure.positions, dtype=float))  # must not raise


def test_proportional_arrows_scale_with_the_displacement():
    """The other reading of an arrow field: length is how far the atom moves,
    the longest at the configured scale. Needed away from Γ, where the cells of
    a travelling wave differ only in phase and uniform arrows would draw them
    all as though they were doing the same thing."""
    structure = Structure.empty()
    structure.set_cell(np.eye(3) * 40, periodic=False)
    structure.add_atom("C", [0.0, 0.0, 0.0])
    structure.add_atom("C", [0.0, 0.0, 10.0])
    renderer = _arrow_renderer(
        RenderSettings(
            show_mode_arrows=True, show_polyhedra=False,
            mode_arrow_scale=2.0, mode_arrow_proportional=True,
        ),
        structure,
    )

    # the far atom moves a fifth as far: 10 Å apart, one full arrow + one fifth
    renderer.set_mode_vectors(np.array([[0.0, 0.0, -1.0], [0.0, 0.0, 0.2]]))

    assert _arrow_extent(renderer) == pytest.approx(10.0 + 2.0 + 0.4, abs=0.05)


def test_proportional_arrows_still_ignore_the_eigenvector_norm():
    """Only the *ratios* within a mode are physical — CRYSTALClear renormalises
    the eigenvector, so the absolute size must not reach the screen."""
    renderer = _arrow_renderer(
        RenderSettings(
            show_mode_arrows=True, show_polyhedra=False,
            mode_arrow_scale=2.0, mode_arrow_proportional=True,
        )
    )

    renderer.set_mode_vectors(np.array([[0.0, 0.01, 0.0], [0.0, 0.0, 0.0]]))
    tiny = _arrow_extent(renderer)
    renderer.set_mode_vectors(np.array([[0.0, 100.0, 0.0], [0.0, 0.0, 0.0]]))
    huge = _arrow_extent(renderer)

    assert tiny == pytest.approx(huge, abs=1e-6)
    assert huge == pytest.approx(2.0, abs=0.05)  # the largest arrow is the scale


def test_arrows_are_coloured_by_phase_only_when_it_says_something():
    """Away from Γ the arrows differ from cell to cell only in phase, so that is
    what the colour has to carry. At Γ — one phase for the whole cell — a colour
    ramp would invent a distinction, so the flat arrow colour is kept."""
    settings = RenderSettings(
        show_mode_arrows=True, show_polyhedra=False, mode_arrow_phase_colors=True
    )
    renderer = _arrow_renderer(settings)
    vectors = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]])
    keep = np.array([True, True])

    renderer.set_mode_vectors(vectors, phases=np.array([0.0, np.pi]))
    assert renderer._arrow_actor is not None
    assert np.allclose(renderer._arrow_phases(keep), [0.0, np.pi])

    # wrapped into [0, 2π): the colormap is cyclic, so -π/2 and 3π/2 are one colour
    renderer.set_mode_vectors(vectors, phases=np.array([0.0, -np.pi / 2]))
    assert np.allclose(renderer._arrow_phases(keep), [0.0, 3 * np.pi / 2])

    renderer.set_mode_vectors(vectors, phases=np.zeros(2))  # Γ: one phase
    assert renderer._arrow_phases(keep) is None
    renderer.set_mode_vectors(vectors, phases=None)  # no phase at all
    assert renderer._arrow_phases(keep) is None
    renderer.set_mode_vectors(vectors, phases=np.zeros(5))  # stale, wrong length
    assert renderer._arrow_phases(keep) is None


def test_phase_colours_are_off_unless_asked_for():
    renderer = _arrow_renderer(
        RenderSettings(show_mode_arrows=True, show_polyhedra=False)  # setting off
    )

    renderer.set_mode_vectors(
        np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]), phases=np.array([0.0, np.pi])
    )

    assert renderer._arrow_actor is not None  # still drawn, just one colour
    assert renderer._arrow_phases(np.array([True, True])) is None


def test_toggling_the_gizmo_off_and_on_leaves_it_visible():
    """The regression: the corner widget must survive a round trip.

    There is one orientation-marker widget per renderer, and pyvista's
    ``add_axes`` replaces it — shrinking the widget it drops to a 0.0001-wide
    viewport on the way out. Re-enabling that discarded widget, which is what
    turning the gizmo back on used to do, put it in a corner too small to see
    while leaving the xyz marker enabled underneath it. So: one widget
    throughout, always at the full gizmo viewport.
    """
    from crystalline.viz.renderer import _GIZMO_VIEWPORT

    renderer = StructureRenderer(pv.Plotter(off_screen=True))
    renderer.set_structure(Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64)))
    widget = renderer._orientation_widget
    assert widget is not None

    renderer.set_settings(RenderSettings(show_lattice_vectors=False,
                                         show_orientation_axes=True))
    renderer.set_settings(RenderSettings(show_lattice_vectors=True))

    assert renderer._orientation_widget is widget  # never replaced
    assert renderer.plotter.renderer.axes_widget is widget  # and none added beside it
    assert tuple(widget.GetViewport()) == _GIZMO_VIEWPORT
    assert widget.GetEnabled()


def test_a_structure_with_no_lattice_still_gets_an_orientation_marker():
    """The gizmo has first claim on the corner — but when it has nothing to
    draw the xyz marker must take the corner rather than the corner going empty."""
    from ase.build import molecule

    renderer = StructureRenderer(pv.Plotter(off_screen=True))
    renderer.set_settings(RenderSettings(show_lattice_vectors=True,
                                         show_orientation_axes=True))
    renderer.set_structure(Structure.from_ase(molecule("H2O")))

    assert renderer._lattice_marker() is None  # no cell to draw arrows for
    assert renderer._orientation_widget is not None
    assert renderer._orientation_widget.GetEnabled()


def test_the_gizmo_and_the_xyz_marker_can_be_shown_together():
    """Each in its own widget: the gizmo keeps the corner, x/y/z goes above it,
    and pyvista's one widget is still the corner one."""
    from crystalline.viz.renderer import _GIZMO_VIEWPORT, _SECOND_MARKER_VIEWPORT

    renderer = StructureRenderer(pv.Plotter(off_screen=True))
    renderer.set_settings(RenderSettings(show_lattice_vectors=True,
                                         show_orientation_axes=True))
    renderer.set_structure(Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64)))

    corner, second = renderer._orientation_widget, renderer._second_marker_widget
    assert corner.GetEnabled() and second.GetEnabled()
    assert tuple(corner.GetViewport()) == _GIZMO_VIEWPORT
    assert tuple(second.GetViewport()) == _SECOND_MARKER_VIEWPORT
    assert renderer.plotter.renderer.axes_widget is corner
    assert renderer._marker_letters is not renderer._second_marker_letters

    renderer.set_settings(RenderSettings(show_lattice_vectors=True,
                                         show_orientation_axes=False))
    assert corner.GetEnabled() and not second.GetEnabled()
    renderer.set_settings(RenderSettings(show_lattice_vectors=True,
                                         show_orientation_axes=True))
    assert renderer._second_marker_widget is second and second.GetEnabled()


def test_the_xyz_marker_alone_takes_the_corner():
    from crystalline.viz.renderer import _GIZMO_VIEWPORT

    renderer = StructureRenderer(pv.Plotter(off_screen=True))
    renderer.set_settings(RenderSettings(show_lattice_vectors=False,
                                         show_orientation_axes=True))
    renderer.set_structure(Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64)))
    assert renderer._orientation_widget.GetEnabled()
    assert tuple(renderer._orientation_widget.GetViewport()) == _GIZMO_VIEWPORT
    assert renderer._second_marker_widget is None or not renderer._second_marker_widget.GetEnabled()


def test_the_cartesian_axes_are_lettered_in_lower_case():
    from crystalline.viz.renderer import _CARTESIAN_LABELS

    assert _CARTESIAN_LABELS == ("x", "y", "z")


def test_turning_both_markers_off_empties_the_corner():
    renderer = StructureRenderer(pv.Plotter(off_screen=True))
    renderer.set_structure(Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64)))
    renderer.set_settings(RenderSettings(show_lattice_vectors=False,
                                         show_orientation_axes=False))
    assert not renderer._orientation_widget.GetEnabled()


# ── coordination polyhedra on a supercell ────────────────────────────────
def _srtio3_supercell(n):
    from ase.spacegroup import crystal

    from crystalline.core.cells import tile_supercell

    unit = Structure.from_ase(crystal(["Sr", "Ti", "O"], [(0, 0, 0), (.5, .5, .5), (.5, .5, 0)],
                                      spacegroup=221, cellpar=[3.905] * 3 + [90] * 3))
    tiled = tile_supercell(unit, (n, n, n))
    return unit, (tiled[0] if isinstance(tiled, tuple) else tiled)


def test_a_supercell_is_analysed_as_one_cell_so_its_size_changes_nothing(monkeypatch):
    """Analysed whole, a 5x5x5 supercell passed CrystalNN's size limit and fell
    to the distance fallback, and the polyhedra changed with the supercell."""
    pytest.importorskip("pymatgen")
    import crystalline.core.bonds as bonds
    from crystalline.viz.renderer import _one_cell

    unit, big = _srtio3_supercell(5)
    analysed = []
    real = bonds.connectivity
    monkeypatch.setattr(bonds, "connectivity",
                        lambda s, *a, **k: analysed.append(len(s)) or real(s, *a, **k))

    folded = _one_cell(big, np.asarray(unit.cell))
    renderer = _renderer_for_polyhedra()
    found = renderer._coordination_polyhedra(folded, 4, bonds.connectivity)

    assert len(folded) == len(unit)
    assert analysed == [len(unit)]
    # The TiO6 octahedron only: twelve corners round Sr are past the most a
    # polyhedron is drawn with (core.bonds.POLYHEDRON_MAX_VERTICES).
    assert {int(z): len(lig) for z, _c, lig in found} == {22: 6}


def test_an_edited_supercell_is_not_folded():
    """Not periodic any more: one tile differs from the others."""
    from crystalline.viz.renderer import _one_cell

    unit, big = _srtio3_supercell(2)
    atoms = big.to_ase()
    del atoms[0]
    edited = Structure.from_ase(atoms)

    assert len(_one_cell(edited, np.asarray(unit.cell))) == len(edited)


def test_a_strained_cell_is_analysed_again_even_with_the_atoms_in_place():
    """The cache was keyed on the positions alone."""
    pytest.importorskip("pymatgen")
    from crystalline.core.bonds import connectivity

    unit, _big = _srtio3_supercell(1)
    renderer = _renderer_for_polyhedra()
    renderer._coordination_polyhedra(unit, 4, connectivity)
    strained = unit.to_ase()
    strained.set_cell(np.asarray(unit.cell) * 1.4, scale_atoms=False)
    strained = Structure.from_ase(strained)

    found = renderer._coordination_polyhedra(strained, 4, connectivity)

    assert renderer._poly_cache_key[2] == np.round(np.asarray(strained.cell), 4).tobytes()
    assert found is renderer._poly_cache_found


def _renderer_for_polyhedra():
    import pyvista as pv

    from crystalline.viz.renderer import StructureRenderer

    return StructureRenderer(pv.Plotter(off_screen=True))


def test_every_element_the_picker_offers_can_be_drawn():
    """Adding an atom used to crash the viewport for Z >= 110.

    ASE's Jmol colour table has 110 rows; the picker offers 118 elements, so
    picking Ds, Rg, Cn, Nh, Fl, Mc, Lv, Ts or Og raised IndexError inside the
    redraw — the app stopped drawing anything from then on.
    """
    from ase.data import chemical_symbols

    renderer = StructureRenderer(pv.Plotter(off_screen=True))
    for z in range(1, 119):
        structure = Structure.from_ase(
            Atoms(chemical_symbols[z] + "2", positions=[(0, 0, 0), (2.0, 0, 0)])
        )
        renderer.set_structure(structure)
        assert renderer._atom_actor is not None, chemical_symbols[z]


def test_an_atom_added_to_a_drawn_structure_reaches_the_viewport():
    """The path that crashed: add an atom, and the renderer redraws on notice."""
    from ase.data import chemical_symbols

    structure = Structure.from_ase(bulk("Mo", "bcc", a=3.15, cubic=True))
    renderer = StructureRenderer(pv.Plotter(off_screen=True))
    renderer.set_structure(structure)
    structure.add_listener(lambda _s: renderer.refresh())

    before = renderer._atom_mesh_obj.n_points
    structure.add_atom("Rg", [1.5, 1.5, 1.5])  # Z = 111, no ASE colour

    assert renderer._atom_mesh_obj.n_points > before
    assert chemical_symbols[111] == "Rg"


# ── lattice planes (hkl) ──────────────────────────────────────────────────
def _plane_sheets(renderer):
    """The filled sheets drawn (each plane is a sheet plus its outline)."""
    return renderer._lattice_plane_actors[::2]


def test_a_lattice_plane_is_drawn_and_survives_a_rebuild():
    from crystalline.core.lattice_planes import LatticePlane

    nacl = bulk("NaCl", "rocksalt", a=5.64, cubic=True)
    renderer = StructureRenderer(pv.Plotter(off_screen=True))
    renderer.set_structure(Structure.from_ase(nacl))
    assert renderer._lattice_plane_actors == []

    renderer.set_lattice_planes([LatticePlane((1, 1, 1), 0.5)], nacl.cell[:])
    assert len(_plane_sheets(renderer)) == 1
    renderer.set_settings(RenderSettings(show_bonds=False))   # a rebuild clears the plotter
    assert len(_plane_sheets(renderer)) == 1
    for actor in renderer._lattice_plane_actors:
        assert actor.GetPickable() == 0                         # atoms stay the pick target

    renderer.set_lattice_planes([], nacl.cell[:])
    assert renderer._lattice_plane_actors == []


def test_a_family_fills_the_cell_on_screen_and_a_supercell_holds_more():
    from crystalline.core.lattice_planes import LatticePlane

    nacl = bulk("NaCl", "rocksalt", a=5.64, cubic=True)
    cell = nacl.cell[:]
    renderer = StructureRenderer(pv.Plotter(off_screen=True))
    renderer.set_structure(Structure.from_ase(nacl))
    renderer.set_lattice_planes([LatticePlane((1, 1, 1), 0.5, family=True)], cell)
    assert len(_plane_sheets(renderer)) == 3                    # x+y+z = 0.5, 1.5, 2.5 a
    # indices stay in the unit cell when a 2×2×2 supercell is shown
    renderer.set_structure(Structure.from_ase(nacl.repeat((2, 2, 2))))
    assert len(_plane_sheets(renderer)) == 6
    sheet = renderer._lattice_plane_actors[0].GetMapper().GetInput()
    assert np.array(sheet.GetBounds()).reshape(3, 2)[:, 1].max() <= 2 * 5.64 + 1e-6


def test_a_plane_takes_its_own_colour():
    from crystalline.core.lattice_planes import LatticePlane

    nacl = bulk("NaCl", "rocksalt", a=5.64, cubic=True)
    renderer = StructureRenderer(pv.Plotter(off_screen=True))
    renderer.set_structure(Structure.from_ase(nacl))
    renderer.set_lattice_planes([LatticePlane((0, 0, 1), 0.5, color="#3182bd")], nacl.cell[:])
    colour = renderer._lattice_plane_actors[0].GetProperty().GetColor()
    assert colour == pytest.approx((0x31 / 255, 0x82 / 255, 0xBD / 255), abs=1e-3)


def test_a_slab_draws_planes_across_its_layer_not_its_vacuum():
    from ase.build import fcc111

    from crystalline.core.lattice_planes import LatticePlane

    slab = fcc111("Pt", size=(2, 2, 3), vacuum=0.0)
    cell = np.asarray(slab.get_cell(), dtype=float)
    cell[2] = [0.0, 0.0, 500.0]                                 # CRYSTAL's aperiodic placeholder
    slab.set_cell(cell)
    slab.pbc = (True, True, False)
    renderer = StructureRenderer(pv.Plotter(off_screen=True))
    renderer.set_structure(Structure.from_ase(slab))
    origin, vectors = renderer.lattice_region()
    heights = slab.positions[:, 2]
    assert origin[2] == pytest.approx(heights.min() - 1.0)
    assert np.linalg.norm(vectors[2]) == pytest.approx(heights.max() - heights.min() + 2.0)
    renderer.set_lattice_planes([LatticePlane((1, 0, 0), family=True)], None)
    sheet = renderer._lattice_plane_actors[0].GetMapper().GetInput()
    assert np.ptp(np.array(sheet.GetBounds()).reshape(3, 2)[2]) < 10.0


def test_a_molecule_has_no_lattice_planes():
    from crystalline.core.lattice_planes import LatticePlane

    water = Structure.from_ase(Atoms("H2O", positions=[(0, 0, 0), (0.96, 0, 0), (-0.24, 0.93, 0)]))
    renderer = StructureRenderer(pv.Plotter(off_screen=True))
    renderer.set_structure(water)
    assert renderer.lattice_region() is None
    renderer.set_lattice_planes([LatticePlane((1, 0, 0))], None)
    assert renderer._lattice_plane_actors == []


def test_a_fitted_plane_crosses_the_cell_or_covers_a_molecule():
    """Fitted to atoms, a plane is drawn where it was fitted: across the cell on
    screen like an (hkl) plane, and over its own atoms where there is no cell."""
    from crystalline.core.lattice_planes import LatticePlane, fit_plane

    nacl = bulk("NaCl", "rocksalt", a=5.64, cubic=True)
    renderer = StructureRenderer(pv.Plotter(off_screen=True))
    renderer.set_structure(Structure.from_ase(nacl))
    # three atoms on (1 1 1) at ½: the fit is that plane, cut to the same polygon
    on_plane = np.array([[2.82, 0, 0], [0, 2.82, 0], [0, 0, 2.82]])
    renderer.set_lattice_planes([fit_plane(on_plane)], nacl.cell[:])
    fitted = renderer._lattice_plane_actors[0].GetMapper().GetInput()
    renderer.set_lattice_planes([LatticePlane((1, 1, 1), 0.5)], nacl.cell[:])
    indexed = renderer._lattice_plane_actors[0].GetMapper().GetInput()
    assert fitted.area == pytest.approx(indexed.area, rel=1e-6)

    water = Structure.from_ase(Atoms("H2O", positions=[(0, 0, 0), (0.96, 0, 0), (-0.24, 0.93, 0)]))
    renderer.set_structure(water)
    renderer.set_lattice_planes([fit_plane(water.positions)], None)
    patch = renderer._lattice_plane_actors[0].GetMapper().GetInput()
    bounds = np.array(patch.GetBounds()).reshape(3, 2)
    assert np.ptp(bounds[2]) == pytest.approx(0.0, abs=1e-9)   # flat in the molecule's plane
    assert np.ptp(bounds[0]) >= 0.96                            # and wider than its atoms


def test_a_plane_is_drawn_at_its_own_opacity_and_restyled_in_place():
    from crystalline.core.lattice_planes import LatticePlane

    nacl = bulk("NaCl", "rocksalt", a=5.64, cubic=True)
    cell = nacl.cell[:]
    renderer = StructureRenderer(pv.Plotter(off_screen=True))
    renderer.set_structure(Structure.from_ase(nacl))
    family = LatticePlane((1, 1, 1), 0.5, family=True, opacity=0.2)
    renderer.set_lattice_planes([family], cell)
    sheets = _plane_sheets(renderer)
    assert [s.GetProperty().GetOpacity() for s in sheets] == pytest.approx([0.2] * 3)

    # Dragging the slider: same planes, new opacity — the very same actors, restyled.
    before = list(renderer._lattice_plane_actors)
    renderer.set_lattice_planes([replace(family, opacity=0.8, color="#3182bd")], cell)
    assert renderer._lattice_plane_actors == before
    assert [s.GetProperty().GetOpacity() for s in sheets] == pytest.approx([0.8] * 3)
    assert sheets[0].GetProperty().GetColor() == pytest.approx((0x31 / 255, 0x82 / 255, 0xBD / 255), abs=1e-3)

    # At 0 the sheet goes, the outline stays to show where the plane lies.
    renderer.set_lattice_planes([replace(family, opacity=0.0)], cell)
    outlines = renderer._lattice_plane_actors[1::2]
    assert not any(s.GetVisibility() for s in sheets)
    assert all(o.GetVisibility() and o.GetProperty().GetOpacity() == 1.0 for o in outlines)

    # Moving it is new geometry, and a rebuild keeps the opacity asked for.
    renderer.set_lattice_planes([replace(family, offset=0.0, opacity=0.6)], cell)
    assert renderer._lattice_plane_actors != before
    renderer.set_settings(RenderSettings(show_bonds=False))
    assert [s.GetProperty().GetOpacity() for s in _plane_sheets(renderer)] == pytest.approx([0.6] * 2)


# ── the sheet a plane is drawn as ─────────────────────────────────────────
def _sheet(cell, miller, offset, origin=(0.0, 0.0, 0.0)):
    from crystalline.core import lattice_planes as lp
    from crystalline.viz.renderer import _plane_sheet

    point, normal, _d = lp.plane_frame(cell, miller, offset)
    return _plane_sheet(point, normal, np.asarray(origin, dtype=float), np.asarray(cell))


def _corners_of(sheet):
    """The corners of a flat sheet's outline — not every point along it (the
    clip leaves some partway along a side, where the square's diagonal met it)."""
    from scipy.spatial import ConvexHull

    points = np.asarray(sheet.points, dtype=float)
    centre = points.mean(axis=0)
    u, _s, _v = np.linalg.svd((points - centre).T)
    flat = (points - centre) @ u[:, :2]              # the sheet in its own plane
    hull = flat[ConvexHull(flat).vertices]
    corners = []
    for index, here in enumerate(hull):               # drop points where the outline runs straight on
        before, after = here - hull[index - 1], hull[(index + 1) % len(hull)] - here
        turn = before[0] * after[1] - before[1] * after[0]
        if abs(turn) > 1e-3 * np.linalg.norm(before) * np.linalg.norm(after):
            corners.append(here)
    return np.asarray(corners)


def test_a_cube_face_plane_is_a_square_and_a_111_plane_a_hexagon_or_triangle():
    cell = 4.0 * np.eye(3)
    square = _sheet(cell, (0, 0, 1), 0.25)
    assert square.area == pytest.approx(16.0, rel=1e-5) and np.allclose(square.points[:, 2], 1.0)
    assert len(_corners_of(square)) == 4
    hexagon = _sheet(cell, (1, 1, 1), 1.5)
    assert hexagon.area == pytest.approx(3 * np.sqrt(3) / 2 * 8, rel=1e-5)   # side 2√2
    assert len(_corners_of(hexagon)) == 6
    triangle = _sheet(cell, (1, 1, 1), 0.75)
    assert triangle.area == pytest.approx(np.sqrt(3) / 4 * 18, rel=1e-5)    # side 3√2
    assert len(_corners_of(triangle)) == 3
    # through a corner only, or outside altogether: nothing to draw
    assert _sheet(cell, (1, 1, 1), 0.0) is None
    assert _sheet(cell, (1, 1, 1), 3.2) is None


def test_a_plane_in_a_face_of_the_cell_is_kept():
    """The planes of a family that fall on the cell's faces — (1 0 0) at 0
    and 1 — are drawn, not lost to rounding at the clip."""
    cell = 4.0 * np.eye(3)
    for offset in (0.0, 1.0):
        face = _sheet(cell, (1, 0, 0), offset)
        assert face is not None and face.area == pytest.approx(16.0, rel=1e-5)


def test_a_plane_stops_at_the_faces_of_a_slanted_cell():
    from ase.geometry import cellpar_to_cell

    cell = np.asarray(cellpar_to_cell([8.24, 13.45, 8.97, 90, 105.48, 90]))
    sheet = _sheet(cell, (0, 0, 1), 0.5)
    # the (0 0 1) section of a monoclinic cell is the a×b parallelogram, not the
    # axis-aligned box around the cell
    assert sheet.area == pytest.approx(np.linalg.norm(np.cross(cell[0], cell[1])), rel=1e-5)
    fractional = sheet.points @ np.linalg.inv(cell)
    assert np.all(fractional > -1e-6) and np.all(fractional < 1 + 1e-6)
    assert np.allclose(fractional[:, 2], 0.5)


def test_the_region_can_be_moved_off_the_origin():
    cell = 4.0 * np.eye(3)
    origin = (0.0, 0.0, -2.0)
    sheet = _sheet(cell, (0, 0, 1), -0.25, origin)
    assert sheet is not None and np.allclose(sheet.points[:, 2], -1.0)
    assert _sheet(cell, (0, 0, 1), 0.75, origin) is None


def test_an_orbital_is_still_clipped_to_its_cell():
    """The clip the lattice planes now share is the one orbitals always used."""
    from crystalline.viz.renderer import _clip_to_cell

    sphere = pv.Sphere(radius=3.0, center=(0.0, 0.0, 0.0))
    clipped = _clip_to_cell(sphere, 2.0 * np.eye(3))
    low, high = np.array(clipped.bounds).reshape(3, 2).T
    assert np.all(low >= -1e-6) and np.all(high <= 2.0 + 1e-6)


# ── drawn once its window is on screen ────────────────────────────────────
def _exposing_view(monkeypatch, exposed=True, suspended=False):
    from crystalline.ui import viewport
    from crystalline.ui.viewport import Viewport

    drawn = []
    monkeypatch.setattr(viewport.BasePlotter, "render", lambda _i: drawn.append("drawn"))

    class _Window:
        def isExposed(self):
            return exposed

    class _Interactor:
        def isVisible(self):
            return True

    class _View:
        _on_exposed = Viewport._on_exposed

        def __init__(self):
            self.interactor = _Interactor()
            self._watched_window = _Window()
            self._suspended = suspended
            self._render_held = self._render_queued = False
            self._drawn = False
            self._native_size = None

    return _View(), drawn


def test_a_view_draws_when_its_window_reaches_the_screen(monkeypatch):
    """A frame drawn before then never gets there. Closing brucite's tab left a
    new empty view that had drawn only before its window was up, and the
    screen showed the closed tab's last picture, squeezed, under "Untitled"."""
    view, drawn = _exposing_view(monkeypatch)

    view._on_exposed()

    assert drawn == ["drawn"] and view._drawn


def test_nothing_is_drawn_for_a_window_going_off_screen(monkeypatch):
    view, drawn = _exposing_view(monkeypatch, exposed=False)

    view._on_exposed()

    assert drawn == []


def test_a_held_view_owes_the_frame_instead(monkeypatch):
    """Held means another VTK window is drawing (an animation export), and the
    two must never overlap on macOS."""
    view, drawn = _exposing_view(monkeypatch, suspended=True)

    view._on_exposed()

    assert drawn == [] and view._render_held


def test_the_view_s_own_window_is_what_is_watched():
    import inspect

    from crystalline.ui.viewport import Viewport

    source = inspect.getsource(Viewport.eventFilter)
    assert "QEvent.Expose" in source and "_watch_window" in source


# ── drawn only at a size macOS has confirmed ──────────────────────────────
def _confirming_view(monkeypatch):
    from crystalline.ui import viewport
    from crystalline.ui.viewport import Viewport

    drawn = []
    monkeypatch.setattr(viewport.BasePlotter, "render", lambda _i: drawn.append("drawn"))

    class _Interactor:
        def __init__(self):
            self.size = (644, 720)

        def isVisible(self):
            return True

        def width(self):
            return self.size[0]

        def height(self):
            return self.size[1]

    class _Timer:
        def __init__(self):
            self.active = False

        def isActive(self):
            return self.active

        def start(self):
            self.active = True

        def stop(self):
            self.active = False

    class _View:
        draw_now = Viewport.draw_now
        _draw_held = Viewport._draw_held
        _wait_out_resize = Viewport._wait_out_resize
        _size_unconfirmed = Viewport._size_unconfirmed
        _give_up_waiting = Viewport._give_up_waiting

        def __init__(self):
            self.interactor = _Interactor()
            self._suspended = False
            self._render_held = self._render_queued = False
            self._drawn, self._resized = True, False
            self._native_size = (936, 720)          # what Cocoa last confirmed
            self._unconfirmed = _Timer()
            self._render_now = lambda: drawn.append("drawn")

    return _View(), drawn


def test_no_frame_is_drawn_at_a_size_macos_has_not_confirmed(monkeypatch):
    """Qt gives the view its new size at once; the surface on screen follows
    when Cocoa says so. Brucite's first frame was drawn 644 px wide into a
    surface still 936 px wide, and shown stretched to fit it."""
    view, drawn = _confirming_view(monkeypatch)

    view.draw_now()
    assert drawn == [] and view._render_held
    assert view._unconfirmed.isActive()              # and a limit on the wait

    view._native_size = (644, 720)                   # Cocoa's Resize arrives
    view._draw_held()
    assert drawn == ["drawn"]


def test_a_confirmation_that_never_comes_does_not_freeze_the_view(monkeypatch):
    view, drawn = _confirming_view(monkeypatch)
    view.draw_now()

    view._give_up_waiting()                          # the limit runs out

    assert drawn == ["drawn"]


def test_the_native_window_s_own_resize_is_what_confirms():
    import inspect

    from crystalline.ui.viewport import Viewport

    source = inspect.getsource(Viewport.eventFilter)
    assert "_native_size" in source and "QEvent.Resize" in source


def test_vtk_s_own_paint_is_held_at_a_size_macos_has_not_confirmed(monkeypatch):
    """Qt paints the view as soon as it is resized, and VTK's paintEvent draws
    from C++ without asking: brucite's stretched frame was that paint."""
    from PySide6.QtCore import QRect
    from PySide6.QtGui import QPaintEvent

    from crystalline.ui.viewport import Viewport

    view, drawn = _confirming_view(monkeypatch)
    view._watched_window = None

    consumed = Viewport.eventFilter(view, view.interactor, QPaintEvent(QRect(0, 0, 644, 720)))

    assert consumed is True and view._render_held     # not drawn now: owed
    view._native_size = (644, 720)                    # Cocoa's Resize arrives
    view._draw_held()
    assert drawn == ["drawn"]


def test_a_previewed_motion_moves_the_atoms_and_their_halos_and_can_be_taken_back():
    """What the Rotate dialog shows while the angle is dialled in: the model is
    not touched, the selection halos go with their atoms, and showing the
    structure's own positions puts it all back."""
    structure = Structure.from_ase(Atoms("CCO", positions=[[0, 0, 0], [1.4, 0, 0], [2.0, 1.1, 0]]))
    renderer = StructureRenderer(pv.Plotter(off_screen=True))
    renderer.set_structure(structure)
    renderer.highlight([0, 2])
    moved = structure.positions.copy()
    moved[2] += [0.0, 0.0, 1.5]

    renderer.preview_positions(moved)

    assert np.allclose(renderer._positions, moved)
    assert np.allclose(structure.positions[2], [2.0, 1.1, 0.0])          # model untouched
    assert np.allclose(renderer._highlight_actors[2].GetPosition(), [0, 0, 1.5])
    assert np.allclose(renderer._highlight_actors[0].GetPosition(), [0, 0, 0])

    renderer.preview_positions(structure.positions)

    assert np.allclose(renderer._positions, structure.positions)
    assert np.allclose(renderer._highlight_actors[2].GetPosition(), [0, 0, 0])


def _rutile_drawn():
    from ase.spacegroup import crystal

    from crystalline.core.cells import complete_boundary

    cell = Structure.from_ase(crystal(["Ti", "O"], basis=[(0, 0, 0), (0.3, 0.3, 0)],
                                      spacegroup=136, cellpar=[4.6, 4.6, 2.95, 90, 90, 90]))
    return cell, complete_boundary(cell)[0]


def test_the_polyhedra_follow_an_edit_when_given_the_edited_cell():
    """They are worked out on a clean cell, handed over when the view is
    derived; an edit that leaves that cell behind leaves the corners behind."""
    from crystalline.core.cells import without_boundary_copies

    cell, shown = _rutile_drawn()
    renderer = StructureRenderer(pv.Plotter(off_screen=True))
    renderer.set_settings(replace(renderer.settings, show_polyhedra=True))
    renderer.set_reference_cell(np.asarray(cell.cell))
    renderer.set_structure(shown, bond_structure=cell)
    labels = shown.to_ase().arrays["crystalline_copy_of"]
    oxygen = shown.symbols.index("O")
    old = shown.positions[oxygen].copy()
    shown.translate_atoms(np.nonzero(labels == labels[oxygen])[0], (0.0, 0.0, 0.6))

    renderer.set_bond_structure(without_boundary_copies(shown)[0])
    renderer.refresh()

    corners = np.asarray(renderer._polyhedra_mesh_obj.points)
    assert np.min(np.linalg.norm(corners - shown.positions[oxygen], axis=1)) < 1e-3
    assert np.min(np.linalg.norm(corners - old, axis=1)) > 1e-3


def test_a_previewed_edit_links_the_atoms_where_they_are():
    """With a mode selected the bonds are fixed to its equilibrium, which is
    right for a vibration and wrong for an edit: a rotation dialled in would
    show the bonds the atoms had before it."""
    structure = Structure.from_ase(Atoms("CCO", positions=[[0, 0, 0], [1.4, 0, 0], [2.0, 1.1, 0]]))
    renderer = StructureRenderer(pv.Plotter(off_screen=True))
    renderer.set_structure(structure)
    renderer.set_bond_reference(structure.positions.copy())
    tolerance = renderer.settings.bond_tolerance
    assert renderer._bond_pairs(renderer._numbers, tolerance) is not None   # frozen

    moved = structure.positions.copy()
    moved[2] += [0.0, 0.0, 3.0]                       # pulled well out of reach
    renderer.preview_positions(moved)
    assert renderer._bond_pairs(renderer._numbers, tolerance) is None      # live

    renderer.preview_positions(structure.positions)
    assert renderer._bond_pairs(renderer._numbers, tolerance) is not None


def test_two_metalloids_are_bonded_though_both_are_below_the_cation_line():
    """Silicon (1.90) is under the electronegativity line that keeps two cations
    from bonding, and crystalline silicon was drawn with no bonds at all. Two
    metals still never bond."""
    silicon = bulk("Si", "diamond", a=5.431, cubic=True)
    copper = bulk("Cu", "fcc", a=3.61, cubic=True)

    i, _j = _bonded_pairs(silicon.positions, silicon.numbers, 1.15)
    assert len(i) > 0
    i, _j = _bonded_pairs(copper.positions, copper.numbers, 1.15)
    assert len(i) == 0


def _drawn_with_polyhedra(structure, conventional=True):
    from crystalline.core.cells import complete_boundary, to_conventional

    cell = to_conventional(structure) if conventional else structure
    renderer = StructureRenderer(pv.Plotter(off_screen=True))
    renderer.set_settings(replace(renderer.settings, show_polyhedra=True))
    renderer.set_reference_cell(np.asarray(cell.cell))
    renderer.set_structure(complete_boundary(cell)[0], bond_structure=cell)
    return renderer


def test_every_polyhedron_corner_is_a_drawn_atom():
    """A centre on a face of the cell has ligands outside it: rock salt's corner
    octahedra reached out to nothing. Completing the cell draws them, as atoms
    of the structure — counted, selectable, moving with the modes."""
    renderer = _drawn_with_polyhedra(Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64)))

    corners = np.unique(np.round(np.asarray(renderer._polyhedra_mesh_obj.points), 3), axis=0)
    atoms = np.asarray(renderer._positions)
    assert all(np.min(np.linalg.norm(atoms - c, axis=1)) < 2e-3 for c in corners)


def test_no_polyhedron_has_more_than_eight_corners():
    """The SrO12 cuboctahedra of a perovskite fill the space round the TiO6
    octahedra; the A site is drawn as a sphere."""
    from ase.spacegroup import crystal

    from crystalline.core.bonds import POLYHEDRON_MAX_VERTICES

    perovskite = Structure.from_ase(crystal(
        ["Sr", "Ti", "O"], basis=[(0, 0, 0), (0.5, 0.5, 0.5), (0.5, 0.5, 0)],
        spacegroup=221, cellpar=[3.905] * 3 + [90] * 3))
    renderer = _drawn_with_polyhedra(perovskite)
    mesh = renderer._polyhedra_mesh_obj

    assert mesh is not None
    assert len(np.unique(np.round(np.asarray(mesh.points), 3), axis=0)) == 6   # one TiO6
    assert POLYHEDRON_MAX_VERTICES == 8


# ── ambient occlusion ─────────────────────────────────────────────────────
def _occlusion_pass(plotter):
    """The SSAO pass VTK is running on ``plotter``, or ``None``."""
    passes = plotter.renderer._render_passes
    return passes._ssao_pass


def _shot(plotter):
    from crystalline.viz.export import capture_view

    plotter.render()
    return capture_view(plotter).astype(int)


def test_shadows_are_off_by_default():
    renderer = StructureRenderer(pv.Plotter(off_screen=True, window_size=(200, 200)))
    renderer.set_structure(Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64, cubic=True)))
    assert renderer.settings.shadows == 0
    assert _occlusion_pass(renderer.plotter) is None


def test_shadows_shade_the_picture_smoothly_and_come_off_without_a_trace():
    from vtkmodules.vtkRenderingOpenGL2 import vtkOpenGLFXAAPass

    plotter = pv.Plotter(off_screen=True, window_size=(240, 240))
    renderer = StructureRenderer(plotter, replace(RenderSettings(), atom_scale=1.0))
    renderer.set_structure(Structure.from_ase(
        bulk("NaCl", "rocksalt", a=5.64, cubic=True).repeat((2, 2, 2))))
    plotter.view_isometric()
    plain = _shot(plotter)
    rebuilds = []
    original = renderer._rebuild
    renderer._rebuild = lambda: (rebuilds.append(1), original())

    renderer.set_settings(replace(renderer.settings, shadows=1.0))
    shaded = _shot(plotter)
    assert rebuilds == []                       # a render pass, not a redraw
    reach = 2.0 * np.median(renderer._atom_radii(renderer._numbers))
    assert _occlusion_pass(plotter).GetRadius() == pytest.approx(reach, abs=1e-3)
    # The pass switches VTK's multisampling off; FXAA after it smooths the edges.
    assert isinstance(plotter.renderer.GetPass(), vtkOpenGLFXAAPass)
    assert not np.array_equal(shaded, plain)

    renderer.set_settings(replace(renderer.settings, shadows=0.0))
    assert _occlusion_pass(plotter) is None
    assert plotter.renderer.GetPass() is None
    assert np.array_equal(_shot(plotter), plain)


def test_the_shadows_reach_follows_the_size_the_atoms_are_drawn_at():
    plotter = pv.Plotter(off_screen=True, window_size=(120, 120))
    renderer = StructureRenderer(plotter, replace(RenderSettings(), shadows=0.5))
    renderer.set_structure(Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64, cubic=True)))
    small = _occlusion_pass(plotter).GetRadius()
    renderer.set_settings(replace(renderer.settings, atom_scale=1.0))   # a full rebuild
    assert _occlusion_pass(plotter).GetRadius() == pytest.approx(2 * small, rel=1e-3)
    renderer.set_settings(replace(renderer.settings, atom_radii="vdw"))
    assert _occlusion_pass(plotter).GetRadius() > 2 * small
    renderer.set_structure(Structure.from_ase(bulk("Cu", "fcc", a=3.6, cubic=True)))
    assert _occlusion_pass(plotter) is not None


def test_a_renderer_made_with_shadows_draws_with_them():
    """How an exported animation is made: a fresh off-screen plotter and the
    view's settings, so its frames are shaded as the view is."""
    plotter = pv.Plotter(off_screen=True, window_size=(120, 120))
    renderer = StructureRenderer(plotter, replace(RenderSettings(), shadows=0.8))
    renderer.set_structure(Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64, cubic=True)))
    assert _occlusion_pass(plotter) is not None


def test_a_display_change_keeps_the_zoom_of_a_parallel_projection():
    """In a parallel projection the zoom is the camera's parallel scale. A
    colour, an opacity or the occlusion leaves it where the user put it."""
    plotter = pv.Plotter(off_screen=True, window_size=(120, 120))
    renderer = StructureRenderer(plotter)
    renderer.set_structure(Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64, cubic=True)))
    assert plotter.camera.parallel_projection
    plotter.camera.parallel_scale = plotter.camera.parallel_scale / 2
    zoomed = plotter.camera.parallel_scale
    for changed in (dict(atom_opacity=0.5), dict(cell_color="#ff0000"),
                    dict(shadows=1.0), dict(lighting="soft"), dict(light_direction="left"),
                    dict(background_color="#202020")):
        renderer.set_settings(replace(renderer.settings, **changed))
        assert plotter.camera.parallel_scale == pytest.approx(zoomed), changed

    # Switching the projection still works both ways.
    renderer.set_settings(replace(renderer.settings, parallel_projection=False))
    assert not plotter.camera.parallel_projection
    renderer.set_settings(replace(renderer.settings, parallel_projection=True))
    assert plotter.camera.parallel_projection


# ── radii, sphere detail and outlines ─────────────────────────────────────
def _sodium_chloride_renderer(size=(200, 200), **settings):
    plotter = pv.Plotter(off_screen=True, window_size=size)
    renderer = StructureRenderer(plotter, replace(RenderSettings(), **settings))
    renderer.set_structure(Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64, cubic=True)))
    return renderer


def test_spheres_can_be_drawn_at_their_van_der_waals_radii():
    from crystalline.core import elements

    renderer = _sodium_chloride_renderer(atom_radii="vdw", atom_scale=1.0)
    assert np.allclose(renderer._radii, elements.vdw_radii(renderer._numbers))
    mesh, positions = renderer._atom_mesh_obj, renderer._positions
    sodium = int(np.nonzero(renderer._numbers == 11)[0][0])
    index, unit, _radii = renderer._atom_follow
    drawn = np.linalg.norm(mesh.points[np.repeat(index, len(unit)) == sodium]
                           - positions[sodium], axis=1)
    assert drawn.max() == pytest.approx(elements.vdw_radii([11])[0], rel=1e-5)


def test_the_sphere_detail_is_the_segments_asked_for_or_the_atom_counts():
    automatic = _sodium_chloride_renderer()
    coarse = _sodium_chloride_renderer(sphere_detail=16)

    def points_per_sphere(renderer):
        return len(renderer._atom_mesh_obj.points) // len(renderer._numbers)

    assert points_per_sphere(automatic) == len(pv.Sphere(theta_resolution=32,
                                                         phi_resolution=32).points)
    assert points_per_sphere(coarse) == len(pv.Sphere(theta_resolution=16,
                                                      phi_resolution=16).points)


def _draw(renderer):
    """Draw a frame for real: an off-screen plotter's own ``render`` waits for
    a ``show`` that tests never call."""
    renderer.plotter.render_window.Render()


def test_no_silhouette_is_drawn_at_width_zero():
    renderer = _sodium_chloride_renderer()
    _draw(renderer)
    assert renderer._silhouette_actor is None


from crystalline.viz.renderer import _SILHOUETTE_SIDES  # noqa: E402


def _silhouetted(size=(200, 200), **settings):
    renderer = _sodium_chloride_renderer(size, silhouette_width=2.0, **settings)
    renderer.plotter.view_isometric()
    _draw(renderer)
    return renderer


def test_silhouettes_take_no_clicks_and_leave_the_framing_alone():
    renderer = _silhouetted()
    actor = renderer._silhouette_actor
    assert not actor.GetPickable() and not actor.GetUseBounds()
    assert renderer._silhouette_mesh.n_cells > 0


def test_a_silhouette_band_lies_just_outside_each_sphere_facing_the_camera():
    for parallel in (True, False):
        renderer = _silhouetted(parallel_projection=parallel)
        camera = renderer.plotter.camera
        eye = np.asarray(camera.position)
        sides = _SILHOUETTE_SIDES
        first = renderer._silhouette_mesh.points[: 2 * sides]
        centre, radius = renderer._positions[renderer._sphere_index[0]], renderer._radii[0]
        inner, outer = first[:sides], first[sides:]
        if parallel:
            forward = np.asarray(camera.direction)
            assert np.allclose((first - centre) @ forward, 0.0, atol=1e-9)
            # It starts inside the edge by as much as a 32-segment sphere's facets fall short.
            assert np.allclose(np.linalg.norm(inner - centre, axis=1),
                               radius * np.cos(np.pi / 31))
        # Every point of the band is on or just outside the sphere's edge as seen:
        # the sight line to it passes the centre at no less than (nearly) the radius.
        sight = first - eye
        sight /= np.linalg.norm(sight, axis=1, keepdims=True)
        to_centre = centre - eye
        miss = np.linalg.norm(to_centre - (to_centre @ sight.T)[:, None] * sight, axis=1)
        assert np.all(miss > radius * 0.99)
        assert np.all(np.linalg.norm(outer - centre, axis=1) > radius)
        renderer.plotter.close()


def test_a_silhouette_is_as_many_pixels_wide_at_any_zoom():
    def width_in_pixels(zoom):
        renderer = _silhouetted(parallel_projection=True)
        renderer.plotter.camera.zoom(zoom)
        _draw(renderer)
        points = renderer._silhouette_mesh.points
        sides = _SILHOUETTE_SIDES
        centre = renderer._positions[renderer._sphere_index[0]]
        band = (np.linalg.norm(points[sides:2 * sides] - centre, axis=1).mean()
                - renderer._radii[0])
        per_pixel = 2 * renderer.plotter.camera.parallel_scale / 200
        renderer.plotter.close()
        return band / per_pixel

    assert width_in_pixels(1.0) == pytest.approx(2.0, rel=0.02)
    assert width_in_pixels(3.0) == pytest.approx(2.0, rel=0.02)


def test_silhouettes_darken_the_edges_of_the_picture():
    from crystalline.viz.export import capture_view

    def dark_pixels(**settings):
        renderer = _sodium_chloride_renderer(**settings)
        renderer.plotter.view_isometric()
        image = capture_view(renderer.plotter).astype(int)
        renderer.plotter.close()
        return int((image.sum(-1) < 60).sum())

    assert dark_pixels(silhouette_width=2.0) > dark_pixels() + 200


def test_bonds_get_a_silhouette_on_both_sides():
    renderer = _silhouetted(show_bonds=True, bond_tolerance=1.6)
    start, end = renderer._bond_ends
    assert len(start) > 0
    atoms = len(renderer._sphere_index)
    points = renderer._silhouette_mesh.points
    sides = _SILHOUETTE_SIDES
    assert len(points) == atoms * 2 * sides + 8 * len(start)
    strips = points[atoms * 2 * sides:].reshape(len(start), 8, 3)
    axis = (end - start) / np.linalg.norm(end - start, axis=1, keepdims=True)
    for corner in (0, 4):     # one strip either side of the bond's axis
        offset = strips[:, corner] - start
        assert np.allclose(np.einsum("ij,ij->i", offset, axis), 0.0, atol=1e-9)
    assert np.allclose(strips[:, 0] - start, -(strips[:, 4] - start))


def test_the_silhouettes_follow_the_atoms_and_the_camera():
    renderer = _silhouetted()
    before = renderer._silhouette_mesh.points.copy()
    renderer.update_positions(renderer._positions + np.array([0.3, 0.0, 0.0]))
    _draw(renderer)
    moved = renderer._silhouette_mesh.points.copy()
    assert np.allclose(moved - before, [0.3, 0.0, 0.0])
    renderer.plotter.camera.azimuth = renderer.plotter.camera.azimuth + 30
    _draw(renderer)
    assert not np.allclose(renderer._silhouette_mesh.points, moved)


def test_silhouettes_come_and_go_and_change_colour_without_a_rebuild():
    renderer = _sodium_chloride_renderer()
    rebuilds = []
    original = renderer._rebuild
    renderer._rebuild = lambda: (rebuilds.append(1), original())

    renderer.set_settings(replace(renderer.settings, silhouette_width=1.0,
                                  silhouette_color="#ff0000"))
    _draw(renderer)
    assert renderer._silhouette_mesh.n_cells > 0
    assert np.allclose(renderer._silhouette_actor.GetProperty().GetColor(), (1, 0, 0))
    renderer.set_settings(replace(renderer.settings, silhouette_width=0.0))
    assert renderer._silhouette_actor is None
    assert rebuilds == []


def test_silhouettes_survive_a_rebuild():
    renderer = _silhouetted()
    renderer.refresh()
    _draw(renderer)
    assert renderer._silhouette_mesh.n_cells > 0


def test_the_finish_sets_the_highlight_without_a_rebuild():
    renderer = _sodium_chloride_renderer()
    prop = renderer._atom_actor.GetProperty()
    assert (prop.GetSpecular(), prop.GetSpecularPower()) == (0.5, 15)   # satin, as before
    rebuilds = []
    original = renderer._rebuild
    renderer._rebuild = lambda: (rebuilds.append(1), original())
    renderer.set_settings(replace(renderer.settings, surface_finish="matte"))
    assert renderer._atom_actor.GetProperty().GetSpecular() == 0.0
    renderer.set_settings(replace(renderer.settings, surface_finish="glossy"))
    assert renderer._atom_actor.GetProperty().GetSpecular() == 1.0
    assert rebuilds == []


def test_atoms_drawn_afresh_keep_the_finish():
    renderer = _sodium_chloride_renderer(surface_finish="glossy")
    renderer.refresh()
    prop = renderer._atom_actor.GetProperty()
    assert (prop.GetSpecular(), prop.GetSpecularPower()) == (1.0, 80.0)


def test_automatic_sphere_detail_stays_fine_until_the_atoms_are_many():
    from crystalline.viz.renderer import _sphere_resolution

    assert _sphere_resolution(64) == 32
    assert _sphere_resolution(1500) == 32
    assert _sphere_resolution(2880) == 24     # a 2x2x2 ZIF-8 cell
    assert _sphere_resolution(6000) == 16
    assert _sphere_resolution(100_000) == 8
    assert _sphere_resolution(100_000, detail=32) == 32   # asked for, it is drawn


def test_spheres_carry_their_own_normals():
    """Given, not filtered: a normals filter copies the mesh and runs again on
    every move."""
    renderer = _sodium_chloride_renderer()
    mesh = renderer._atom_mesh_obj
    index, unit, _radii = renderer._atom_follow
    assert np.allclose(mesh.point_data["Normals"], np.tile(unit, (len(index), 1)), atol=1e-6)
    assert renderer._atom_actor.GetMapper().GetInput().GetPointData().GetNormals() is not None


# ── lighting style and direction ───────────────────────────────────────────
def _lights(renderer):
    return [(light.GetIntensity(), np.array(light.GetPosition()), light.GetLightType())
            for light in renderer.plotter.renderer.lights]


def _kit():
    reference = pv.Plotter(off_screen=True)
    reference.enable_lightkit()
    kit = [(light.GetIntensity(), np.array(light.GetPosition()), light.GetLightType())
           for light in reference.renderer.lights]
    reference.close()
    return kit


def test_the_default_lighting_is_the_kit_as_vtk_makes_it():
    renderer = _sodium_chloride_renderer()
    for (mine, where, kind), (theirs, there, their_kind) in zip(_lights(renderer), _kit()):
        assert mine == pytest.approx(theirs)
        assert np.allclose(where, there) and kind == their_kind


def _key(renderer):
    lights = [l for l in _lights(renderer) if l[2] != 1]
    return max(lights, key=lambda l: l[0])


def test_soft_lighting_takes_light_from_the_key_and_strong_gives_it_more():
    def key_share(style):
        renderer = _sodium_chloride_renderer(lighting=style)
        total = sum(l[0] for l in _lights(renderer))
        return _key(renderer)[0] / total

    assert key_share("soft") < key_share("standard") < key_share("strong")


def test_the_light_comes_from_the_side_asked_for():
    for direction, side in (("left", -1), ("right", 1), ("above left", -1), ("above right", 1)):
        renderer = _sodium_chloride_renderer(lighting="strong", light_direction=direction)
        assert np.sign(_key(renderer)[1][0]) == side, direction
    above = _key(_sodium_chloride_renderer(light_direction="above left"))[1]
    assert above[1] > 0.5


def test_no_lighting_choice_makes_a_sphere_darker_or_brighter():
    from crystalline.viz.export import capture_view

    def brightness(**settings):
        plotter = pv.Plotter(off_screen=True, window_size=(200, 200))
        renderer = StructureRenderer(plotter, replace(
            RenderSettings(), show_cell=False, show_bonds=False, background_color="black",
            **settings))
        from ase import Atoms

        renderer.set_structure(Structure.from_ase(Atoms("Cu", positions=[[0.0, 0.0, 0.0]])))
        plotter.reset_camera()
        image = capture_view(plotter).astype(float).mean(-1)
        plotter.close()
        return image[image > 3].mean()

    standard = brightness()
    for style in ("soft", "strong"):
        for direction in ("above left", "above", "left", "front", "right"):
            assert brightness(lighting=style, light_direction=direction) == pytest.approx(
                standard, rel=0.12), (style, direction)


def test_shadows_raise_the_lights_by_what_they_take():
    plain = sum(l[0] for l in _lights(_sodium_chloride_renderer()))
    shaded = sum(l[0] for l in _lights(_sodium_chloride_renderer(shadows=1.0)))
    assert shaded > plain
