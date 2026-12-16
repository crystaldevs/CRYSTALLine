"""Display panel: tune the 3D appearance live (VESTA-style).

A dockable panel (not a modal dialog) so it sits alongside the view and updates
it as controls change. Every edit rebuilds a fresh immutable
:class:`RenderSettings` and streams it back through the ``on_change`` callback.

Continuous values (sizes, opacities) pair a slider with a spin box so they can
be dragged for feel or typed for precision; colours use a swatch button backed
by the native colour picker.
"""

from __future__ import annotations

from typing import Callable, Optional

from ase.data import chemical_symbols
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from crystalline.ui.panels.controls import (
    PANEL_MARGINS,
    Section as _Section,
    left as _left,
    set_value_width as _set_value_width,
)
from crystalline.core import elements
from crystalline.viz.render_settings import RenderSettings


# Probability levels offered for the ellipsoid surface. 50% is what ORTEP and
# every structure report use; the higher ones are for seeing a small tensor.
_ADP_PROBABILITIES = (0.50, 0.75, 0.90, 0.99)
# The radius a sphere's size is a fraction of, as named and as stored.
_RADII = (("Covalent", "covalent"), ("Van der Waals", "vdw"))
# Segments around a sphere; 0 leaves it to the atom count.
_SPHERE_DETAIL = (("Automatic", 0), ("Low", 8), ("Medium", 16), ("High", 32))
_FINISHES = (("Matte", "matte"), ("Satin", "satin"), ("Glossy", "glossy"))
_LIGHTING = (("Standard", "standard"), ("Soft", "soft"), ("Strong", "strong"))
_LIGHT_FROM = (("Above left", "above left"), ("Above", "above"), ("Above right", "above right"),
               ("Left", "left"), ("Front", "front"), ("Right", "right"))

# How long a *continuous* control (a slider or its spin box) waits for the drag
# to settle before reporting the change. A slider spans 1000 steps, so dragging
# one across its range emits hundreds of times, and each of those can cost the
# renderer a full scene rebuild — dragging "Atom size" on a 1728-atom cell used
# to take 16 s for ten ticks. Coalescing to ~16 updates a second still tracks the
# thumb closely enough to feel live while collapsing the rest.
#
# Only the continuous rows debounce. Checkboxes, combos and colour pickers fire
# once per click, so waiting would add latency for nothing; they emit
# immediately, flushing any pending tick first so changes never arrive reordered.
_SLIDER_SETTLE_MS = 60


# A colour disc: large enough to judge the colour, small enough to sit in a row.
_SWATCH_SIZE = 20


def _subheading(text: str) -> QLabel:
    """A quiet label splitting one section into two groups of rows."""
    label = QLabel(text)
    label.setProperty("role", "subheading")
    label.setStyleSheet("color: palette(mid); margin-top: 6px;")
    return label


def _option_index(options, value) -> int:
    """Where ``value`` is among ``(name, value)`` ``options``; the first if absent."""
    return next((i for i, (_name, stored) in enumerate(options) if stored == value), 0)


def _closest_index(values, target: float) -> int:
    """The entry of ``values`` nearest ``target`` — settings needn't be exact."""
    return min(range(len(values)), key=lambda i: abs(values[i] - target))


def _jmol_hex(z: int) -> str:
    """The default Jmol colour of element ``z`` as ``#rrggbb``."""
    return elements.hex_colour(int(z))


class DisplayPanel(QWidget):
    """Edit :class:`RenderSettings` in a dock and stream changes back live."""

    #: The polyhedra buttons: around the selected atoms only, around all again.
    polyhedra_around_selection = Signal()
    polyhedra_around_all = Signal()

    def __init__(
        self,
        settings: RenderSettings,
        on_change: Callable[[RenderSettings], None],
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._on_change = on_change
        self._loading = True
        # Coalesces the stream of changes a slider drag produces (see
        # _SLIDER_SETTLE_MS). Single-shot: each tick restarts the wait, so the
        # emit happens once the drag pauses.
        self._settle = QTimer(self)
        self._settle.setSingleShot(True)
        self._settle.setInterval(_SLIDER_SETTLE_MS)
        self._settle.timeout.connect(self._emit)
        self._bg_color = settings.background_color
        self._measure_point_color = settings.measure_point_color
        self._measure_line_color = settings.measure_line_color
        self._symmetry_axis_color = settings.symmetry_axis_color
        self._symmetry_plane_color = settings.symmetry_plane_color
        self._symmetry_point_color = settings.symmetry_point_color
        self._mode_arrow_color = settings.mode_arrow_color
        # Which temperature to select the first time a file brings some. After
        # that the picker's own index carries across files.
        self._initial_adp_index = int(settings.adp_temperature_index)
        # Per-element colour overrides {Z: "#rrggbb"} and their swatch buttons.
        self._atom_colors: dict = {int(z): c for z, c in settings.atom_colors}
        self._elem_buttons: dict = {}
        # The widgets the swatch rows are made of, removed when the structure changes.
        self._elem_widgets: list = []
        self._color_buttons: dict = {}  # attribute name -> its swatch, for external sets

        # A scroll area keeps the (deliberately generous) set of controls usable
        # even in a short dock.
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        # A settings panel scrolls one way. Sideways it would hide the controls
        # it is meant to present; the rows compress instead.
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        outer.addWidget(scroll)

        body = QWidget()
        scroll.setWidget(body)
        layout = QVBoxLayout(body)
        layout.setContentsMargins(*PANEL_MARGINS)
        layout.setSpacing(0)  # sections space themselves, so the rhythm is theirs

        # Every section starts folded: the panel opens as a short list of the
        # things in the view, each a click from its settings. The things that
        # can be shown or hidden carry that switch on their header, so the
        # commonest change of all needs no unfolding.

        # ── Atoms ── (always drawn: no switch)
        atoms = self._group(layout, "Atoms", collapsed=True)
        self._atom_scale = self._float_row(atoms, "Size", settings.atom_scale, 0.1, 2.0, 0.05)
        self._atom_opacity = self._float_row(atoms, "Opacity", settings.atom_opacity, 0.05, 1.0, 0.05)
        self._atom_radii = self._combo(atoms, "Radii", [name for name, _ in _RADII],
                                       _option_index(_RADII, settings.atom_radii))
        self._atom_radii.setToolTip("Size is a fraction of this radius. Van der Waals radii at\n"
                                    "size 1 give a space-filling picture.")
        self._show_labels = self._check(atoms, "Element labels", settings.show_atom_labels)
        self._label_size = self._int_row(atoms, "Label size", settings.atom_label_size, 6, 40)
        self._atom_label_color = settings.atom_label_color
        self._color_row(atoms, "Label colour", "_atom_label_color")
        # Per-element swatches, filled in per structure below a subheading.
        atoms.add_wide(_subheading("Element colours"))
        self._elem_grid = atoms.grid
        self._elem_section = atoms
        self._elem_first_row = atoms._row
        reset_btn = QPushButton("Reset element colours")
        reset_btn.clicked.connect(self._reset_element_colors)
        atoms.append(_left(reset_btn))

        # ── Bonds ──
        bonds = self._group(layout, "Bonds", collapsed=True, switch="Show bonds")
        self._show_bonds = self._switch(bonds, settings.show_bonds)
        self._bond_radius = self._float_row(bonds, "Radius (Å)", settings.bond_radius, 0.02, 1.2, 0.02)
        self._bond_tol = self._float_row(bonds, "Tolerance", settings.bond_tolerance, 1.0, 2.0, 0.05)
        self._bond_tol.setToolTip("Two atoms are bonded when they are closer than this many\n"
                                  "times the sum of their covalent radii.")
        self._bond_color = settings.bond_color
        self._color_row(bonds, "Colour", "_bond_color")
        self._show_hbonds = self._check(bonds, "Hydrogen bonds", settings.show_hydrogen_bonds)
        self._hbond_color = settings.hydrogen_bond_color
        self._color_row(bonds, "H-bond colour", "_hbond_color")
        self._hbond_width = self._float_row(
            bonds, "H-bond width", settings.hydrogen_bond_width, 0.5, 6.0, 0.5)

        # ── Unit cell ──
        cell = self._group(layout, "Unit cell", collapsed=True, switch="Show the cell edges")
        self._show_cell = self._switch(cell, settings.show_cell)
        self._cell_color = settings.cell_color
        self._color_row(cell, "Colour", "_cell_color")
        self._cell_width = self._float_row(cell, "Line width", settings.cell_line_width, 0.5, 6.0, 0.5)

        # ── Polyhedra ──
        poly = self._group(layout, "Coordination polyhedra", collapsed=True,
                           switch="Show coordination polyhedra")
        self._show_poly = self._switch(poly, settings.show_polyhedra)
        self._poly_opacity = self._float_row(poly, "Opacity", settings.polyhedra_opacity, 0.05, 1.0, 0.05)
        self._poly_min = self._int_row(poly, "Min. coordination", settings.polyhedra_min_vertices, 3, 12)
        self._poly_min.setToolTip("Only atoms with at least this many ligands get a polyhedron.")
        self._poly_edge = self._float_row(
            poly, "Edge width", settings.polyhedra_edge_width, 0.0, 6.0, 0.5)
        self._poly_edge.setToolTip("0 draws the polyhedra without an outline.")
        around = QWidget()
        around_layout = QHBoxLayout(around)
        around_layout.setContentsMargins(0, 0, 0, 0)
        self._poly_selected = QPushButton("Selection")
        self._poly_selected.setToolTip(
            "Draw polyhedra only around the atoms selected now.\n"
            "The choice stays when the selection changes.")
        self._poly_selected.clicked.connect(self.polyhedra_around_selection)
        self._poly_all = QPushButton("All")
        self._poly_all.setToolTip("Draw polyhedra around every atom with enough neighbours.")
        self._poly_all.clicked.connect(self.polyhedra_around_all)
        around_layout.addWidget(self._poly_selected)
        around_layout.addWidget(self._poly_all)
        around_layout.addStretch(1)
        poly.add("Around", around)

        # ── Thermal ellipsoids ── (ADP; only meaningful for a run that has them)
        adp = self._group(layout, "Thermal ellipsoids", collapsed=True,
                          switch="Show thermal ellipsoids")
        self._show_adp = self._switch(adp, settings.show_adp_ellipsoids)
        self._adp_temp = self._combo(adp, "Temperature", [], 0)
        self._adp_probability = self._combo(
            adp, "Probability",
            [f"{int(p * 100)} %" for p in _ADP_PROBABILITIES],
            _closest_index(_ADP_PROBABILITIES, settings.adp_probability),
        )
        self._adp_probability.setToolTip(
            "Fraction of the displacement distribution the drawn surface encloses.\n"
            "50% is the crystallographic convention (ORTEP)."
        )
        self._adp_opacity = self._float_row(adp, "Opacity", settings.adp_opacity, 0.05, 1.0, 0.05)
        self._adp_group = adp
        self.set_adp_temperatures([])  # nothing loaded yet

        # ── Phonon arrows ── (the selected mode's eigenvector, drawn on the atoms)
        arrows = self._group(layout, "Phonon arrows", collapsed=True,
                             switch="Show the selected mode's displacement arrows")
        self._show_arrows = self._switch(arrows, settings.show_mode_arrows)
        self._arrow_scale = self._float_row(
            arrows, "Length (Å)", settings.mode_arrow_scale, 0.2, 5.0, 0.1
        )
        self._arrow_proportional = self._check(
            arrows, "Scale by displacement", settings.mode_arrow_proportional
        )
        self._arrow_proportional.setToolTip(
            "Draw each arrow as long as that atom's displacement, the longest at\n"
            "the length above — instead of one length for every atom.\n"
            "This is what shows a mode away from Γ as a wave in a still image:\n"
            "its cells differ in phase, so only the arrow lengths tell them apart."
        )
        self._arrow_phase_colors = self._check(
            arrows, "Colour by phase (q ≠ Γ)", settings.mode_arrow_phase_colors
        )
        self._arrow_phase_colors.setToolTip(
            "Colour each arrow by the phase of the cell its atom is in, cycling\n"
            "once per wavelength — the one thing that distinguishes the cells of\n"
            "a travelling wave, whose amplitude is the same in every one.\n"
            "Replaces the colour below; nothing to show at Γ."
        )
        self._color_row(arrows, "Colour", "_mode_arrow_color")
        self._arrows_group = arrows
        # Greyed until a file says otherwise. Only the greying here: the switch
        # itself carries a setting, and construction must hand it back as it
        # found it.
        self._enable_arrow_controls(False)

        # ── Overlays ── (what the Geometry and Point symmetry panels draw)
        overlays = self._group(layout, "Measurements & symmetry", collapsed=True)
        overlays.add_wide(_subheading("Measurements"))
        self._color_row(overlays, "Dots", "_measure_point_color")
        self._color_row(overlays, "Lines", "_measure_line_color")
        overlays.add_wide(_subheading("Point symmetry"))
        self._color_row(overlays, "Rotation axes", "_symmetry_axis_color")
        self._color_row(overlays, "Mirror planes", "_symmetry_plane_color")
        self._color_row(overlays, "Inversion centre", "_symmetry_point_color")

        # ── View ── (the scene around the structure)
        view = self._group(layout, "View", collapsed=True)
        self._color_row(view, "Background", "_bg_color")
        self._projection = self._combo(
            view, "Projection", ["Perspective", "Orthographic"],
            1 if settings.parallel_projection else 0,
        )
        self._show_axes = self._check(view, "a/b/c axes", settings.show_lattice_vectors)
        self._show_orient = self._check(view, "Orientation marker", settings.show_orientation_axes)
        self._sphere_detail = self._combo(view, "Sphere detail",
                                          [name for name, _ in _SPHERE_DETAIL],
                                          _option_index(_SPHERE_DETAIL, settings.sphere_detail))
        self._sphere_detail.setToolTip("How smooth the spheres are. Automatic makes them coarser\n"
                                       "as the number of atoms grows.")
        self._finish = self._combo(view, "Finish", [name for name, _ in _FINISHES],
                                   _option_index(_FINISHES, settings.surface_finish))
        self._finish.setToolTip("How the atoms catch the light: no highlight, a soft one,\n"
                                "or a small bright one.")
        self._lighting = self._combo(view, "Lighting", [name for name, _ in _LIGHTING],
                                     _option_index(_LIGHTING, settings.lighting))
        self._lighting.setToolTip("Soft spreads the light evenly and leaves the shading to the\n"
                                  "shadows; strong takes most of it from one light.")
        self._light_from = self._combo(view, "Light from", [name for name, _ in _LIGHT_FROM],
                                       _option_index(_LIGHT_FROM, settings.light_direction))
        self._light_from.setToolTip("Where the main light comes from, as you look at the picture.")
        self._shadows = self._float_row(view, "Shadows", settings.shadows, 0.0, 1.0, 0.05)
        self._shadows.setToolTip("How strongly atoms shade their neighbours (ambient occlusion).\n"
                                 "0 turns it off.")
        self._silhouette = self._float_row(
            view, "Silhouette (px)", settings.silhouette_width, 0.0, 5.0, 0.5)
        self._silhouette.setToolTip("Lines along the edges of atoms and bonds, this many pixels\n"
                                    "wide at any zoom. 0 draws none.")
        self._silhouette_color = settings.silhouette_color
        self._color_row(view, "Silhouette colour", "_silhouette_color")

        layout.addStretch(1)

        # A footer pinned below the scrolling sections, not a button after the
        # last of them: it is about the whole panel rather than about View, and
        # it stays in the same place however much is unfolded above it. Flat and
        # quiet, since it is the one control nobody should press by accident.
        footer = QWidget()
        footer.setObjectName("displayFooter")
        footer.setStyleSheet(
            "#displayFooter { border-top: 1px solid palette(midlight); }"
            "QPushButton#resetDefaults { border: none; background: transparent;"
            " color: palette(mid); padding: 2px 4px; }"
            "QPushButton#resetDefaults:hover { color: palette(text);"
            " text-decoration: underline; }"
        )
        row = QHBoxLayout(footer)
        row.setContentsMargins(14, 6, 14, 8)
        row.addStretch(1)
        self._reset_button = QPushButton("Reset to defaults")
        self._reset_button.setObjectName("resetDefaults")
        self._reset_button.setFlat(True)
        self._reset_button.setCursor(Qt.PointingHandCursor)
        self._reset_button.setToolTip("Every setting back to its default, and the background "
                                      "to the app's light or dark one.")
        self._reset_button.clicked.connect(self.reset)
        row.addWidget(self._reset_button)
        outer.addWidget(footer)

        self._loading = False

    # ── section + widget builders (each wired to emit on change) ────────
    def _group(self, layout: QVBoxLayout, title: str, collapsed: bool = False,
               switch: Optional[str] = None) -> _Section:
        return _Section(layout, title, collapsed=collapsed, switch=switch)

    def _switch(self, section: _Section, value: bool) -> QCheckBox:
        """The on/off checkbox on a section's header, wired like any other check."""
        box = section.switch
        box.setChecked(value)
        box.toggled.connect(self._emit)
        return box

    def _float_row(self, form, label, value, lo, hi, step) -> QDoubleSpinBox:
        """A slider + spin box bound together over ``[lo, hi]``."""
        box = QDoubleSpinBox()
        box.setRange(lo, hi)
        box.setSingleStep(step)
        box.setDecimals(2)
        box.setValue(value)

        slider = QSlider(Qt.Horizontal)
        slider.setRange(0, 1000)

        def to_slider(v: float) -> int:
            return int(round((v - lo) / (hi - lo) * 1000))

        def from_slider(s: int) -> float:
            return lo + (s / 1000.0) * (hi - lo)

        slider.setValue(to_slider(value))
        guard = {"lock": False}

        def on_box(v: float) -> None:
            if guard["lock"]:
                return
            guard["lock"] = True
            slider.setValue(to_slider(v))
            guard["lock"] = False
            self._emit_soon()

        def on_slider(s: int) -> None:
            if guard["lock"]:
                return
            guard["lock"] = True
            box.setValue(from_slider(s))
            guard["lock"] = False
            self._emit_soon()

        box.valueChanged.connect(on_box)
        slider.valueChanged.connect(on_slider)

        _set_value_width(box)
        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(8)
        h.addWidget(slider, 1)
        h.addWidget(box, 0)
        form.add(label, row)
        return box

    def _int_row(self, form, label, value, lo, hi) -> QSpinBox:
        # Debounced like the sliders: holding a spin box's arrow auto-repeats, and
        # "Min. coordination" re-runs the coordination analysis on every step.
        box = QSpinBox()
        box.setRange(lo, hi)
        box.setValue(value)
        _set_value_width(box)
        box.valueChanged.connect(self._emit_soon)
        form.add(label, _left(box))
        return box

    def _check(self, form, label, value) -> QCheckBox:
        """A checkbox carrying its own text, spanning the row.

        Not a label in the form's label column with a bare box after it, which
        puts every tick at a different x. A checkbox reads as one thing;
        split across two columns, a column of them looks scattered.
        """
        box = QCheckBox(label)
        box.setChecked(value)
        box.toggled.connect(self._emit)
        form.add_wide(box)
        return box

    def _combo(self, form, label, items, index) -> QComboBox:
        box = QComboBox()
        box.addItems(items)
        box.setCurrentIndex(index)
        box.currentIndexChanged.connect(self._emit)
        form.add(label, box)
        return box

    def _shown_colour(self, attr: str) -> str:
        """What a swatch shows: the colour, or for an automatic one, its effect."""
        value = getattr(self, attr)
        if value:
            return value
        from crystalline.viz.renderer import _readable_on

        return _readable_on(self._bg_color)

    def _color_row(self, form, label, attr: str) -> QPushButton:
        """A swatch button that opens the colour picker; writes to ``self.<attr>``."""
        button = QPushButton()
        self._paint_swatch(button, self._shown_colour(attr))
        if not getattr(self, attr):
            button.setToolTip("Automatic: black or white, whichever reads on the "
                              "background. Click to choose a colour.")
        button.clicked.connect(lambda: self._pick_color(button, attr))
        self._color_buttons[attr] = button
        form.add(label, _left(button))
        return button

    def _pick_color(self, button: QPushButton, attr: str) -> None:
        current = QColor(self._shown_colour(attr))
        chosen = QColorDialog.getColor(current, self, "Choose colour")
        if chosen.isValid():
            setattr(self, attr, chosen.name())
            self._paint_swatch(button, chosen.name())
            self._emit()

    @staticmethod
    def _paint_swatch(button: QPushButton, color: str) -> None:
        """Paint a colour chip: the colour itself, and nothing written on it.

        No hex code printed across it: that puts a string nobody reads on top of
        the one thing the control is for, and at swatch size the text crowds the
        colour out entirely. The row's own label already says what the colour is
        *for*, so the chip only has to show the colour; the hex is in the
        tooltip, where it is available without being in the way.

        The border is a translucent black so it reads as an edge on a pale fill
        and disappears into a dark one, rather than being a fixed grey that
        stands out against half the colours it has to frame.
        """
        button.setText("")
        button.setToolTip(f"{color} — click to change")
        button.setFixedSize(_SWATCH_SIZE, _SWATCH_SIZE)
        button.setCursor(Qt.PointingHandCursor)
        highlight = QColor(color).lighter(112).name()
        # A disc, not a rectangle. A colour rectangle in a form column reads as
        # another field — a filled input someone might type into — and a row of
        # them looks like a table of swatches rather than a set of choices. A
        # disc reads as a colour, and for the per-element rows it reads as the
        # atom it paints. The ring is translucent black so it holds an edge on a
        # pale fill and disappears into a dark one.
        button.setStyleSheet(f"""
            QPushButton {{
                background-color: {color};
                border: 1px solid rgba(0, 0, 0, 0.30);
                border-radius: {_SWATCH_SIZE // 2}px;
                padding: 0;
                margin: 0;
            }}
            QPushButton:hover {{
                background-color: {highlight};
                border: 2px solid rgba(0, 0, 0, 0.55);
            }}
        """)

    # ── thermal ellipsoids (rebuilt for each file's temperatures) ───────
    def set_adp_temperatures(self, labels, autoshow: bool = False) -> None:
        """List the temperatures the loaded run reported ADPs for.

        An empty list means the file has none, and the whole group is disabled
        rather than hidden: the controls stay where the user learnt they are,
        greyed out with a reason.

        ``autoshow`` switches the ellipsoids on — a file that went to the trouble
        of computing ADPs is a file whose ADPs you want to see. Only the file
        loader passes it; a cell-view or supercell change re-lists the same
        temperatures and must not overrule a user who has switched them off.
        """
        labels = list(labels)
        keep = self._adp_temp.currentIndex()
        if keep < 0:  # never populated: fall back to the index the settings asked for
            keep = self._initial_adp_index
        # Save and restore rather than clear: this also runs from __init__, where
        # the panel is still being built and an emit would read widgets that
        # don't exist yet.
        was_loading = self._loading
        self._loading = True
        self._adp_temp.clear()
        self._adp_temp.addItems(labels)
        if labels:
            self._adp_temp.setCurrentIndex(min(max(keep, 0), len(labels) - 1))
        self._loading = was_loading

        available = bool(labels)
        self._adp_group.set_enabled(available)
        self._show_adp.setEnabled(available)
        self._show_adp.setToolTip(
            "" if available else "This output has no ADP data (needs the ADP keyword)"
        )
        # Both of these emit, which is the point: one clears stale ellipsoids,
        # the other draws the new file's.
        if not available and self._show_adp.isChecked():
            self._show_adp.setChecked(False)
        elif available and autoshow and not self._show_adp.isChecked():
            self._show_adp.setChecked(True)

    # ── phonon arrows (only for a file that has modes) ──────────────────
    def set_phonons_available(self, available: bool) -> None:
        """Offer the arrow controls only for a file with modes to draw them for.

        Disabled rather than hidden, as the ellipsoids are: the controls stay
        where they were learnt, greyed out with a reason. The switch goes off
        with them, so a file with no modes cannot leave arrows asked for.
        """
        available = bool(available)
        self._enable_arrow_controls(available)
        # Emits, which is the point: arrows asked for by the file before are
        # taken off the view with the modes they described.
        if not available and self._show_arrows.isChecked():
            self._show_arrows.setChecked(False)

    def _enable_arrow_controls(self, available: bool) -> None:
        """Grey the arrow group, or let it be used, without touching the switch."""
        self._arrows_group.set_enabled(available)
        self._show_arrows.setEnabled(available)
        self._show_arrows.setToolTip(
            "" if available else "This structure has no vibrational modes to draw"
        )

    def set_background(self, color: str) -> None:
        """Set the 3D ground from outside the panel, and show it in the swatch.

        Used when the app theme changes: a dark chrome around a white viewport
        looks like a bug rather than a choice. Emits, so the change reaches the
        renderer by the same route as a click on the swatch would.
        """
        if color == self._bg_color:
            return
        self._bg_color = color
        button = self._color_buttons.get("_bg_color")
        if button is not None:
            self._paint_swatch(button, color)
        self._repaint_automatic()
        self._emit()

    def _repaint_automatic(self) -> None:
        """Repaint the swatches whose colour follows the background."""
        label = self._color_buttons.get("_atom_label_color")
        if label is not None and not self._atom_label_color:
            self._paint_swatch(label, self._shown_colour("_atom_label_color"))
            label.setToolTip("Automatic: black or white, whichever reads on the "
                             "background. Click to choose a colour.")

    def reset(self) -> None:
        """Every setting back to its default, the background to the app's.

        The default background is the one of the app's light or dark
        appearance, not the white in :class:`RenderSettings`: a reset that
        turned a dark viewport white would read as a fault. A ground the user
        chose goes too, and the background follows the appearance again.
        """
        from dataclasses import replace

        from PySide6.QtWidgets import QApplication

        from crystalline.ui import theme

        ground = theme.active_palette(QApplication.instance()).scene
        self.load(replace(RenderSettings(), background_color=ground))
        self._emit()

    def load(self, settings: RenderSettings) -> None:
        """Show ``settings`` in every control, without emitting."""
        self._loading = True
        try:
            for box, value in ((self._atom_scale, settings.atom_scale),
                               (self._atom_opacity, settings.atom_opacity),
                               (self._bond_radius, settings.bond_radius),
                               (self._bond_tol, settings.bond_tolerance),
                               (self._hbond_width, settings.hydrogen_bond_width),
                               (self._cell_width, settings.cell_line_width),
                               (self._poly_opacity, settings.polyhedra_opacity),
                               (self._poly_edge, settings.polyhedra_edge_width),
                               (self._adp_opacity, settings.adp_opacity),
                               (self._arrow_scale, settings.mode_arrow_scale),
                               (self._label_size, settings.atom_label_size),
                               (self._shadows, settings.shadows),
                               (self._silhouette, settings.silhouette_width),
                               (self._poly_min, settings.polyhedra_min_vertices)):
                box.setValue(value)
            for check, value in ((self._show_labels, settings.show_atom_labels),
                                 (self._show_bonds, settings.show_bonds),
                                 (self._show_hbonds, settings.show_hydrogen_bonds),
                                 (self._show_cell, settings.show_cell),
                                 (self._show_poly, settings.show_polyhedra),
                                 (self._show_adp, settings.show_adp_ellipsoids),
                                 (self._show_arrows, settings.show_mode_arrows),
                                 (self._arrow_proportional, settings.mode_arrow_proportional),
                                 (self._arrow_phase_colors, settings.mode_arrow_phase_colors),
                                 (self._show_axes, settings.show_lattice_vectors),
                                 (self._show_orient, settings.show_orientation_axes)):
                if check.isEnabled() or not value:
                    check.setChecked(value)
            self._adp_probability.setCurrentIndex(
                _closest_index(_ADP_PROBABILITIES, settings.adp_probability))
            self._projection.setCurrentIndex(1 if settings.parallel_projection else 0)
            self._atom_radii.setCurrentIndex(_option_index(_RADII, settings.atom_radii))
            self._sphere_detail.setCurrentIndex(
                _option_index(_SPHERE_DETAIL, settings.sphere_detail))
            self._finish.setCurrentIndex(_option_index(_FINISHES, settings.surface_finish))
            self._lighting.setCurrentIndex(_option_index(_LIGHTING, settings.lighting))
            self._light_from.setCurrentIndex(_option_index(_LIGHT_FROM, settings.light_direction))
            for attr, value in (("_bg_color", settings.background_color),
                                ("_atom_label_color", settings.atom_label_color),
                                ("_bond_color", settings.bond_color),
                                ("_hbond_color", settings.hydrogen_bond_color),
                                ("_cell_color", settings.cell_color),
                                ("_mode_arrow_color", settings.mode_arrow_color),
                                ("_measure_point_color", settings.measure_point_color),
                                ("_measure_line_color", settings.measure_line_color),
                                ("_symmetry_axis_color", settings.symmetry_axis_color),
                                ("_symmetry_plane_color", settings.symmetry_plane_color),
                                ("_symmetry_point_color", settings.symmetry_point_color),
                                ("_silhouette_color", settings.silhouette_color)):
                setattr(self, attr, value)
                button = self._color_buttons.get(attr)
                if button is not None:
                    self._paint_swatch(button, self._shown_colour(attr))
            self._repaint_automatic()
            self._atom_colors = {int(z): c for z, c in settings.atom_colors}
            for z, button in self._elem_buttons.items():
                self._paint_swatch(button, self._atom_colors.get(z, _jmol_hex(z)))
        finally:
            self._loading = False

    def background(self) -> str:
        """The 3D ground currently set."""
        return self._bg_color

    # ── per-element colours (rebuilt for each structure's elements) ─────
    def set_elements(self, numbers) -> None:
        """Show a colour swatch per distinct element in the current structure."""
        zs = sorted({int(z) for z in numbers})
        # Removed through the widgets we kept, never through the grid's layout
        # items: reparenting a widget makes Qt delete its QWidgetItem, and
        # PySide6 6.11 keeps a stale wrapper for an item fetched with
        # itemAtPosition. The next object Qt allocates at that address — a list
        # row in another panel — is then handed out as that wrapper, and
        # destroying it segfaults. That crashed the app on almost every file
        # load and cell switch.
        for widget in self._elem_widgets:
            self._elem_grid.removeWidget(widget)
            widget.hide()
            widget.deleteLater()
        self._elem_widgets = []
        self._elem_buttons = {}
        # Rows of the grid, so they stay above the reset button.
        row = self._elem_first_row
        for z in zs:
            button = QPushButton()
            self._paint_swatch(button, self._atom_colors.get(z, _jmol_hex(z)))
            button.clicked.connect(lambda _c=False, zz=z, b=button: self._pick_element_color(zz, b))
            self._elem_buttons[z] = button
            caption = QLabel(chemical_symbols[z])
            swatch = _left(button)
            self._elem_grid.addWidget(caption, row, 0, Qt.AlignLeft | Qt.AlignVCenter)
            self._elem_grid.addWidget(swatch, row, 1)
            self._elem_widgets += [caption, swatch]
            row += 1

    def _pick_element_color(self, z: int, button: QPushButton) -> None:
        current = QColor(self._atom_colors.get(z, _jmol_hex(z)))
        chosen = QColorDialog.getColor(current, self, f"Colour for {chemical_symbols[z]}")
        if chosen.isValid():
            self._atom_colors[z] = chosen.name()
            self._paint_swatch(button, chosen.name())
            self._emit()

    def _reset_element_colors(self) -> None:
        self._atom_colors = {}
        for z, button in self._elem_buttons.items():
            self._paint_swatch(button, _jmol_hex(z))
        self._emit()

    def _emit_soon(self) -> None:
        """Report a continuous control's change once the drag settles."""
        if self._loading:
            return
        self._settle.start()  # restarts the wait if one is already running

    def _emit(self) -> None:
        # A discrete control emitting now must not be overtaken by a slider tick
        # still sitting on the timer, which would push the older settings last.
        self._settle.stop()
        if self._loading:
            return
        self._on_change(self.settings())

    def settings(self) -> RenderSettings:
        """The settings the controls show."""
        return (
            RenderSettings(
                atom_scale=self._atom_scale.value(),
                atom_opacity=self._atom_opacity.value(),
                atom_radii=_RADII[self._atom_radii.currentIndex()][1],
                sphere_detail=_SPHERE_DETAIL[self._sphere_detail.currentIndex()][1],
                surface_finish=_FINISHES[self._finish.currentIndex()][1],
                atom_colors=tuple(sorted((int(z), c) for z, c in self._atom_colors.items())),
                show_atom_labels=self._show_labels.isChecked(),
                atom_label_size=self._label_size.value(),
                atom_label_color=self._atom_label_color,
                show_bonds=self._show_bonds.isChecked(),
                bond_radius=self._bond_radius.value(),
                bond_tolerance=self._bond_tol.value(),
                bond_color=self._bond_color,
                show_hydrogen_bonds=self._show_hbonds.isChecked(),
                hydrogen_bond_color=self._hbond_color,
                hydrogen_bond_width=self._hbond_width.value(),
                show_cell=self._show_cell.isChecked(),
                cell_color=self._cell_color,
                cell_line_width=self._cell_width.value(),
                show_lattice_vectors=self._show_axes.isChecked(),
                show_orientation_axes=self._show_orient.isChecked(),
                show_polyhedra=self._show_poly.isChecked(),
                polyhedra_opacity=self._poly_opacity.value(),
                polyhedra_min_vertices=self._poly_min.value(),
                polyhedra_edge_width=self._poly_edge.value(),
                show_adp_ellipsoids=self._show_adp.isChecked(),
                adp_probability=_ADP_PROBABILITIES[self._adp_probability.currentIndex()],
                adp_opacity=self._adp_opacity.value(),
                adp_temperature_index=max(self._adp_temp.currentIndex(), 0),
                show_mode_arrows=self._show_arrows.isChecked(),
                mode_arrow_scale=self._arrow_scale.value(),
                mode_arrow_proportional=self._arrow_proportional.isChecked(),
                mode_arrow_phase_colors=self._arrow_phase_colors.isChecked(),
                mode_arrow_color=self._mode_arrow_color,
                measure_point_color=self._measure_point_color,
                measure_line_color=self._measure_line_color,
                symmetry_axis_color=self._symmetry_axis_color,
                symmetry_plane_color=self._symmetry_plane_color,
                symmetry_point_color=self._symmetry_point_color,
                background_color=self._bg_color,
                parallel_projection=self._projection.currentIndex() == 1,
                shadows=self._shadows.value(),
                lighting=_LIGHTING[self._lighting.currentIndex()][1],
                light_direction=_LIGHT_FROM[self._light_from.currentIndex()][1],
                silhouette_width=self._silhouette.value(),
                silhouette_color=self._silhouette_color,
            )
        )

    def apply(self, settings: RenderSettings) -> None:
        """Show ``settings`` in the controls and pass them on, as a change made
        here would be: how a quick style chosen elsewhere reaches the view."""
        self.load(settings)
        self._emit()


__all__ = ["DisplayPanel"]
