"""Menu-bar, toolbar and About-dialog construction for :class:`MainWindow`.

Split out so ``main_window`` stays about *behaviour* — what happens when an
action fires — while everything here is declarative: create actions, connect
them to the window's slots, and stash on the window the ones it later enables
or disables (``_undo_action``, ``_edit_tool_actions``, ``_plot_actions``, …).

Every function takes the window it builds for and keeps no state of its own,
so the ordering constraints stay visible in one place: the Edit menu must be
built before the toolbar (which reuses the undo/redo actions), and the View
menu before the toolbar's ``_update_view_actions`` call.
"""

from __future__ import annotations

import sys

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QAction, QActionGroup, QIcon, QKeySequence
from PySide6.QtWidgets import QComboBox, QLabel, QToolBar, QToolButton, QWidget

from crystalline.core.cells import CellView
from crystalline.ui.widgets import ToggleSwitch

# How far one click of the toolbar's rotate buttons orbits the view. The chips'
# appearance lives in the theme (they carry a "chip" property it styles), so a
# theme change restyles them without anything here being told about it.
_ROTATE_STEP_DEG = 15.0

# The orbit chips, shared with the Brillouin-zone view so the two 3D views
# offer the same gestures. The signs say what the *scene* does — press ▶ and
# the crystal turns right — because that is what the arrow on the button
# promises and what the eye follows. See :func:`camera_angles`.
#
# Each is drawn from a bundled glyph, as undo and redo are, rather than from a
# text arrow: ◀ and ↻ come from whatever font has them, at that font's weight
# and baseline, and would sit beside the drawn icons as visibly something else.
ROTATE_CHIPS = (
    ("rotate-left.svg", "Rotate left", -1.0, 0.0, 0.0),
    ("rotate-right.svg", "Rotate right", 1.0, 0.0, 0.0),
    ("rotate-up.svg", "Rotate up", 0.0, 1.0, 0.0),
    ("rotate-down.svg", "Rotate down", 0.0, -1.0, 0.0),
    ("rotate-anticlockwise.svg", "Rotate anticlockwise in the screen plane", 0.0, 0.0, -1.0),
    ("rotate-clockwise.svg", "Rotate clockwise in the screen plane", 0.0, 0.0, 1.0),
)


def tab_shortcuts(standard) -> list:
    """The keys for the next or previous tab: the platform's, and ⌃Tab on macOS.

    Qt's macOS bindings for the next document are ⌘} and ⌘Tab, and ⌘Tab is the
    system's own app switcher, so it never reaches the window. Every Mac app
    with tabs steps through them with the Control key instead (Qt's ``Meta``
    there): ⌃Tab forwards, ⌃⇧Tab back. Shift turns Tab into Backtab, so both
    spellings are bound.
    """
    keys = list(QKeySequence.keyBindings(standard))
    if sys.platform == "darwin":
        extra = (("Meta+Tab",) if standard == QKeySequence.NextChild
                 else ("Meta+Shift+Tab", "Meta+Shift+Backtab"))
        keys += [QKeySequence(key) for key in extra]
    return keys


def camera_angles(azimuth: float, elevation: float, roll: float, step: float):
    """A chip's scene direction as the camera angles that produce it.

    Orbiting the camera to the right slides the scene to the *left*, so the two
    are opposite in azimuth and elevation. The buttons are labelled with arrows
    and read as "turn the thing I am looking at", so the chips are written
    scene-side and converted here — in one place, for both views.

    Roll needs no flip: ``rotate_view`` already negates it, so a positive roll
    turns the scene clockwise on screen rather than the camera.
    """
    return -azimuth * step, -elevation * step, roll * step


def rotate_step_box(parent):
    """How far one press of a rotate chip turns the view, in degrees."""
    from PySide6.QtWidgets import QSpinBox

    box = QSpinBox(parent)
    box.setRange(1, 90)
    box.setValue(int(_ROTATE_STEP_DEG))
    box.setSuffix("°")
    # As tall as the chips it sits among, or the row has a step in it.
    box.setFixedSize(64, CHIP_SIZE.height())
    box.setToolTip("How far one press of a rotate button turns the view.")
    return box


def glyph_icon(name: str) -> QIcon:
    """A bundled glyph in the current theme's text colour."""
    from PySide6.QtWidgets import QApplication

    from crystalline.ui import theme

    return theme.monochrome_icon(name, theme.active_palette(QApplication.instance()).text)


def rotate_chip(parent, glyph: str, tooltip: str) -> "QToolButton":
    """One orbit chip: its glyph, kept with it so a theme change can redraw it."""
    button = QToolButton(parent)
    button.setIcon(glyph_icon(glyph))
    button.setProperty("glyph", glyph)
    button.setToolTip(tooltip)
    button.setAccessibleName(tooltip)
    button.setAutoRepeat(True)  # hold to keep turning
    style_chip(button, "ghost")
    return button


def reset_view_icon():
    """The reset-the-view glyph — a cube seen from a corner — in theme colour."""
    from PySide6.QtWidgets import QApplication

    from crystalline.ui import theme

    palette = theme.active_palette(QApplication.instance())
    return theme.monochrome_icon("view-cube.svg", palette.text)


# Every chip in every toolbar draws its glyph at this size. Set per button
# rather than per toolbar, so it does not also shrink the undo/redo icons —
# and shared, because two toolbars with different chip sizes look like two
# applications.
CHIP_ICON = QSize(22, 16)

# And every chip is this size. A QToolButton showing an icon asks for more room
# than one showing text, so without this the axis chips stand a head taller than
# the rotate chips beside them — in both toolbars, differently.
CHIP_SIZE = QSize(40, 26)


def theme_axis_colour(axis: int) -> str:
    """The toolbar colour of lattice axis 0, 1 or 2 (a red, b green, c blue)."""
    from crystalline.ui import theme

    return theme.AXIS_COLOURS[axis]


def style_chip(button, kind: str, axis: str = "") -> None:
    """Give a toolbar button its shape: one size and one icon size, everywhere."""
    button.setProperty("chip", kind)
    if axis:
        button.setProperty("axis", axis)
    button.setIconSize(CHIP_ICON)
    button.setFixedSize(CHIP_SIZE)


def axis_icon(base: str, subscript: str, colour: str, font) -> QIcon:
    """An axis chip's label, drawn rather than set as text.

    Drawn for two reasons. A QToolButton renders plain text, and Unicode has a
    subscript x but no subscript y or z — so ``k_y`` cannot be written as a
    string at all. And once one toolbar's chips are icons, the other's must be
    too, or the same control is two different sizes in two windows.
    """
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QColor, QFont, QFontMetrics, QIcon, QPainter, QPixmap

    big = QFont(font)
    big.setBold(True)
    big.setPointSizeF(font.pointSizeF() + 1.0)
    small = QFont(big)
    small.setPointSizeF(big.pointSizeF() * 0.68)

    big_metrics, small_metrics = QFontMetrics(big), QFontMetrics(small)
    drop = small_metrics.height() * 0.28 if subscript else 0.0
    width = big_metrics.horizontalAdvance(base) + 2
    if subscript:
        width += small_metrics.horizontalAdvance(subscript)
    height = int(big_metrics.height() + drop) + 2

    # Drawn at the screen's real pixel density: a pixmap made at logical size
    # on a 2x display is blown up, which is exactly the soft look to avoid.
    ratio = 2
    pixmap = QPixmap(int(width) * ratio, height * ratio)
    pixmap.setDevicePixelRatio(ratio)
    pixmap.fill(Qt.transparent)
    # ``with``, so a failure in here cannot leave Qt painting on a pixmap that
    # is then destroyed — which does not raise, it kills the process later.
    with QPainter(pixmap) as painter:
        painter.setRenderHint(QPainter.TextAntialiasing, True)
        painter.setPen(QColor(colour))
        baseline = big_metrics.ascent()
        painter.setFont(big)
        painter.drawText(1, baseline, base)
        if subscript:
            painter.setFont(small)
            painter.drawText(1 + big_metrics.horizontalAdvance(base),
                             int(baseline + drop), subscript)
    return QIcon(pixmap)


def build_menus(window) -> None:
    """Build the whole menu bar and the toolbars, in dependency order."""
    _build_file_menu(window)
    _build_cell_menu(window)
    _build_edit_menu(window)
    _build_view_menu(window)
    _build_plot_menu(window)
    _build_help_menu(window)
    _build_toolbars(window)


# ── File ──────────────────────────────────────────────────────────────────
def _build_file_menu(window) -> None:
    file_menu = window.menuBar().addMenu("&File")

    # Every file opens in a tab of its own; several can be chosen at once.
    open_action = QAction("Open…", window)
    open_action.setShortcut("Ctrl+O")
    open_action.triggered.connect(window._open_file)
    file_menu.addAction(open_action)

    # A structure of one's own, from a periodicity, a lattice and atoms.
    new_action = QAction("New structure…", window)
    new_action.setShortcut("Ctrl+N")
    new_action.triggered.connect(window._build_structure)
    file_menu.addAction(new_action)

    # The same list the welcome page shows, filled each time it is opened so
    # it is never staler than the files on disk.
    recent_menu = file_menu.addMenu("Open recent")
    recent_menu.aboutToShow.connect(lambda: _fill_recent_menu(window, recent_menu))
    window._recent_menu = recent_menu

    close_tab = QAction("Close tab", window)
    close_tab.setShortcuts(QKeySequence.Close)  # Ctrl+W (and Ctrl+F4), ⌘W on macOS
    close_tab.triggered.connect(window._close_current_tab)
    file_menu.addAction(close_tab)

    # Importing atoms only makes sense once there's a structure to add them to —
    # enabled by ``_update_import_action`` after a file is opened.
    window._import_action = QAction("Import atoms into structure…", window)
    window._import_action.setEnabled(False)
    window._import_action.triggered.connect(window._import_atoms)
    file_menu.addAction(window._import_action)

    file_menu.addSeparator()
    save_gui = QAction("Save structure as .gui…", window)
    save_gui.triggered.connect(window._save_gui)
    file_menu.addAction(save_gui)

    save_cif = QAction("Save structure as .cif…", window)
    save_cif.triggered.connect(window._save_cif)
    file_menu.addAction(save_cif)

    build_input = QAction("Build CRYSTAL input (.d12)…", window)
    build_input.triggered.connect(window._build_crystal_input)
    file_menu.addAction(build_input)

    build_properties = QAction("Build properties input (.d3)…", window)
    build_properties.triggered.connect(window._build_properties_input)
    file_menu.addAction(build_properties)

    file_menu.addSeparator()
    export_image = QAction("Export image…", window)
    export_image.triggered.connect(window._export_image)
    file_menu.addAction(export_image)

    window._export_anim_action = QAction("Export phonon animation…", window)
    window._export_anim_action.triggered.connect(window._export_animation)
    file_menu.addAction(window._export_anim_action)


# ── Cell ──────────────────────────────────────────────────────────────────
def _build_cell_menu(window) -> None:
    """A 'Cell' menu: supercell and boundary-completion of the crystallographic cell."""
    cell_menu = window.menuBar().addMenu("&Cell")

    # Which cell the viewport draws. The crystallographic (conventional) cell is
    # what a crystallographer expects to see; the primitive one is the cell
    # CRYSTAL works in, and the one a Molden file's orbital coefficients are
    # expressed on. Exclusive, so it reads as one choice rather than two toggles.
    window._cell_view_group = QActionGroup(window)
    window._cell_view_group.setExclusive(True)
    window._cell_view_actions = {}
    for label, view, tip in (
        ("Crystallographic cell", CellView.CRYSTALLOGRAPHIC,
         "The conventional cell — what a crystallographer expects to see"),
        ("Primitive cell", CellView.PRIMITIVE,
         "The cell as loaded, which is the one CRYSTAL works in"),
    ):
        action = QAction(label, window, checkable=True)
        action.setToolTip(tip)
        action.setChecked(view is window._cell_view)
        action.triggered.connect(lambda _checked=False, v=view: window._set_cell_view(v))
        window._cell_view_group.addAction(action)
        cell_menu.addAction(action)
        window._cell_view_actions[view] = action
    cell_menu.addSeparator()

    window._lattice_action = QAction("Lattice parameters…", window)
    window._lattice_action.triggered.connect(window._open_lattice_dialog)
    cell_menu.addAction(window._lattice_action)

    window._supercell_action = QAction("Supercell…", window)
    window._supercell_action.triggered.connect(window._open_supercell_dialog)
    cell_menu.addAction(window._supercell_action)

    # A defect needs the supercell to be the crystal, not a drawing of it.
    window._supercell_to_cell_action = QAction("Make supercell the unit cell", window)
    window._supercell_to_cell_action.setToolTip(
        "Take the supercell on screen, edits included, as the structure's cell — "
        "so that a vacancy or a substitution in it is a defect of the crystal"
    )
    window._supercell_to_cell_action.setEnabled(False)
    window._supercell_to_cell_action.triggered.connect(window._supercell_to_cell)
    cell_menu.addAction(window._supercell_to_cell_action)

    # Show whole molecules/atoms that only partially belong to the cell
    # (their periodic images poke in) — the "packed" view, on by default.
    # Unchecking restricts the view to the cell's own atoms.
    window._boundary_action = QAction("Complete coordination at cell boundary", window, checkable=True)
    window._boundary_action.setChecked(window._show_boundary)
    window._boundary_action.toggled.connect(window._on_boundary_toggled)
    cell_menu.addAction(window._boundary_action)

    # The panel this opens is not one of the docks shown at startup: it is asked
    # for, from here, when someone wants the analysis.
    cell_menu.addSeparator()
    symmetry_action = QAction("Point symmetry analysis", window)
    symmetry_action.setToolTip(
        "Find the rotation axes, mirror planes and centre of inversion that hold "
        "a point of the structure fixed, and draw them over it"
    )
    symmetry_action.triggered.connect(window._show_symmetry_panel)
    cell_menu.addAction(symmetry_action)

    zone_action = QAction("Brillouin zone…", window)
    zone_action.setToolTip(
        "Draw the first Brillouin zone of this lattice and its high-symmetry points"
    )
    zone_action.triggered.connect(window._show_brillouin_zone)
    cell_menu.addAction(zone_action)


# ── Edit ──────────────────────────────────────────────────────────────────
def _build_edit_menu(window) -> None:
    """An 'Edit' menu: turn editing on, select atoms, and run edit tools."""
    edit_menu = window.menuBar().addMenu("&Edit")

    window._undo_action = QAction(_history_icon("undo.svg"), "Undo", window)
    window._undo_action.setShortcut("Ctrl+Z")
    window._undo_action.setToolTip("Undo (Ctrl+Z)")
    window._undo_action.triggered.connect(window._undo)
    window._undo_action.setEnabled(False)
    edit_menu.addAction(window._undo_action)

    window._redo_action = QAction(
        _history_icon("redo.svg"), "Redo", window
    )
    window._redo_action.setShortcuts(["Ctrl+Shift+Z", "Ctrl+Y"])
    window._redo_action.setToolTip("Redo (Ctrl+Shift+Z)")
    window._redo_action.triggered.connect(window._redo)
    window._redo_action.setEnabled(False)
    edit_menu.addAction(window._redo_action)
    edit_menu.addSeparator()

    window._edit_mode_action = QAction("Editing mode", window, checkable=True)
    window._edit_mode_action.setShortcut("Ctrl+E")
    window._edit_mode_action.toggled.connect(window._set_editing)
    edit_menu.addAction(window._edit_mode_action)

    edit_menu.addSeparator()
    for text, slot, shortcut in (
        ("Select all", window._select_all, "Ctrl+A"),
        ("Clear selection", window._clear_selection, None),
        ("Invert selection", window._invert_selection, None),
    ):
        action = QAction(text, window)
        if shortcut:
            action.setShortcut(shortcut)
        action.triggered.connect(slot)
        edit_menu.addAction(action)

    edit_menu.addSeparator()
    # These act on the current selection and only while editing is on.
    window._edit_tool_actions = []
    for text, slot, shortcut in (
        ("Delete selected", window._delete_selected, "Del"),
        ("Duplicate selected", window._duplicate_selected, "Ctrl+D"),
        ("Translate selected…", window._translate_selected, None),
        ("Rotate selected…", window._rotate_selected, None),
        ("Set element of selected…", window._set_element_selected, None),
    ):
        action = QAction(text, window)
        if shortcut:
            action.setShortcut(shortcut)
        action.triggered.connect(slot)
        edit_menu.addAction(action)
        window._edit_tool_actions.append(action)

    edit_menu.addSeparator()
    restore_action = QAction("Restore geometry", window)
    restore_action.setShortcut("Ctrl+R")
    restore_action.triggered.connect(window._restore_geometry)
    edit_menu.addAction(restore_action)
    window._update_edit_actions()


def _history_icon(name: str) -> QIcon:
    """The undo or redo glyph, drawn in the current theme's text colour.

    Ours rather than the desktop's: ``QIcon.fromTheme`` is null on macOS and
    Windows, and the ``QStyle`` fallback is drawn by whichever style is active —
    so it vanished the moment the app moved to Fusion for the stylesheet, and the
    toolbar fell back to showing the words.
    """
    from PySide6.QtWidgets import QApplication

    from crystalline.ui import theme

    palette = theme.active_palette(QApplication.instance())
    return theme.monochrome_icon(name, palette.text)


def refresh_history_icons(window) -> None:
    """Redraw the undo/redo glyphs for the current theme (see :func:`_history_icon`)."""
    for attribute, name in (("_undo_action", "undo.svg"), ("_redo_action", "redo.svg")):
        action = getattr(window, attribute, None)
        if action is not None:
            action.setIcon(_history_icon(name))
    # The reset chip is drawn the same way, and vanishes into the toolbar if it
    # keeps the other theme's colour.
    reset = getattr(window, "_reset_view_button", None)
    if reset is not None:
        reset.setIcon(reset_view_icon())
    for button in getattr(window, "_rotate_buttons", ()):
        button.setIcon(glyph_icon(button.property("glyph")))


def refresh_appearance_button(window) -> None:
    """Redraw the lamp for the current theme, and put its switch where it belongs.

    The switch is set with its signal blocked: it displays the theme in force,
    and echoing the change back would ask for the theme already on.
    """
    from PySide6.QtWidgets import QApplication

    from crystalline.ui import theme

    palette = theme.active_palette(QApplication.instance())

    lamp = getattr(window, "_appearance_lamp", None)
    if lamp is not None:
        lamp.setPixmap(theme.monochrome_icon("lamp.svg", palette.text).pixmap(18, 18))
        lamp.setToolTip("Appearance — dark or light")

    switch = getattr(window, "_appearance_switch", None)
    if switch is not None:
        blocked = switch.blockSignals(True)
        switch.setChecked(palette is theme.LIGHT)
        switch.blockSignals(blocked)
        switch.setToolTip("On: the light theme.  Off: the dark one.")


# ── View ──────────────────────────────────────────────────────────────────
def sync_panel_actions(window) -> None:
    """Tick each View ▸ Panels entry according to whether its panel is showing.

    ``isHidden`` rather than ``isVisible``: a tabbed panel whose tab is not the
    selected one is not visible, but it has not been put away and its entry must
    stay ticked.
    """
    for title, dock in window._panel_docks():
        action = window._panel_actions.get(title)
        if action is not None:
            action.setChecked(not dock.isHidden())
            # A panel the open file has nothing to put in — the modes of a
            # geometry — is greyed rather than offered empty.
            action.setEnabled(window._panel_available(title))


def _build_view_menu(window) -> None:
    """A 'View' menu: show the display panel and align the view to an axis."""
    view_menu = window.menuBar().addMenu("&View")

    # Appearance. "System" follows the desktop; the other two override it, which
    # a 3D viewer wants — a dark desktop and a light figure is a normal pairing.
    from crystalline.ui import theme

    appearance = view_menu.addMenu("Appearance")
    window._appearance_group = QActionGroup(window)
    window._appearance_group.setExclusive(True)
    window._appearance_actions = {}
    current = theme.current_mode()
    for mode, label in (("system", "Match system"), ("light", "Light"), ("dark", "Dark")):
        action = QAction(label, window, checkable=True)
        action.setChecked(mode == current)
        action.triggered.connect(lambda _c=False, m=mode: window._set_appearance(m))
        window._appearance_group.addAction(action)
        appearance.addAction(action)
        window._appearance_actions[mode] = action
    view_menu.addSeparator()

    display_action = QAction("Display settings", window)
    display_action.triggered.connect(window._show_display_panel)
    view_menu.addAction(display_action)

    polyhedra = view_menu.addMenu("Polyhedra")
    for text, slot, tip in (
        ("Around Selected Atoms Only", window._polyhedra_around_selection,
         "Draw polyhedra only around the atoms selected now"),
        ("Add Selected Atoms", window._polyhedra_add_selection,
         "Draw polyhedra around the selected atoms as well"),
        ("Remove Selected Atoms", window._polyhedra_remove_selection,
         "Draw no polyhedra around the selected atoms"),
        ("Around All Atoms", window._polyhedra_around_all,
         "Draw polyhedra around every atom with enough neighbours"),
    ):
        action = QAction(text, window)
        action.setToolTip(tip)
        action.triggered.connect(slot)
        polyhedra.addAction(action)
    polyhedra.setToolTipsVisible(True)

    # The panels are put away and brought back from here, and only from here:
    # the docks are fixed in place and carry no × of their own, by design
    # (``MainWindow._dock``).
    #
    # Qt's own ``toggleViewAction`` would be the obvious thing to use, and was
    # used here, but a dock with ``NoDockWidgetFeatures`` is not closable and Qt
    # disables that action to match — so every entry in this submenu was greyed
    # out and no panel could be hidden at all. These are ordinary checkable
    # actions instead.
    panels_menu = view_menu.addMenu("Panels")
    window._panel_actions = {}
    for title, dock in window._panel_docks():
        action = QAction(title, window)
        action.setCheckable(True)
        action.setChecked(not dock.isHidden())
        action.triggered.connect(lambda checked, d=dock: d.setVisible(checked))
        panels_menu.addAction(action)
        window._panel_actions[title] = action
    # Docks are shown and hidden from elsewhere too — a new plot reveals the
    # Plots panel, Restore all brings everything back — so the ticks are brought
    # up to date when the menu opens. A dock's own ``visibilityChanged`` cannot
    # do it: for the tabbed panels on the left it fires whenever another tab is
    # selected, which would untick a panel that is still perfectly well there.
    panels_menu.aboutToShow.connect(lambda: sync_panel_actions(window))
    panels_menu.addSeparator()
    restore_all = QAction("Restore all panels", window)
    restore_all.triggered.connect(window._restore_all_panels)
    panels_menu.addAction(restore_all)

    # Between open files. The platform's own keys for "next document":
    # Ctrl+Tab on Windows and Linux, ⌘⇧] / ⌘⇧[ on macOS — and there ⌃Tab too,
    # as in Safari, Finder and Terminal (see tab_shortcuts).
    view_menu.addSeparator()
    next_tab = QAction("Next tab", window)
    next_tab.setShortcuts(tab_shortcuts(QKeySequence.NextChild))
    next_tab.triggered.connect(window._next_tab)
    view_menu.addAction(next_tab)
    previous_tab = QAction("Previous tab", window)
    previous_tab.setShortcuts(tab_shortcuts(QKeySequence.PreviousChild))
    previous_tab.triggered.connect(window._previous_tab)
    view_menu.addAction(previous_tab)

    view_menu.addSeparator()
    for label, axis in (("Along a axis", 0), ("Along b axis", 1), ("Along c axis", 2)):
        action = QAction(label, window)
        action.triggered.connect(
            lambda _checked=False, a=axis: window.viewport.align_view_along(a)
        )
        view_menu.addAction(action)
        window._axis_actions.append(action)
    # Down the reciprocal axes, as in VESTA: a* is normal to b and c, so the bc
    # face is seen square-on however far a leans from it.
    for label, axis in (("Along a*", 0), ("Along b*", 1), ("Along c*", 2)):
        action = QAction(label, window)
        action.triggered.connect(
            lambda _checked=False, a=axis: window.viewport.align_view_along(a, reciprocal=True)
        )
        view_menu.addAction(action)
        window._axis_actions.append(action)


# ── Plot ──────────────────────────────────────────────────────────────────
def _build_plot_menu(window) -> None:
    """A 'Plot' menu routing CRYSTAL results through CRYSTALClear.plot.

    Output-file plots (IR/Raman/elastic/EOS) read the loaded ``.out``
    directly; data-file plots (bands/DOS/XRD) open a file dialog. Related
    entries (the elastic surfaces) go into a submenu. The whole menu is
    disabled if CRYSTALClear is missing.
    """
    from crystalline.crystalio import available_plots, crystalclear_available

    plot_menu = window.menuBar().addMenu("&Plot")
    window._plot_kinds = available_plots()
    window._plot_actions: dict = {}
    submenus: dict = {}
    for kind in window._plot_kinds:
        target = plot_menu
        if kind.group:
            target = submenus.get(kind.group)
            if target is None:
                target = plot_menu.addMenu(kind.group)
                submenus[kind.group] = target
        action = QAction(kind.label, window)
        action.triggered.connect(lambda _checked=False, k=kind: window._open_plot(k))
        target.addAction(action)
        window._plot_actions[kind.key] = action
    # Everything the vibrational spectra of the loaded output can offer —
    # Raman polarisations and anharmonic levels included — behind one entry,
    # because there are far too many curves for one action each.
    plot_menu.addSeparator()
    # The one-electron properties the same way: bands, DOS and the two side by
    # side, with their options and a choice of energy reference, behind one
    # entry rather than two that could only draw the defaults.
    window._electronic_action = QAction("Electronic bands & DOS…", window)
    window._electronic_action.triggered.connect(window._open_electronic)
    plot_menu.addAction(window._electronic_action)
    # And the phonon counterpart, from the files a dispersion run writes.
    window._phonon_bands_action = QAction("Phonon bands & DOS…", window)
    window._phonon_bands_action.triggered.connect(window._open_phonon_bands)
    plot_menu.addAction(window._phonon_bands_action)
    window._spectra_action = QAction("Vibrational spectra…", window)
    window._spectra_action.triggered.connect(window._open_spectra)
    plot_menu.addAction(window._spectra_action)
    # Likewise for the VCI wavefunctions: a run holds one state per
    # configuration, so which states and how much mixing to keep are choices
    # only the user can make (see crystalline.crystalio.vci).
    window._vci_action = QAction("VCI states…", window)
    window._vci_action.triggered.connect(window._open_vci)
    plot_menu.addAction(window._vci_action)
    # And for the anharmonic scan, where what goes on top of the potential —
    # wavefunctions, densities, how tall — is the choice, and the coefficients
    # come from a second file (see crystalline.crystalio.anscan).
    window._anscan_action = QAction("Anharmonic scan…", window)
    window._anscan_action.triggered.connect(window._open_anscan)
    plot_menu.addAction(window._anscan_action)
    # And for the PES an ANHAPES run differentiates: a quartic surface over
    # every mode it was given, of which the figure is always a one- or two-mode
    # cut (see crystalline.crystalio.pes).
    window._pes_action = QAction("Anharmonic PES…", window)
    window._pes_action.triggered.connect(window._open_pes)
    plot_menu.addAction(window._pes_action)
    # And for a LOCMODES run's characterisation of its normal modes: hundreds
    # of modes, a bar each, so which of them is the choice — and, along a
    # series of runs, which runs and what each stands for (see
    # crystalline.crystalio.cnm), drawn by CRYSTALClear 0.2.18.
    window._cnm_action = QAction("Characterisation of normal modes…", window)
    window._cnm_action.setToolTip(
        "How much of each normal mode is each internal coordinate's local "
        "mode, from a LOCMODES run"
    )
    window._cnm_action.triggered.connect(window._open_cnm)
    plot_menu.addAction(window._cnm_action)
    window._cnm_series_action = QAction("A normal mode along a series…", window)
    window._cnm_series_action.setToolTip(
        "The characterisation of one normal mode followed along LOCMODES "
        "runs at increasing pressure, say"
    )
    window._cnm_series_action.triggered.connect(window._open_cnm_series)
    plot_menu.addAction(window._cnm_series_action)
    # Crystalline orbitals are not a matplotlib figure at all — they are drawn in
    # the 3D view over the structure — but this is where someone looks for "plot
    # something the run computed", so the entry belongs here.
    plot_menu.addSeparator()
    window._orbitals_action = QAction("Crystalline orbitals…", window)
    window._orbitals_action.setToolTip(
        "Draw a crystalline orbital from a PROPERTIES run with ORBITALS, "
        "as an isosurface over the structure"
    )
    window._orbitals_action.triggered.connect(window._open_orbitals)
    plot_menu.addAction(window._orbitals_action)

    window._clear_orbital_action = QAction("Clear orbital", window)
    window._clear_orbital_action.triggered.connect(window._clear_orbital)
    plot_menu.addAction(window._clear_orbital_action)

    window._density_action = QAction("Electron density & potential…", window)
    window._density_action.setToolTip(
        "Draw a charge density, a spin density or an electrostatic potential "
        "from a PROPERTIES run with ECH3 or POT3"
    )
    # Nothing is open yet, so there is no folder to look for grids in; the
    # window enables it as soon as a tab holds a file.
    window._density_action.setEnabled(False)
    window._density_action.triggered.connect(window._open_density)
    plot_menu.addAction(window._density_action)

    window._clear_density_action = QAction("Clear field", window)
    # Nothing is drawn yet; the window re-enables it when a field goes on.
    window._clear_density_action.setEnabled(False)
    window._clear_density_action.triggered.connect(window._clear_density)
    plot_menu.addAction(window._clear_density_action)

    # Typography applies to every figure, not to one kind, so it sits on its own
    # at the foot of the menu rather than inside any of the plot entries.
    plot_menu.addSeparator()
    window._font_action = QAction("Plot font…", window)
    window._font_action.triggered.connect(window._open_plot_font)
    plot_menu.addAction(window._font_action)

    if not crystalclear_available():
        plot_menu.setEnabled(False)
        plot_menu.setTitle("&Plot (CRYSTALClear not installed)")
    window._update_plot_actions()
    window._update_orbital_actions()


def _fill_recent_menu(window, menu) -> None:
    """The recent files, newest first, then a way to forget them."""
    import os

    from crystalline.ui import preferences

    menu.clear()
    paths = preferences.recent_files()
    for path in paths:
        action = menu.addAction(os.path.basename(path))
        action.setToolTip(path)
        action.setStatusTip(path)
        action.triggered.connect(lambda _checked=False, p=path: window._load_paths([p]))
    if not paths:
        menu.addAction("No recent files").setEnabled(False)
        return
    menu.addSeparator()
    menu.addAction("Clear menu").triggered.connect(window._forget_recent_files)


# ── Help ──────────────────────────────────────────────────────────────────
def _build_help_menu(window) -> None:
    help_menu = window.menuBar().addMenu("&Help")
    about_action = QAction("About CRYSTALLine", window)
    about_action.triggered.connect(window._show_about)
    help_menu.addAction(about_action)

    from crystalline.ui import preferences

    help_menu.addSeparator()
    check_action = QAction("Check for Updates…", window)
    check_action.triggered.connect(window._check_for_updates_now)
    help_menu.addAction(check_action)
    window._auto_update_action = QAction("Check for Updates Automatically", window)
    window._auto_update_action.setCheckable(True)
    window._auto_update_action.setChecked(preferences.check_for_updates())
    window._auto_update_action.setToolTip(
        "Ask PyPI once a day, at start-up, whether a newer CRYSTALLine is out.")
    window._auto_update_action.toggled.connect(preferences.set_check_for_updates)
    help_menu.addAction(window._auto_update_action)

    from crystalline import shortcut

    help_menu.addSeparator()
    shortcut_action = QAction(shortcut.menu_label() + "…", window)
    shortcut_action.setToolTip("So CRYSTALLine can be started without a terminal")
    shortcut_action.triggered.connect(window._add_shortcut)
    help_menu.addAction(shortcut_action)
    help_menu.setToolTipsVisible(True)


def show_about(parent) -> None:
    """Help ▸ About: see :class:`~crystalline.ui.panels.about_dialog.AboutDialog`."""
    from crystalline.ui.panels.about_dialog import AboutDialog

    AboutDialog(parent).exec()


# ── toolbars ──────────────────────────────────────────────────────────────
def _build_toolbars(window) -> None:
    """One toolbar: history at the left, the view controls centred, theme at the right.

    One rather than two, and fixed in place. Two toolbars could be dragged apart
    or stacked, and neither arrangement is better than the one they are given —
    the row is a designed thing, not a set of loose pieces. Fixing it is also
    what lets the middle group be *centred*: a stretch either side only balances
    if nothing can be moved between them.
    """
    view_toolbar = QToolBar("Tools", window)
    view_toolbar.setMovable(False)
    view_toolbar.setFloatable(False)
    view_toolbar.setContextMenuPolicy(Qt.PreventContextMenu)  # no hiding it either

    view_toolbar.addAction(window._undo_action)
    view_toolbar.addAction(window._redo_action)

    # Everything between the two stretches sits in the middle of the window.
    view_toolbar.addWidget(_toolbar_stretch())

    caption = QLabel("VIEW")
    caption.setContentsMargins(6, 0, 6, 0)
    view_toolbar.addWidget(caption)
    # Colour the a/b/c chips to match the lattice gizmo (a=red, b=green,
    # c=blue), so the button and the on-screen axis arrow read as the same.
    window._axis_buttons: list = []
    window._rotate_buttons: list = []
    for label, axis in (("a", 0), ("b", 1), ("c", 2)):
        button = QToolButton(window)
        # An icon, not text — the zone's chips have to be icons (k with a
        # subscript cannot be written as a string), and the two toolbars must
        # not size their chips differently.
        button.setIcon(axis_icon(label, "", "#ffffff", window.font()))
        button.setToolTip(f"Look down the {label} axis")
        style_chip(button, "axis", label)
        button.clicked.connect(lambda _checked=False, a=axis: window.viewport.align_view_along(a))
        view_toolbar.addWidget(button)
        window._axis_buttons.append(button)

    # The same three down a*, b*, c*, as VESTA has them: outlined in the axis
    # colour rather than filled, so they read as the a/b/c chips' reciprocal
    # partners and the row does not become six loud blocks.
    view_toolbar.addWidget(_toolbar_spacer(4))
    for label, axis, colour in (("a", 0, theme_axis_colour(0)),
                                ("b", 1, theme_axis_colour(1)),
                                ("c", 2, theme_axis_colour(2))):
        button = QToolButton(window)
        button.setIcon(axis_icon(f"{label}*", "", colour, window.font()))
        button.setToolTip(
            f"Look down {label}* — normal to the "
            f"{'bc' if axis == 0 else 'ca' if axis == 1 else 'ab'} plane, seen square-on"
        )
        style_chip(button, "axis-reciprocal", label)
        button.clicked.connect(
            lambda _checked=False, a=axis: window.viewport.align_view_along(a, reciprocal=True)
        )
        view_toolbar.addWidget(button)
        window._axis_buttons.append(button)

    # Back to the framed default. Not an axis — it undoes orbiting and zooming
    # rather than choosing a direction — so it is a quiet chip, not a coloured one.
    window._reset_view_button = QToolButton(window)
    window._reset_view_button.setToolTip("Fit the whole structure, from the default view")
    window._reset_view_button.setIcon(reset_view_icon())
    style_chip(window._reset_view_button, "ghost")
    window._reset_view_button.clicked.connect(
        lambda _checked=False: window.viewport.reset_view())
    view_toolbar.addWidget(window._reset_view_button)

    # Orbit the view by a step. Unlike a/b/c alignment these need no cell,
    # so they stay enabled for molecules too.
    view_toolbar.addWidget(_toolbar_spacer(10))
    rotate_caption = QLabel("ROTATE")
    rotate_caption.setContentsMargins(2, 0, 6, 0)
    view_toolbar.addWidget(rotate_caption)
    # The last two spin the structure in the screen plane (about the axis
    # perpendicular to the screen) rather than orbiting the camera around it.
    for glyph, tooltip, azimuth, elevation, roll in ROTATE_CHIPS:
        button = rotate_chip(window, glyph, tooltip)
        # The signs are fixed; how far each press turns is read from the step
        # box when it is pressed, so changing the step needs no rewiring.
        button.clicked.connect(
            lambda _checked=False, a=azimuth, e=elevation, r=roll:
            window.viewport.rotate_view(
                *camera_angles(a, e, r, window._rotate_step.value()))
        )
        view_toolbar.addWidget(button)
        window._rotate_buttons.append(button)

    window._rotate_step = rotate_step_box(window)
    view_toolbar.addWidget(window._rotate_step)

    # The cell being drawn, beside the view controls: it is a property of what is
    # on screen, and worth flipping without going to a menu.
    #
    # A switch, not a conv/prim pair. There are exactly two cells and each is the
    # negation of the other, so a pair spends two controls saying what one can —
    # and a checkable *button* has to carry a label spelling out what "on" means,
    # which is how it grows into a slab. A switch says on and off by its shape,
    # so the caption can be a noun.
    view_toolbar.addWidget(_toolbar_spacer(10))
    cell_caption = QLabel("CONV. CELL")
    cell_caption.setContentsMargins(2, 0, 7, 0)
    view_toolbar.addWidget(cell_caption)
    window._conventional_switch = ToggleSwitch(window)
    window._conventional_switch.setChecked(window._cell_view is CellView.CRYSTALLOGRAPHIC)
    window._conventional_switch.setToolTip(
        "On: the crystallographic (conventional) cell.\n"
        "Off: the primitive cell, as loaded — the one CRYSTAL works in."
    )
    window._conventional_switch.toggled.connect(
        lambda on: window._set_cell_view(
            CellView.CRYSTALLOGRAPHIC if on else CellView.PRIMITIVE
        )
    )
    view_toolbar.addWidget(window._conventional_switch)

    # How the view is lit and shaded, in one choice. It reads the settings
    # rather than remembering a pick, so it says Custom as soon as one of the
    # controls it sets is moved in the Display panel.
    from crystalline.viz.styles import CUSTOM, CUSTOM_LABEL, STYLES

    view_toolbar.addWidget(_toolbar_spacer(10))
    style_caption = QLabel("STYLE")
    style_caption.setContentsMargins(2, 0, 7, 0)
    view_toolbar.addWidget(style_caption)
    window._style_box = QComboBox(window)
    for key, label, _fields in STYLES:
        window._style_box.addItem(label, key)
    window._style_box.addItem(CUSTOM_LABEL, CUSTOM)
    window._style_box.setToolTip(
        "How the view is drawn: atom size, finish, lighting, shadows and silhouettes.\n"
        "Custom is the last set of these chosen by hand in the Display panel."
    )
    window._style_box.activated.connect(
        lambda index: window._choose_style(window._style_box.itemData(index)))
    view_toolbar.addWidget(window._style_box)

    # The second stretch: what follows is pinned to the right, away from the
    # controls that act on the structure. This one acts on the app. The same
    # switch as the cell one, so the toolbar has a single idea of what a
    # two-state control looks like; the lamp is what saves it from needing a word.
    view_toolbar.addWidget(_toolbar_stretch())

    # Hidden until a newer release is found (see crystalline.ui.updates).
    window._update_button = QToolButton(window)
    window._update_button.setProperty("chip", "update")
    window._update_button.clicked.connect(lambda _checked=False: window._open_update_dialog())
    window._update_button_action = view_toolbar.addWidget(window._update_button)
    window._update_button_action.setVisible(False)
    view_toolbar.addWidget(_toolbar_spacer(10))

    window._appearance_lamp = QLabel()
    window._appearance_lamp.setContentsMargins(0, 0, 6, 0)
    view_toolbar.addWidget(window._appearance_lamp)
    window._appearance_switch = ToggleSwitch(window)
    # On means the lights are on — the light theme. A lamp that lit up for the
    # dark theme would be backwards however it is explained.
    window._appearance_switch.toggled.connect(
        lambda on: window._set_appearance("light" if on else "dark")
    )
    view_toolbar.addWidget(window._appearance_switch)
    refresh_appearance_button(window)

    view_toolbar.addWidget(_toolbar_spacer(6))
    window.addToolBar(view_toolbar)
    window._update_view_actions()


def _toolbar_spacer(width: int) -> QWidget:
    spacer = QWidget()
    spacer.setFixedWidth(width)
    return spacer


def _toolbar_stretch() -> QWidget:
    """A spacer that eats the remaining width, pushing what follows to the right."""
    from PySide6.QtWidgets import QSizePolicy

    spacer = QWidget()
    spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
    return spacer


__all__ = [
    "build_menus",
    "refresh_appearance_button",
    "refresh_history_icons",
    "show_about",
]
