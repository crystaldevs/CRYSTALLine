"""Quick styles: the presets, how a set of settings is matched to one, and the
toolbar's Style box in a real window."""

from __future__ import annotations

from dataclasses import replace

import pytest

from crystalline.viz import styles
from crystalline.viz.render_settings import RenderSettings


def test_the_default_settings_are_the_standard_style():
    assert styles.style_of(RenderSettings()) == "standard"


@pytest.mark.parametrize("key", [key for key, _label, _fields in styles.STYLES])
def test_each_preset_is_recognised_once_applied(key):
    assert styles.style_of(styles.with_style(RenderSettings(), key)) == key


def test_the_presets_differ():
    fields = [tuple(sorted(f.items())) for _key, _label, f in styles.STYLES]
    assert len(set(fields)) == len(fields)


def test_a_style_leaves_what_is_drawn_alone():
    """Radii, colours, bonds, background, projection: not a style's."""
    mine = RenderSettings(atom_radii="vdw", show_bonds=False,
                          background_color="#123456", parallel_projection=True,
                          atom_colors=((8, "#ff0000"),))
    styled = styles.with_style(mine, "toon")
    for name in ("atom_radii", "show_bonds", "background_color",
                 "parallel_projection", "atom_colors"):
        assert getattr(styled, name) == getattr(mine, name)


def test_moving_any_style_control_off_a_preset_makes_it_custom():
    toon = styles.with_style(RenderSettings(), "toon")
    for change in ({"atom_scale": 0.8}, {"surface_finish": "glossy"}, {"lighting": "strong"},
                   {"light_direction": "left"}, {"shadows": 0.3},
                   {"silhouette_width": 1.0}, {"silhouette_color": "#ff0000"}):
        assert styles.style_of(replace(toon, **change)) == styles.CUSTOM, change


def test_a_change_outside_the_style_keeps_the_style():
    toon = styles.with_style(RenderSettings(), "toon")
    assert styles.style_of(replace(toon, atom_radii="vdw", show_cell=False)) == "toon"


def test_the_silhouette_colour_does_not_count_with_no_silhouettes():
    """Nothing shows it, so a picked colour alone must not make Standard custom."""
    assert styles.style_of(RenderSettings(silhouette_color="#ff0000")) == "standard"


def test_with_fields_restores_a_custom_set():
    custom = replace(RenderSettings(), lighting="strong", shadows=0.25)
    back = styles.with_fields(RenderSettings(show_cell=False),
                              styles.style_fields(custom))
    assert styles.style_fields(back) == styles.style_fields(custom)
    assert back.show_cell is False


# ── the Style box in the window ──────────────────────────────────────────
@pytest.fixture
def window(monkeypatch, tmp_path):
    from _window import close_window, make_window

    made = make_window(monkeypatch, tmp_path)
    yield made
    close_window(made)


def _choose(window, key):
    box = window._style_box
    index = box.findData(key)
    box.setCurrentIndex(index)
    box.activated.emit(index)


def test_choosing_a_style_reaches_the_panel_and_the_view(window):
    _choose(window, "toon")

    shown = window.viewport.renderer.settings
    assert styles.style_of(shown) == "toon"
    assert styles.style_of(window.display_panel.settings()) == "toon"
    assert window._style_box.currentData() == "toon"


def test_the_menu_holds_standard_toon_glossy_and_custom(window):
    box = window._style_box
    assert [box.itemText(i) for i in range(box.count())] == [
        "Standard", "Toon", "Glossy", "Custom"]


def test_toon_is_matte_with_thin_outlines_and_glossy_has_large_atoms():
    toon = styles.with_style(RenderSettings(), "toon")
    assert toon.surface_finish == "matte" and toon.silhouette_width == 1.5
    glossy = styles.with_style(RenderSettings(), "glossy")
    assert glossy.atom_scale == 1.4 and glossy.surface_finish == "glossy"
    # and back to Standard, the atoms are back to their default size
    assert styles.with_style(glossy, "standard").atom_scale == RenderSettings().atom_scale


def test_a_change_in_the_panel_switches_the_box_to_custom(window):
    _choose(window, "toon")
    panel = window.display_panel
    panel._shadows.setValue(0.15)
    panel._emit()

    assert window._style_box.currentData() == styles.CUSTOM
    assert window.viewport.renderer.settings.shadows == pytest.approx(0.15)


def test_custom_brings_back_what_was_set_by_hand(window):
    panel = window.display_panel
    panel._shadows.setValue(0.35)
    panel._emit()
    hand = styles.style_fields(window.viewport.renderer.settings)

    _choose(window, "glossy")
    assert window._style_box.currentData() == "glossy"
    _choose(window, styles.CUSTOM)

    assert styles.style_fields(window.viewport.renderer.settings) == hand
    assert window._style_box.currentData() == styles.CUSTOM


def test_reset_to_defaults_puts_the_box_back_on_standard(window):
    _choose(window, "toon")
    window.display_panel.reset()
    assert window._style_box.currentData() == "standard"
