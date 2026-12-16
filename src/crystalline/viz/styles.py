"""Quick styles: named sets of the settings that decide how the 3D view is lit
and shaded.

A style covers how things are drawn: the size of the atoms, the surface finish,
the lighting and where it comes from, the shadows and the silhouettes. Which
radii the atoms are drawn with, the colours, bonds, the background and the
projection are left as they are.

The style of a set of settings is read off them (:func:`style_of`) rather than
remembered: whichever preset they match, or ``"custom"`` once any of those
controls is moved off it.
"""

from __future__ import annotations

import math
from dataclasses import replace

from crystalline.viz.render_settings import RenderSettings

#: The settings a style sets.
STYLE_FIELDS = (
    "atom_scale",
    "surface_finish",
    "lighting",
    "light_direction",
    "shadows",
    "silhouette_width",
    "silhouette_color",
)

_STANDARD = {name: getattr(RenderSettings(), name) for name in STYLE_FIELDS}

#: The presets, in menu order, as ``(key, label, settings)``.
STYLES = (
    ("standard", "Standard", _STANDARD),
    # Flat colour, lit from the front, with outlines and no shadows.
    ("toon", "Toon", {**_STANDARD, "surface_finish": "matte", "lighting": "soft",
                      "light_direction": "front", "silhouette_width": 1.5}),
    # Large atoms with bright highlights from one light above to the left, and
    # light shadows.
    ("glossy", "Glossy", {**_STANDARD, "atom_scale": 1.4, "surface_finish": "glossy",
                          "lighting": "strong", "light_direction": "above left",
                          "shadows": 0.4}),
)

#: Settings that match no preset.
CUSTOM = "custom"
CUSTOM_LABEL = "Custom"


def style_fields(settings: RenderSettings) -> dict:
    """The part of ``settings`` a style sets."""
    return {name: getattr(settings, name) for name in STYLE_FIELDS}


def _same(fields: dict, preset: dict) -> bool:
    for name in STYLE_FIELDS:
        if name == "silhouette_color" and preset["silhouette_width"] == 0:
            continue    # no silhouettes drawn, so their colour shows nowhere
        mine, theirs = fields[name], preset[name]
        if isinstance(theirs, float):
            if not math.isclose(float(mine), theirs, abs_tol=1e-6):
                return False
        elif mine != theirs:
            return False
    return True


def style_of(settings: RenderSettings) -> str:
    """The key of the preset ``settings`` match, or :data:`CUSTOM`."""
    fields = style_fields(settings)
    for key, _label, preset in STYLES:
        if _same(fields, preset):
            return key
    return CUSTOM


def with_style(settings: RenderSettings, key: str) -> RenderSettings:
    """``settings`` drawn in the preset ``key`` (unchanged for an unknown key)."""
    for name, _label, preset in STYLES:
        if name == key:
            return replace(settings, **preset)
    return settings


def with_fields(settings: RenderSettings, fields: dict) -> RenderSettings:
    """``settings`` with the style settings in ``fields`` (from :func:`style_fields`)."""
    return replace(settings, **{name: fields[name] for name in STYLE_FIELDS if name in fields})


__all__ = ["CUSTOM", "CUSTOM_LABEL", "STYLES", "STYLE_FIELDS", "style_fields", "style_of",
           "with_fields", "with_style"]
