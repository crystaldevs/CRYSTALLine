# The 3D view

The structure is drawn with PyVista and VTK. The **Display** panel contains the
settings of the drawing, one section for each kind of object in the view. The
sections open folded; a click on a title unfolds it. Objects that can be hidden
have a switch at the right of their title, which works with the section folded.

```{image} spacefill-mof5.png
:alt: MOF-5 drawn space-filling, with shadows between the atoms
:width: 520px
:align: center
:class: only-light
```

```{image} spacefill-mof5-dark.png
:alt: MOF-5 drawn space-filling, with shadows between the atoms
:width: 520px
:align: center
:class: only-dark
```

Above: the crystallographic cell of MOF-5, 424 atoms, drawn with van der Waals
radii at size 1 and shadows at 1.

## Drawing options

- **Atoms**: size, as a fraction of the covalent or the van der Waals radius,
  opacity, element labels (size and colour) and a colour for each element. Labels follow the background, black or white, unless a colour
  is chosen.
- **Bonds**: radius, colour, and the tolerance used to decide which atoms are
  bonded; hydrogen bonds, drawn as dashed D–H···A interactions, with their own
  colour and width.
- **Unit cell**: colour and width of the cell edges.
- **Coordination polyhedra**: opacity, minimum coordination and edge width, in
  the style used by VESTA. A polyhedron is drawn round each centre with 4 to 8
  ligands; with **Complete coordination at cell boundary** on, every corner of
  one is a drawn atom. Twelve-coordinated sites, such as the A site of a
  perovskite, are left as spheres. **Around → Selection** draws polyhedra
  only around the atoms selected, and they stay when the selection changes;
  **All** draws them around every centre again. **View → Polyhedra** also adds
  the selected atoms to those chosen, or removes them.
- **Thermal ellipsoids** and **Phonon arrows**: available when the output
  provides them.
- **Measurements & symmetry**: the colours of the objects drawn by the
  Geometry and Point symmetry panels.
- **View**: background colour, projection (perspective or orthographic), the
  **a**/**b**/**c** axes and the **x**/**y**/**z** orientation marker, which can
  be shown together; and how the scene is rendered:
  - **Sphere detail**: Automatic, Low, Medium or High. Automatic draws the
    spheres as smooth as the number of atoms allows.
  - **Finish**: Matte, Satin or Glossy.
  - **Lighting**: Standard, Soft (even light) or Strong (most of it from the
    main light). The overall brightness is the same for all three.
  - **Light from**: the direction of the main light: above left, above, above
    right, left, front or right.
  - **Shadows**: ambient occlusion, from 0 (off) to 1. Atoms darken where they
    are close to their neighbours; the reach follows the size the atoms are
    drawn at.
  - **Silhouette**: lines along the edges of atoms and bonds, in pixels (0
    draws none), and their colour.

**Reset to defaults**, at the foot of the panel, restores every setting; the
background returns to that of the light or dark appearance of the program.

## Styles

The **STYLE** box in the toolbar sets the atom size, finish, lighting, light
direction, shadows and silhouette together:

| Style | Settings |
| --- | --- |
| **Standard** | the defaults |
| **Toon** | matte, lit from the front, with 1.5 px silhouettes and no shadows |
| **Glossy** | atoms at size 1.4, glossy, strong light from above left, light shadows |
| **Custom** | the values last set by hand in the Display panel |

Changing any of these settings in the Display panel switches the box to
**Custom**. A style leaves the radii, colours, bonds, background and projection
as they are.

```{image} styles-mof5.png
:alt: MOF-5 in the Standard, Toon and Glossy styles
:align: center
:class: only-light
```

```{image} styles-mof5-dark.png
:alt: MOF-5 in the Standard, Toon and Glossy styles
:align: center
:class: only-dark
```

Above: MOF-5 seen down a in orthographic projection, in the Standard, Toon and
Glossy styles: four Zn₄O clusters joined by terephthalate linkers.

Measurements made in the **Geometry** panel are drawn in the same view.

## Orientation

The **VIEW** group of the toolbar orients the structure along a lattice vector
and restores a view of the whole; the **ROTATE** group turns it by a fixed
step, which makes a given orientation reproducible.

Orthographic projection, selected in the Display panel, is appropriate for figures:
a direction parallel to an axis remains parallel to it.

## Large structures

Large cells remain interactive; the geometry is built once and updated in
place. The supercell below contains 8,100 atoms with coordination polyhedra
drawn.

![A 3x3x3 supercell with polyhedra, an elastic surface and the symmetry panel](screen3.png)

## Saving an image

**File → Export image…** writes the current view as PNG, JPEG, TIFF, SVG, PDF
or EPS, with a choice of resolution and a transparent background. The
Brillouin-zone window uses the same dialog.
