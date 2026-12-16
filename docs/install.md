# Installation

CRYSTALLine is on [PyPI](https://pypi.org/project/CRYSTALLine/). It needs
**Python 3.11 or newer**.

## With the installer

One line installs it:

::::{tab-set}

:::{tab-item} macOS and Linux
:sync: unix
In a terminal:
```sh
curl -fsSL https://crystaldevs.github.io/CRYSTALLine/install.sh | sh
```
:::

:::{tab-item} Windows
:sync: windows
In PowerShell:
```powershell
irm https://crystaldevs.github.io/CRYSTALLine/install.ps1 | iex
```
:::

::::

The installer finds a Python 3.11 or newer, makes a virtual environment of its
own (`~/.crystalline` on macOS and Linux, `%LOCALAPPDATA%\CRYSTALLine` on
Windows), installs CRYSTALLine there, and adds it to the Applications folder
(macOS), the Start menu (Windows) or the applications menu (Linux). Nothing
else on the machine is changed. If there is no suitable Python, it says where
to get one: [python.org](https://www.python.org/downloads/) on macOS and
Windows, the distribution's `python3` and `python3-venv` packages on Linux.

Running the line again updates or repairs the installation. To remove it:

::::{tab-set}

:::{tab-item} macOS and Linux
:sync: unix
```sh
curl -fsSL https://crystaldevs.github.io/CRYSTALLine/install.sh | sh -s -- --uninstall
```
:::

:::{tab-item} Windows
:sync: windows
```powershell
$env:CRYSTALLINE_UNINSTALL = 1; irm https://crystaldevs.github.io/CRYSTALLine/install.ps1 | iex
```
:::

::::

## With pip

It should be installed in an environment of its own rather than in the system
Python. Either a conda environment or a virtual environment may be used; conda
also provides the Python version, whereas a virtual environment uses the
`python` already installed.

::::{tab-set}

:::{tab-item} conda
```sh
conda create --name crystal python=3.12
conda activate crystal
pip install CRYSTALLine
```
:::

:::{tab-item} venv
```sh
python -m venv ~/.venvs/crystal
source ~/.venvs/crystal/bin/activate    # Windows: ~\.venvs\crystal\Scripts\activate
pip install CRYSTALLine
```
:::

::::

Then start it:

```sh
crystalline
```

`crystalline --shortcut` adds it to the Applications folder, the Start menu or
the applications menu, so it can be started without a terminal;
`crystalline --remove-shortcut` takes that away. CRYSTALLine also offers this
once, the first time it starts.

Any version from 3.11 onwards may be used, including 3.14; releases are made
with 3.12.

## Updating

CRYSTALLine looks for a newer release when it starts, once a day at most. When
there is one, an **Update to …** button appears at the right of the toolbar. It
shows what is new in the release and, with **Update now**, installs it into the
environment CRYSTALLine is running in; **Restart** then starts the new version.
On Windows, where a program's files cannot be replaced while it runs, the
button is **Update and restart**: CRYSTALLine closes, a console window shows the
update being installed, and the new version starts. **Skip this version** stops
it being offered.

**Help → Check for Updates…** looks at once. **Help → Check for Updates
Automatically** turns the check at start-up off. The check asks
[PyPI](https://pypi.org/project/CRYSTALLine/) for the latest version and
GitHub for its release notes, and sends nothing else.

From the command line, in the same environment:

```sh
pip install --upgrade CRYSTALLine
```

## An example to open

If you have no CRYSTAL output to hand, take this one:
{download}`mgo-example.zip <examples/mgo-example.zip>` (29 kB): two small
calculations on magnesium oxide.

Unpack it and, in `properties/`, open `mgo.out`. The Info panel names the space
group, *Fm*-3*m* (No. 225). Then **Plot → Electronic bands & DOS**: the band
structure and the density of states are found beside the output.

In `phonons/`, open `mgo_222_disp.out`. This one was run with `DISPERSI`, so the
Phonons panel lists eight q points. Choose one away from Γ, pick a mode and
press **Play**: it is animated as a travelling wave, and **Tile** repeats the
cell over one wavelength.

## Optional components

The export of animations as MP4, MOV or WebM requires an encoder. GIF and
numbered frames do not.

```sh
pip install CRYSTALLine[video]
```

## Dependencies

These are installed automatically if not already present:

| Package | Why |
| --- | --- |
| PySide6-Essentials ≥ 6.5 | the Qt GUI (Essentials, not the huge metapackage) |
| pyvista ≥ 0.43, pyvistaqt ≥ 0.11.4, vtk ≥ 9.1 | the 3D viewport |
| numpy ≥ 1.23, scipy ≥ 1.9 | geometry, bonds, statistics |
| ase ≥ 3.23, pymatgen ≥ 2023.11.10, spglib ≥ 2.5 | structures, symmetry, Brillouin zones |
| CRYSTALClear ≥ 0.2.18 | reading CRYSTAL output and drawing the property plots |
| matplotlib ≥ 3.6, Pillow ≥ 9.0 | plots and images |

## Checking the installation

```sh
crystalline --check
```

reports the Python version, the dependencies and the versions installed,
whether Qt can open a window and whether a VTK render window can be created,
and states what is missing. It returns a non-zero exit status if an essential
component failed, so that it can be used in a script.

## Platform notes

**Linux.** The system libraries required by Qt and VTK (`libGL`,
`libxkbcommon`) are not always present. Under Wayland, VTK draws through
XWayland and the program requests Qt's `xcb` plugin; if `QT_QPA_PLATFORM` has
been set to `wayland`, it must be unset. Ubuntu 24.04 also requires:

```sh
sudo apt install libxcb-cursor0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 \
  libxcb-randr0 libxcb-render-util0 libxcb-shape0 libxcb-xinerama0 \
  libxcb-xkb1 libxkbcommon-x11-0
```

**macOS and Windows.** No additional components are required. On Windows the
`crystalline` command is a graphical entry point without a console; if it fails
silently, `python -m crystalline` shows the error.

[Troubleshooting](troubleshooting.md) describes what to do if the program does not start.

## Installation from source

```sh
git clone https://github.com/crystaldevs/CRYSTALLine.git
cd CRYSTALLine
pip install -e .
pytest            # the suite runs headless
```
