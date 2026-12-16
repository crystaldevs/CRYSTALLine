#!/bin/sh
# Install CRYSTALLine on macOS or Linux:
#
#     curl -fsSL https://crystaldevs.github.io/CRYSTALLine/install.sh | sh
#
# It finds a Python 3.11 or newer, makes a virtual environment of its own in
# ~/.crystalline, installs CRYSTALLine there with pip, and adds it to the
# Applications folder (macOS) or the applications menu (Linux). Nothing else on
# the machine is changed. Run it again to update or repair the installation.
#
# To remove it, with the shortcut:
#
#     curl -fsSL https://crystaldevs.github.io/CRYSTALLine/install.sh | sh -s -- --uninstall
#
# CRYSTALLINE_HOME sets another folder; CRYSTALLINE_PACKAGE installs something
# other than the latest release (a version, "CRYSTALLine==0.3.1", or a wheel).

set -eu

DIR="${CRYSTALLINE_HOME:-$HOME/.crystalline}"
PACKAGE="${CRYSTALLINE_PACKAGE:-CRYSTALLine}"
VENV="$DIR/env"
MARKER="$DIR/.made-by-crystalline-install"

say() { printf '%s\n' "$*"; }
fail() {
    printf '\nCRYSTALLine was not installed.\n%s\n' "$*" >&2
    exit 1
}

# ── removing ──────────────────────────────────────────────────────────────
if [ "${1:-}" = "--uninstall" ]; then
    if [ ! -f "$MARKER" ]; then
        say "There is no CRYSTALLine installed by this script in $DIR."
        exit 0
    fi
    if [ -x "$VENV/bin/python" ]; then
        "$VENV/bin/python" -m crystalline --remove-shortcut || true
    fi
    rm -rf "$DIR"
    say "CRYSTALLine has been removed from $DIR."
    exit 0
fi

# ── a Python to make the environment with ─────────────────────────────────
good_enough() {
    "$1" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' >/dev/null 2>&1
}

PYTHON=""
for candidate in python3.14 python3.13 python3.12 python3.11 python3 python \
    /Library/Frameworks/Python.framework/Versions/3.14/bin/python3 \
    /Library/Frameworks/Python.framework/Versions/3.13/bin/python3 \
    /Library/Frameworks/Python.framework/Versions/3.12/bin/python3 \
    /Library/Frameworks/Python.framework/Versions/3.11/bin/python3; do
    if command -v "$candidate" >/dev/null 2>&1 && good_enough "$candidate"; then
        PYTHON="$(command -v "$candidate")"
        break
    fi
done

if [ -z "$PYTHON" ]; then
    case "$(uname -s)" in
        Darwin)
            fail "It needs Python 3.11 or newer, and this Mac has none.
Install Python 3.12 from https://www.python.org/downloads/macos/ (the
\"macOS 64-bit universal2 installer\"), then run this line again." ;;
        *)
            fail "It needs Python 3.11 or newer, and none was found.
Install one with your distribution's packages, for example on Ubuntu 24.04
or Debian 12:
    sudo apt install python3 python3-venv
then run this line again." ;;
    esac
fi
say "Using $PYTHON ($("$PYTHON" -c 'import platform; print(platform.python_version())'))"

# ── the environment ───────────────────────────────────────────────────────
if [ -d "$DIR" ] && [ ! -f "$MARKER" ] && [ -n "$(ls -A "$DIR" 2>/dev/null)" ]; then
    fail "$DIR already exists and was not made by this script; it is left alone.
Set CRYSTALLINE_HOME to install somewhere else."
fi

if [ ! -x "$VENV/bin/python" ] || ! good_enough "$VENV/bin/python"; then
    rm -rf "$VENV"
    mkdir -p "$DIR"
    touch "$MARKER"
    say "Making the environment in $VENV"
    if ! output="$("$PYTHON" -m venv "$VENV" 2>&1)"; then
        rm -rf "$VENV"
        version="$("$PYTHON" -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')"
        case "$output" in
            *ensurepip*|*venv*)
                fail "Python's venv module is missing. On Debian and Ubuntu it is a package
of its own:
    sudo apt install python$version-venv
then run this line again." ;;
            *)
                fail "$output" ;;
        esac
    fi
fi

# ── CRYSTALLine ───────────────────────────────────────────────────────────
say "Installing CRYSTALLine (the first time, about 500 MB is downloaded)"
"$VENV/bin/python" -m pip install --quiet --upgrade pip
"$VENV/bin/python" -m pip install --upgrade --disable-pip-version-check "$PACKAGE" \
    || fail "pip could not install $PACKAGE; what it printed is above."

VERSION="$("$VENV/bin/python" -c 'import crystalline; print(crystalline.__version__)')" \
    || fail "CRYSTALLine was installed but cannot be imported; what Python printed is above."

# ── the system libraries Qt and VTK load (Linux) ──────────────────────────
# pip brings Qt and VTK, but not the system libraries they open (libEGL,
# libGL, libxkbcommon, the xcb ones), which a desktop usually has and a
# minimal or server installation may not. Without them the program cannot
# start, so the installation is not finished.
if [ "$(uname -s)" = Linux ] && ! qt_error="$("$VENV/bin/python" -c '
from PySide6 import QtGui, QtWidgets
import vtkmodules.vtkRenderingOpenGL2' 2>&1)"; then
    missing="$(printf '%s\n' "$qt_error" | sed -n 's/.*[^A-Za-z0-9_.+-]\(lib[A-Za-z0-9_.+-]*\.so[0-9.]*\): cannot open shared object file.*/\1/p' | head -n 1)"
    printf '\nCRYSTALLine is installed, but it cannot start yet: ' >&2
    if [ -n "$missing" ]; then
        printf 'the system library %s is missing.\n' "$missing" >&2
    else
        printf 'Qt or VTK could not be loaded:\n%s\n' "$qt_error" >&2
    fi
    if command -v apt-get >/dev/null 2>&1; then
        cat >&2 <<'APT'
On Ubuntu and Debian, this installs every library Qt and VTK need:
    sudo apt install libegl1 libgl1 libopengl0 libfontconfig1 libdbus-1-3 libxkbcommon0 libxkbcommon-x11-0 libx11-xcb1 libxrender1 libxcb-cursor0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-randr0 libxcb-render-util0 libxcb-shape0 libxcb-xinerama0 libxcb-xkb1
then run this line again.
APT
    else
        printf 'Install the package that provides it with your distribution'"'"'s package manager,\nthen run this line again.\n' >&2
    fi
    exit 1
fi

# ── somewhere to start it from ────────────────────────────────────────────
if "$VENV/bin/python" -m crystalline --shortcut; then
    case "$(uname -s)" in
        Darwin) WHERE="Launchpad, Spotlight or ~/Applications; drag it to the Dock to keep it there" ;;
        *) WHERE="your applications menu" ;;
    esac
else
    WHERE="the command below"
fi

say ""
say "CRYSTALLine $VERSION is installed. Start it from $WHERE,"
say "or from a terminal with:"
say "    $VENV/bin/crystalline"
