"""Put CRYSTALLine where programs are started from: Applications, Start menu, app menu.

    crystalline --shortcut          make it, or make it again
    crystalline --remove-shortcut   take it away

What is made starts the CRYSTALLine of the environment this runs in, by the
path of that environment's Python, so it works without a terminal and without
activating anything:

- **macOS**: ``~/Applications/CRYSTALLine.app``, a small app bundle whose
  program is a shell script. Spotlight, Launchpad and the Dock find it there.
  What the program prints goes to ``~/Library/Logs/CRYSTALLine.log``.
- **Windows**: ``CRYSTALLine.lnk`` in the Start menu, starting ``pythonw``, so
  no console window opens. Made by PowerShell, which every Windows has.
- **Linux**: ``~/.local/share/applications/crystalline.desktop``, the place
  desktop menus look in, with an icon beside it.

The icons are drawn from the logo the package ships, when the shortcut is made.

Something already there under the same name is replaced only if this made it
(it carries a mark saying so), so a launcher made by hand is left alone.
"""

from __future__ import annotations

import os
import plistlib
import shlex
import struct
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

NAME = "CRYSTALLine"
BUNDLE_ID = "org.crystal.crystalline"
#: The mark a launcher made here carries: an Info.plist key and value on
#: macOS, a desktop-file key on Linux. The value matters: launchers made by
#: other tools use the same key.
MARK = "CRYSTALLineGeneratedBy"
MARK_VALUE = "crystalline --shortcut"
DESKTOP_MARK = "X-CRYSTALLine-Generated"


class NotOurs(Exception):
    """Something not made by CRYSTALLine is where the shortcut goes."""


def _system(platform: Optional[str]) -> str:
    platform = platform or sys.platform
    if platform.startswith("win"):
        return "windows"
    if platform == "darwin":
        return "macos"
    return "linux"


def _home(home) -> Path:
    return Path(home) if home is not None else Path.home()


def location(platform: Optional[str] = None, home=None) -> Path:
    """Where the shortcut goes on this system.

    ``home`` stands in for the user's home folder, for a test; then the
    folders are found under it, whatever ``APPDATA`` or ``XDG_DATA_HOME`` say.
    """
    system = _system(platform)
    given = home is not None
    home = _home(home)
    if system == "macos":
        return home / "Applications" / f"{NAME}.app"
    if system == "windows":
        roaming = home / "AppData" / "Roaming"
        if not given and os.environ.get("APPDATA"):
            roaming = Path(os.environ["APPDATA"])
        return roaming / "Microsoft" / "Windows" / "Start Menu" / "Programs" / f"{NAME}.lnk"
    data = home / ".local" / "share"
    if not given and os.environ.get("XDG_DATA_HOME"):
        data = Path(os.environ["XDG_DATA_HOME"])
    return data / "applications" / "crystalline.desktop"


def exists(platform: Optional[str] = None, home=None) -> bool:
    return location(platform, home).exists()


def _python(windowed: bool) -> str:
    """This environment's Python: its own path, not where a link points."""
    from crystalline.update_helper import interpreter

    return interpreter(windowed=windowed)


# ── icons ───────────────────────────────────────────────────────────────────
def _png(size: int) -> bytes:
    """The logo, centred on a transparent square of ``size`` pixels, as PNG."""
    from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QRectF, Qt
    from PySide6.QtGui import QImage, QPainter
    from PySide6.QtSvg import QSvgRenderer
    from PySide6.QtWidgets import QApplication

    from crystalline.resources import logo_path

    if QApplication.instance() is None:
        # Run from the command line, there is none. A full QApplication, not
        # a QGuiApplication: a process can have only one, and should a window
        # come later in it, it needs the full one.
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        _png.app = QApplication([])   # kept: drawing needs one alive
    renderer = QSvgRenderer(logo_path())
    image = QImage(size, size, QImage.Format_ARGB32)
    image.fill(Qt.transparent)
    view = renderer.defaultSize()
    margin = size * 0.06
    room = size - 2 * margin
    scale = min(room / view.width(), room / view.height())
    w, h = view.width() * scale, view.height() * scale
    painter = QPainter(image)
    painter.setRenderHint(QPainter.Antialiasing)
    renderer.render(painter, QRectF((size - w) / 2, (size - h) / 2, w, h))
    painter.end()
    data = QByteArray()
    buffer = QBuffer(data)
    buffer.open(QIODevice.WriteOnly)
    image.save(buffer, "PNG")
    return bytes(data)


def icns(sizes=((b"ic07", 128), (b"ic08", 256), (b"ic09", 512), (b"ic10", 1024))) -> bytes:
    """An Apple icon file holding the logo as PNGs."""
    body = b"".join(kind + struct.pack(">I", 8 + len(png)) + png
                    for kind, png in ((kind, _png(size)) for kind, size in sizes))
    return b"icns" + struct.pack(">I", 8 + len(body)) + body


def ico(sizes=(16, 32, 48, 256)) -> bytes:
    """A Windows icon file holding the logo as PNGs."""
    images = [_png(size) for size in sizes]
    offset = 6 + 16 * len(images)
    header = struct.pack("<HHH", 0, 1, len(images))
    entries = b""
    for size, png in zip(sizes, images):
        side = 0 if size >= 256 else size   # 0 stands for 256
        entries += struct.pack("<BBBBHHII", side, side, 0, 0, 1, 32, len(png), offset)
        offset += len(png)
    return header + entries + b"".join(images)


# ── making it ───────────────────────────────────────────────────────────────
def _launcher_script(python: str) -> str:
    quoted = shlex.quote(python)
    return f"""#!/bin/bash
# Made by `crystalline --shortcut`. Run that again, rather than editing this,
# if the environment moves.
PYTHON={quoted}

if [ ! -x "$PYTHON" ]; then
    osascript -e 'display alert "CRYSTALLine cannot start" message "The Python environment it was installed in has moved or been removed. Install CRYSTALLine again." as critical'
    exit 1
fi

# A program started from Finder has nowhere to print to: keep a log, or a
# failure at start-up says nothing at all.
LOG="$HOME/Library/Logs/CRYSTALLine.log"
mkdir -p "$(dirname "$LOG")"
exec "$PYTHON" -m crystalline "$@" >>"$LOG" 2>&1
"""


def _is_ours_macos(bundle: Path) -> bool:
    try:
        with open(bundle / "Contents" / "Info.plist", "rb") as handle:
            return plistlib.load(handle).get(MARK) == MARK_VALUE
    except Exception:  # noqa: BLE001 - unreadable: not something we made
        return False


def _is_ours_linux(desktop: Path) -> bool:
    try:
        return f"{DESKTOP_MARK}=true" in desktop.read_text(encoding="utf-8")
    except OSError:
        return False


def _make_macos(target: Path, python: str) -> None:
    import shutil

    from crystalline import __version__

    if target.exists():
        if not _is_ours_macos(target):
            raise NotOurs(f"{target} was not made by CRYSTALLine; it is left as it is.")
        shutil.rmtree(target)
    contents = target / "Contents"
    (contents / "MacOS").mkdir(parents=True)
    (contents / "Resources").mkdir()
    info = {
        "CFBundleName": NAME,
        "CFBundleDisplayName": NAME,
        "CFBundleExecutable": NAME,
        "CFBundleIconFile": NAME,
        "CFBundleIdentifier": BUNDLE_ID,
        "CFBundleInfoDictionaryVersion": "6.0",
        "CFBundlePackageType": "APPL",
        "CFBundleShortVersionString": __version__,
        "CFBundleVersion": __version__,
        "NSHighResolutionCapable": True,
        MARK: MARK_VALUE,
    }
    with open(contents / "Info.plist", "wb") as handle:
        plistlib.dump(info, handle)
    program = contents / "MacOS" / NAME
    program.write_text(_launcher_script(python), encoding="utf-8")
    program.chmod(0o755)
    (contents / "Resources" / f"{NAME}.icns").write_bytes(icns())
    # Finder caches what a bundle looks like; touching it says it has changed.
    os.utime(target, None)


def _make_linux(target: Path, python: str) -> None:
    if target.exists() and not _is_ours_linux(target):
        raise NotOurs(f"{target} was not made by CRYSTALLine; it is left as it is.")
    icon = target.parent.parent / "icons" / "hicolor" / "256x256" / "apps" / "crystalline.png"
    icon.parent.mkdir(parents=True, exist_ok=True)
    icon.write_bytes(_png(256))
    target.parent.mkdir(parents=True, exist_ok=True)
    command = " ".join(_desktop_quote(part) for part in (python, "-m", "crystalline"))
    target.write_text(
        "[Desktop Entry]\n"
        "Type=Application\n"
        f"Name={NAME}\n"
        "Comment=Structures, vibrations and properties from CRYSTAL\n"
        f"Exec={command} %f\n"
        f"Icon={icon}\n"
        "Terminal=false\n"
        "Categories=Science;Education;Chemistry;Physics;\n"
        f"{DESKTOP_MARK}=true\n",
        encoding="utf-8",
    )
    target.chmod(0o755)


def _desktop_quote(text: str) -> str:
    """A word of a desktop file's Exec line, quoted as the specification asks."""
    if not any(c in text for c in ' \t\n"\'\\><~|&;$*?#()`'):
        return text
    escaped = text.replace("\\", "\\\\").replace('"', '\\"').replace("`", "\\`").replace("$", "\\$")
    return f'"{escaped}"'


def _powershell_quote(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"


def _make_windows(target: Path, python: str) -> None:
    icon = Path(sys.prefix) / f"{NAME}.ico"
    icon.write_bytes(ico())
    target.parent.mkdir(parents=True, exist_ok=True)
    script = (
        "$shell = New-Object -ComObject WScript.Shell; "
        f"$link = $shell.CreateShortcut({_powershell_quote(str(target))}); "
        f"$link.TargetPath = {_powershell_quote(python)}; "
        "$link.Arguments = '-m crystalline'; "
        f"$link.WorkingDirectory = {_powershell_quote(str(Path.home()))}; "
        f"$link.IconLocation = {_powershell_quote(str(icon))}; "
        f"$link.Description = {_powershell_quote(NAME)}; "
        "$link.Save()"
    )
    subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
                   check=True, capture_output=True, text=True)


def create(platform: Optional[str] = None, home=None, python: Optional[str] = None) -> Path:
    """Make the shortcut for this environment's CRYSTALLine; where it is.

    Raises :class:`NotOurs` if something not made here is in the way.
    """
    system = _system(platform)
    target = location(platform, home)
    if system == "macos":
        _make_macos(target, python or _python(windowed=False))
    elif system == "windows":
        _make_windows(target, python or _python(windowed=True))
    else:
        _make_linux(target, python or _python(windowed=False))
    return target


def remove(platform: Optional[str] = None, home=None) -> List[Path]:
    """Take away the shortcut, if this made it; what was removed."""
    import shutil

    system = _system(platform)
    target = location(platform, home)
    removed = []
    if system == "macos":
        if target.exists() and _is_ours_macos(target):
            shutil.rmtree(target)
            removed.append(target)
    elif system == "windows":
        if target.exists():
            target.unlink()
            removed.append(target)
    else:
        if target.exists() and _is_ours_linux(target):
            target.unlink()
            removed.append(target)
            icon = target.parent.parent / "icons" / "hicolor" / "256x256" / "apps" / "crystalline.png"
            if icon.exists():
                icon.unlink()
                removed.append(icon)
    return removed


def menu_label(platform: Optional[str] = None) -> str:
    """What adding the shortcut is called on this system, for a menu."""
    return {"macos": "Add to Applications Folder", "windows": "Add to Start Menu",
            "linux": "Add to Applications Menu"}[_system(platform)]


def main(argv) -> int:
    """``crystalline --shortcut`` and ``--remove-shortcut``."""
    if "--remove-shortcut" in argv:
        removed = remove()
        for path in removed:
            print(f"Removed {path}")
        if not removed:
            print("There was no CRYSTALLine shortcut to remove.")
        return 0
    try:
        target = create()
    except NotOurs as exc:
        print(exc, file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 - say what went wrong, in words
        print(f"The shortcut could not be made: {exc}", file=sys.stderr)
        return 1
    print(f"CRYSTALLine can now be started from {target}")
    return 0


__all__ = ["NotOurs", "create", "exists", "ico", "icns", "location", "main", "menu_label",
           "remove"]
