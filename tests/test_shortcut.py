"""The shortcut that starts CRYSTALLine without a terminal, on each system."""

import plistlib
import struct
import subprocess
import sys

import pytest

pytest.importorskip("PySide6")

from crystalline import shortcut  # noqa: E402


def test_each_system_has_its_place(tmp_path):
    assert shortcut.location("darwin", tmp_path) == tmp_path / "Applications" / "CRYSTALLine.app"
    assert shortcut.location("win32", tmp_path).name == "CRYSTALLine.lnk"
    assert "Start Menu" in str(shortcut.location("win32", tmp_path))
    assert shortcut.location("linux", tmp_path) == (
        tmp_path / ".local" / "share" / "applications" / "crystalline.desktop")


def test_the_icons_hold_the_logo_at_every_size():
    icns = shortcut.icns()
    assert icns[:4] == b"icns" and struct.unpack(">I", icns[4:8])[0] == len(icns)
    assert b"ic10" in icns and b"\x89PNG" in icns
    ico = shortcut.ico()
    reserved, kind, count = struct.unpack("<HHH", ico[:6])
    assert (reserved, kind, count) == (0, 1, 4)


@pytest.mark.skipif(sys.platform == "win32", reason="a bundle's program is a shell script")
def test_the_mac_bundle_starts_this_environments_python(tmp_path):
    target = shortcut.create("darwin", tmp_path, python=sys.executable)
    contents = target / "Contents"
    info = plistlib.load(open(contents / "Info.plist", "rb"))
    assert info["CFBundleExecutable"] == "CRYSTALLine"
    assert info[shortcut.MARK] == shortcut.MARK_VALUE
    assert (contents / "Resources" / "CRYSTALLine.icns").stat().st_size > 10_000
    program = contents / "MacOS" / "CRYSTALLine"
    env = {"HOME": str(tmp_path), "PATH": "/usr/bin:/bin"}
    subprocess.run([str(program), "--version"], check=True, env=env, timeout=120)
    from crystalline import __version__

    log = (tmp_path / "Library" / "Logs" / "CRYSTALLine.log").read_text()
    assert __version__ in log, "the launcher passes its arguments on, and logs"


@pytest.mark.parametrize("info", [
    {"CFBundleName": "Mine"},
    # Another tool's launcher, with the same key and its own value.
    {"CFBundleName": "CRYSTALLine", "CRYSTALLineGeneratedBy": "crystalline-install-launcher"},
])
def test_a_launcher_not_made_here_is_left_alone(tmp_path, info):
    theirs = shortcut.location("darwin", tmp_path)
    (theirs / "Contents").mkdir(parents=True)
    plistlib.dump(info, open(theirs / "Contents" / "Info.plist", "wb"))
    with pytest.raises(shortcut.NotOurs):
        shortcut.create("darwin", tmp_path, python=sys.executable)
    assert shortcut.remove("darwin", tmp_path) == []
    assert plistlib.load(open(theirs / "Contents" / "Info.plist", "rb")) == info


def test_one_made_here_is_made_again_and_removed(tmp_path):
    first = shortcut.create("darwin", tmp_path, python="/old/env/bin/python")
    shortcut.create("darwin", tmp_path, python="/new/env/bin/python")
    script = (first / "Contents" / "MacOS" / "CRYSTALLine").read_text()
    assert "/new/env/bin/python" in script and "/old/" not in script
    assert shortcut.remove("darwin", tmp_path) == [first]
    assert not first.exists()


def test_the_linux_menu_entry(tmp_path):
    target = shortcut.create("linux", tmp_path, python="/home/me/my env/bin/python")
    text = target.read_text()
    assert 'Exec="/home/me/my env/bin/python" -m crystalline %f' in text
    icon = tmp_path / ".local" / "share" / "icons" / "hicolor" / "256x256" / "apps" / "crystalline.png"
    assert f"Icon={icon}" in text and icon.read_bytes()[:4] == b"\x89PNG"
    assert shortcut.remove("linux", tmp_path) == [target, icon]


def test_the_command_line_names_the_options(capsys):
    from crystalline.__main__ import main

    assert main(["--help"]) == 0
    out = capsys.readouterr().out
    assert "--shortcut" in out and "--remove-shortcut" in out


# ── offered once, in the window ───────────────────────────────────────────
@pytest.fixture
def window(monkeypatch, tmp_path):
    from _window import close_window, make_window

    made = make_window(monkeypatch, tmp_path)
    yield made
    close_window(made)


def _offer(window, monkeypatch, *, exists=False, editable=False, answer=None):
    from PySide6.QtWidgets import QMessageBox

    from crystalline.core import updates

    asked, made = [], []
    monkeypatch.setattr(shortcut, "exists", lambda *a, **k: exists)
    monkeypatch.setattr(updates, "is_editable_install", lambda: editable)
    monkeypatch.setattr(shortcut, "create", lambda *a, **k: made.append(1) or "here")
    monkeypatch.setattr(QMessageBox, "question",
                        lambda *a, **k: asked.append(a[2]) or (answer or QMessageBox.No))
    window.offer_shortcut()
    return asked, made


def test_offered_once_to_a_copy_installed_by_hand(window, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    asked, made = _offer(window, monkeypatch, answer=QMessageBox.Yes)
    assert len(asked) == 1 and made == [1]
    asked, made = _offer(window, monkeypatch, answer=QMessageBox.Yes)
    assert asked == [] and made == [], "only once"


def test_not_offered_when_it_is_there_or_for_a_checkout(window, monkeypatch):
    assert _offer(window, monkeypatch, exists=True) == ([], [])
    assert _offer(window, monkeypatch, editable=True) == ([], [])
