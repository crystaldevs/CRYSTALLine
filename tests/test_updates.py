"""The update check: versions, PyPI's answer, when to ask, what is offered, and
the window's Update button. No test reaches the network: every request goes
through a stand-in."""

from __future__ import annotations

import json
import sys

import pytest

from crystalline.core import updates


# ── versions ─────────────────────────────────────────────────────────────
@pytest.mark.parametrize("text, parsed", [
    ("0.3.1", (0, 3, 1)), ("v0.4.0", (0, 4)), ("1", (1,)), ("0.10.0", (0, 10)),
    ("0.4.0rc1", None), ("0.4.0.dev2", None), ("0.4.0.post1", None), ("", None), ("x", None),
])
def test_parse_version(text, parsed):
    assert updates.parse_version(text) == parsed


@pytest.mark.parametrize("candidate, current, newer", [
    ("0.3.2", "0.3.1", True),
    ("0.10.0", "0.9.9", True),       # numbers, not strings
    ("0.3.1", "0.3.1", False),
    ("0.3.1.0", "0.3.1", False),
    ("0.3.0", "0.3.1", False),
    ("0.4.0rc1", "0.3.1", False),    # a pre-release is never offered
    ("0.4.0", "0.4.0.dev3", True),   # a development build: newer than what it leads from
    ("0.3.1", "0.4.0.dev3", False),
    ("0.4.0", "0.4.0rc1", True),
    ("0.3.1", "0.3.1.post1", False),  # a post-release comes after its release
    ("0.3.2", "0.3.1.post1", True),
])
def test_is_newer(candidate, current, newer):
    assert updates.is_newer(candidate, current) is newer


# ── PyPI ─────────────────────────────────────────────────────────────────
def _pypi(releases):
    return lambda url: {"info": {"version": "?"}, "releases": releases}


def test_the_latest_release_skips_pre_releases_yanked_and_empty_ones():
    files = [{"yanked": False}]
    releases = {
        "0.3.1": files, "0.10.0": files, "0.9.0": files,
        "0.11.0rc1": files,                   # pre-release
        "0.12.0": [{"yanked": True}],         # yanked
        "0.13.0": [],                         # nothing to install
    }
    assert updates.latest_release(_pypi(releases)) == "0.10.0"


def test_no_release_at_all():
    assert updates.latest_release(_pypi({})) is None


def test_a_failed_request_raises_to_the_caller():
    def offline(url):
        raise OSError("no network")

    with pytest.raises(OSError):
        updates.latest_release(offline)


def test_release_notes_are_the_github_release_body():
    asked = []

    def github(url):
        asked.append(url)
        return {"body": "## What's Changed\n* Shadows\n"}

    assert updates.release_notes("0.4.0", github) == "## What's Changed\n* Shadows"
    assert asked == ["https://api.github.com/repos/crystaldevs/CRYSTALLine/releases/tags/v0.4.0"]


def test_the_update_runs_pip_with_this_python():
    command = updates.update_command()
    assert command[0] == sys.executable
    assert command[1:] == ["-m", "pip", "install", "--upgrade", "CRYSTALLine"]
    assert updates.restart_command() == [sys.executable, "-m", "crystalline"]


@pytest.mark.parametrize("record, editable", [
    (json.dumps({"url": "file:///src", "dir_info": {"editable": True}}), True),
    (json.dumps({"url": "file:///src", "dir_info": {}}), False),
    (None, False),   # installed from PyPI: pip writes no direct_url.json
])
def test_an_editable_install_is_recognised(monkeypatch, record, editable):
    from importlib import metadata

    class _Dist:
        def read_text(self, name):
            return record if name == "direct_url.json" else None

    monkeypatch.setattr(metadata, "distribution", lambda name: _Dist())
    assert updates.is_editable_install() is editable


# ── the checker ──────────────────────────────────────────────────────────
@pytest.fixture
def prefs(monkeypatch, tmp_path):
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from crystalline.ui import preferences, theme

    QApplication.instance() or QApplication([])
    path = str(tmp_path / "settings.ini")
    throwaway = lambda: QSettings(path, QSettings.IniFormat)  # noqa: E731
    monkeypatch.setattr(preferences, "_settings", throwaway)
    monkeypatch.setattr(theme, "_settings", throwaway)
    import crystalline
    monkeypatch.setattr(crystalline, "__version__", "0.3.1")
    return preferences


def _checker(qtbot, latest="0.4.0", now=1_000_000.0):
    from crystalline.ui.updates import UpdateChecker

    calls = []

    def ask():
        calls.append(1)
        if isinstance(latest, Exception):
            raise latest
        return latest

    checker = UpdateChecker(latest=ask, clock=lambda: now)
    offered = []
    checker.available.connect(offered.append)
    return checker, calls, offered


def test_checking_is_on_by_default(prefs):
    assert prefs.check_for_updates() is True
    prefs.set_check_for_updates(False)
    assert prefs.check_for_updates() is False


def test_a_newer_release_is_offered(prefs, qtbot):
    checker, calls, offered = _checker(qtbot)
    checker.check_at_startup()
    qtbot.waitUntil(lambda: offered == ["0.4.0"], timeout=3000)
    assert prefs.last_update_check() == (1_000_000.0, "0.4.0")


def test_nothing_newer_offers_nothing(prefs, qtbot):
    checker, calls, offered = _checker(qtbot, latest="0.3.1")
    checker.check_at_startup()
    qtbot.waitUntil(lambda: bool(calls), timeout=3000)
    qtbot.wait(50)
    assert offered == []


def test_pypi_is_asked_once_a_day_and_the_answer_reused(prefs, qtbot):
    prefs.remember_update_check(1_000_000.0 - 3600, "0.4.0")   # an hour ago
    checker, calls, offered = _checker(qtbot)
    checker.check_at_startup()
    assert calls == [] and offered == ["0.4.0"]


def test_a_day_later_pypi_is_asked_again(prefs, qtbot):
    prefs.remember_update_check(1_000_000.0 - 25 * 3600, "0.3.1")
    checker, calls, offered = _checker(qtbot)
    checker.check_at_startup()
    qtbot.waitUntil(lambda: offered == ["0.4.0"], timeout=3000)
    assert calls == [1]


def test_turned_off_it_asks_nothing(prefs, qtbot):
    prefs.set_check_for_updates(False)
    checker, calls, offered = _checker(qtbot)
    checker.check_at_startup()
    qtbot.wait(100)
    assert calls == [] and offered == []


def test_a_skipped_version_is_not_offered_again_unless_asked(prefs, qtbot):
    prefs.skip_version("0.4.0")
    checker, calls, offered = _checker(qtbot)
    checker.check_at_startup()
    qtbot.waitUntil(lambda: bool(calls), timeout=3000)
    qtbot.wait(50)
    assert offered == []

    answers = []
    checker.check_now(lambda latest, error: answers.append((latest, error)))
    qtbot.waitUntil(lambda: bool(answers), timeout=3000)
    assert offered == ["0.4.0"] and answers == [("0.4.0", None)]


def test_no_network_is_quiet_at_startup_and_reported_when_asked(prefs, qtbot):
    checker, calls, offered = _checker(qtbot, latest=OSError("no network"))
    checker.check_at_startup()
    qtbot.waitUntil(lambda: bool(calls), timeout=3000)
    qtbot.wait(50)
    assert offered == []
    assert prefs.last_update_check() == (0.0, "")   # tries again next start

    answers = []
    checker.check_now(lambda latest, error: answers.append((latest, error)))
    qtbot.waitUntil(lambda: bool(answers), timeout=3000)
    assert isinstance(answers[0][1], OSError)


# ── the dialog ───────────────────────────────────────────────────────────
def test_the_dialog_shows_the_release_notes(prefs, qtbot):
    from crystalline.ui.updates import UpdateDialog

    dialog = UpdateDialog("0.4.0", notes=lambda v: f"* Shadows in {v}", editable=False)
    qtbot.addWidget(dialog)
    qtbot.waitUntil(lambda: "Shadows in 0.4.0" in dialog._notes.toPlainText(), timeout=3000)
    assert dialog._update.isEnabled()


def test_skipping_remembers_the_version(prefs, qtbot):
    from crystalline.ui.updates import UpdateDialog

    dialog = UpdateDialog("0.4.0", notes=lambda v: "", editable=False)
    qtbot.addWidget(dialog)
    dialog._skip.click()
    assert prefs.skipped_version() == "0.4.0"


def test_a_source_checkout_is_not_updated_by_pip(prefs, qtbot):
    from crystalline.ui.updates import UpdateDialog

    dialog = UpdateDialog("0.4.0", notes=lambda v: "", editable=True)
    qtbot.addWidget(dialog)
    assert not dialog._update.isEnabled()


@pytest.mark.parametrize("code, updated", [(0, True), (1, False)])
def test_update_now_runs_the_command_and_reports(prefs, qtbot, monkeypatch, code, updated):
    """pip itself is stood in for by a Python that prints and exits."""
    from crystalline.ui.updates import UpdateDialog

    monkeypatch.setattr(updates, "update_command", lambda: [
        sys.executable, "-c", f"print('Successfully installed CRYSTALLine-0.4.0'); raise SystemExit({code})"])
    dialog = UpdateDialog("0.4.0", notes=lambda v: "", editable=False)
    qtbot.addWidget(dialog)
    dialog._update.click()
    qtbot.waitUntil(lambda: dialog._later.isEnabled(), timeout=10000)

    assert "Successfully installed" in dialog._log.toPlainText()
    assert dialog.updated is updated
    assert (not dialog._restart.isHidden()) is updated
    if updated:
        assert prefs.last_update_check() == (0.0, "")   # the next start asks afresh


# ── the window ───────────────────────────────────────────────────────────
@pytest.fixture
def window(monkeypatch, tmp_path):
    from _window import close_window, make_window

    made = make_window(monkeypatch, tmp_path)
    yield made
    close_window(made)


def test_the_window_asks_nothing_until_told_to(window):
    """Made for a test or a preview, a window never reaches PyPI by itself."""
    assert getattr(window, "_update_checker", None) is None
    assert not window._update_button_action.isVisible()


def test_an_offered_release_shows_the_update_button(window):
    window._offer_update("0.4.0")
    assert window._update_button_action.isVisible()
    assert window._update_button.text() == "Update to 0.4.0"


def test_the_help_menu_switch_turns_the_check_off(window):
    from crystalline.ui import preferences

    assert window._auto_update_action.isChecked()
    window._auto_update_action.setChecked(False)
    assert preferences.check_for_updates() is False


# ── the helper that updates once the program has closed (Windows) ─────────
def test_the_helper_imports_nothing_but_the_standard_library():
    """Anything else would load DLLs from the environment it is updating."""
    import ast
    import pathlib

    import crystalline.update_helper as helper

    tree = ast.parse(pathlib.Path(helper.__file__).read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module.split(".")[0])
    assert names <= set(sys.stdlib_module_names), names - set(sys.stdlib_module_names)


def _helper(tmp_path, pip_code=0, *, alive_for=0.5):
    """Run the helper against a process that ends after ``alive_for`` seconds."""
    import subprocess

    import crystalline.update_helper as helper

    import threading

    app = subprocess.Popen([sys.executable, "-c", f"import time; time.sleep({alive_for})"])
    # Reaped as soon as it ends: the program is not the helper's child in use,
    # and an unreaped child of this test would still count as running.
    threading.Thread(target=app.wait, daemon=True).start()
    started = tmp_path / "started.txt"
    log = tmp_path / "update.log"
    paused = []
    code = helper.main(
        ["--wait", str(app.pid), "--log", str(log)],
        install_with=[sys.executable, "-c", f"print('pip ran'); raise SystemExit({pip_code})"],
        start_with=[sys.executable, "-c", f"open(r'{started}', 'w').write('up')"],
        pause=paused.append, retry_delay=0.1, wait_timeout=20,
    )
    for _ in range(50):
        if started.exists():
            break
        time.sleep(0.1)
    return code, log.read_text(encoding="utf-8"), started.exists(), paused


import time  # noqa: E402


def test_the_helper_waits_installs_and_starts_the_program(tmp_path):
    code, log, started, paused = _helper(tmp_path, alive_for=1.0)
    assert code == 0 and started and paused == []
    lines = log.splitlines()
    assert lines.index("pip ran") > lines.index("Waiting for CRYSTALLine to close…")
    assert "pip exit 0" in log


def test_a_failed_install_is_shown_then_the_old_version_starts(tmp_path):
    code, log, started, paused = _helper(tmp_path, pip_code=1)
    assert code == 1 and started
    assert paused, "the failure stays on screen before the program starts again"
    assert "did not complete" in log


def test_a_file_still_in_use_is_tried_again(tmp_path, monkeypatch):
    import crystalline.update_helper as helper

    script = tmp_path / "pip.py"
    script.write_text(
        "import pathlib, sys\n"
        f"p = pathlib.Path(r'{tmp_path / 'tries'}')\n"
        "n = int(p.read_text()) + 1 if p.exists() else 1\n"
        "p.write_text(str(n))\n"
        "if n < 2:\n"
        "    print('[WinError 32] The process cannot access the file'); sys.exit(1)\n"
        "print('Successfully installed')\n")
    with open(tmp_path / "log", "w") as log:
        code = helper.install([sys.executable, str(script)], log, delay=0.1)
    assert code == 0
    assert (tmp_path / "tries").read_text() == "2"


def test_a_program_that_does_not_close_stops_the_helper(tmp_path):
    import subprocess

    import crystalline.update_helper as helper

    app = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        paused = []
        code = helper.main(["--wait", str(app.pid), "--log", str(tmp_path / "log"), "--no-start"],
                           install_with=[sys.executable, "-c", "raise SystemExit(9)"],
                           pause=paused.append, wait_timeout=0.5)
    finally:
        app.kill()
    assert code == 2 and paused
    assert "still running" in (tmp_path / "log").read_text(encoding="utf-8")


def test_the_helper_command_waits_for_the_given_process():
    command = updates.helper_command(1234)
    assert command[1:] == ["-m", "crystalline.update_helper", "--wait", "1234"]


def test_on_windows_the_dialog_leaves_the_update_to_the_helper(prefs, qtbot):
    from crystalline.ui.updates import UpdateDialog

    dialog = UpdateDialog("0.4.0", notes=lambda v: "", editable=False, after_exit=True)
    qtbot.addWidget(dialog)
    assert dialog._update.text() == "Update and restart"
    dialog._update.click()
    assert dialog.update_after_exit and dialog.result() == UpdateDialog.Accepted
    assert dialog._process is None   # pip is not run from the dialog


def test_update_and_restart_closes_the_window_then_starts_the_helper(monkeypatch):
    import os

    import crystalline.ui.updates as ui_updates

    order = []

    class _Window:
        def __init__(self, closes):
            self.closes = closes

        def close(self):
            order.append("close")
            return self.closes

    monkeypatch.setattr(ui_updates, "launch_update_helper", lambda pid: order.append(("helper", pid)))
    assert ui_updates.update_after_exit(_Window(True))
    assert order == ["close", ("helper", os.getpid())]

    order.clear()
    assert not ui_updates.update_after_exit(_Window(False))   # unsaved work kept it open
    assert order == ["close"]
