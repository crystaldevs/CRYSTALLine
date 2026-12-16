"""The update check, and the dialog that installs a newer release.

At start-up the window asks PyPI for the latest release, once a day at most,
on a thread so a slow or absent network delays nothing. A newer release than
the one running puts an **Update** button at the right of the toolbar; it opens
:class:`UpdateDialog`, which shows the release's notes and runs ``pip`` in this
environment. **Help ▸ Check for updates…** asks at once, and says so when there
is nothing newer; **Help ▸ Check for updates automatically** turns the start-up
check off.
"""

from __future__ import annotations

import threading
import time
from typing import Callable, Optional

from PySide6.QtCore import QObject, QProcess, Qt, QUrl, Signal, Slot
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QDialog, QHBoxLayout, QLabel, QMessageBox, QPlainTextEdit,
                               QPushButton, QTextBrowser, QVBoxLayout)

from crystalline.core import updates
from crystalline.ui import preferences


def _current() -> str:
    from crystalline import __version__

    return __version__


class _Relay(QObject):
    """Hands a request's result from its thread to ``done`` on the UI thread."""

    result = Signal(object, object)

    def __init__(self, done, parent=None) -> None:
        super().__init__(parent)
        self._done = done
        self.result.connect(self._deliver)

    @Slot(object, object)
    def _deliver(self, value, error) -> None:
        self._done(value, error)


def _in_background(work: Callable[[], object], done, parent) -> None:
    """Run ``work`` on a daemon thread; ``done(value, error)`` on the UI thread.

    A daemon thread rather than a ``QThread``: a request still waiting on the
    network when the window closes must not hold the program open, and a
    ``QThread`` destroyed while it runs aborts the process. If ``parent`` has
    gone by the time the answer comes, the answer is dropped.
    """
    relay = _Relay(done, parent)

    def run() -> None:
        try:
            value, error = work(), None
        except Exception as exc:  # noqa: BLE001 - reported to done, never raised here
            value, error = None, exc
        try:
            relay.result.emit(value, error)
        except RuntimeError:
            pass   # the relay went with its parent: nobody is waiting

    threading.Thread(target=run, daemon=True, name="crystalline-update").start()


class UpdateChecker(QObject):
    """Asks PyPI for the latest release and reports one newer than this.

    ``available`` carries the version when there is one to offer: newer than
    the one running and, for a check the user did not ask for, not the one
    they chose to skip.
    """

    available = Signal(str)

    def __init__(self, parent=None, *, latest: Callable[[], Optional[str]] = updates.latest_release,
                 clock: Callable[[], float] = time.time) -> None:
        super().__init__(parent)
        self._latest = latest
        self._clock = clock
        self._asking = False

    def check_at_startup(self) -> None:
        """The quiet check: off if turned off, and PyPI asked once a day at most."""
        if not preferences.check_for_updates():
            return
        when, latest = preferences.last_update_check()
        if self._clock() - when < updates.CHECK_INTERVAL:
            self._offer(latest, asked=False)   # what the last check found still holds
            return
        self._ask(asked=False)

    def check_now(self, on_result: Callable[[Optional[str], Optional[Exception]], None]) -> None:
        """The check asked for from the Help menu: ``on_result(latest, error)``."""
        self._ask(asked=True, on_result=on_result)

    def _ask(self, *, asked: bool, on_result=None) -> None:
        if self._asking:
            return   # one request at a time
        self._asking = True

        def done(latest, error) -> None:
            self._asking = False
            if error is None:
                preferences.remember_update_check(self._clock(), latest or "")
                self._offer(latest, asked=asked)
            if on_result is not None:
                on_result(latest, error)

        _in_background(self._latest, done, self)

    def _offer(self, latest, *, asked: bool) -> None:
        if not latest or not updates.is_newer(latest, _current()):
            return
        if not asked and latest == preferences.skipped_version():
            return
        self.available.emit(latest)


class UpdateDialog(QDialog):
    """A newer release: its notes, and **Update now**, **Skip this version**, **Later**.

    **Update now** runs ``pip install --upgrade CRYSTALLine`` with this
    program's own Python and shows what ``pip`` prints. Once it has worked,
    **Restart** closes the window, which asks about unsaved work as closing it
    always does, and starts the new version.

    On Windows, where ``pip`` cannot replace files the running program holds,
    the button is **Update and restart** instead: it closes the dialog with
    ``update_after_exit`` set, and the window then closes and leaves the update
    to :mod:`crystalline.update_helper`.
    """

    def __init__(self, version: str, parent=None, *,
                 notes: Callable[[str], str] = updates.release_notes,
                 editable: Optional[bool] = None,
                 after_exit: Optional[bool] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Update CRYSTALLine")
        self.setMinimumSize(560, 460)
        self._version = version
        self._process: Optional[QProcess] = None
        self.updated = False
        self.update_after_exit = False
        self._after_exit = updates.updates_after_exit() if after_exit is None else after_exit
        editable = updates.is_editable_install() if editable is None else editable

        layout = QVBoxLayout(self)
        heading = QLabel(f"<b>CRYSTALLine {version}</b> is available. "
                         f"This is version {_current()}.")
        heading.setTextFormat(Qt.RichText)
        layout.addWidget(heading)

        self._notes = QTextBrowser(self)
        self._notes.setOpenExternalLinks(True)
        self._notes.setPlainText("Reading the release notes…")
        layout.addWidget(self._notes, 1)

        self._log = QPlainTextEdit(self)
        self._log.setReadOnly(True)
        self._log.setVisible(False)
        layout.addWidget(self._log, 1)

        self._status = QLabel(self)
        self._status.setWordWrap(True)
        self._status.setVisible(False)
        layout.addWidget(self._status)

        buttons = QHBoxLayout()
        self._skip = QPushButton("Skip this version", self)
        self._skip.clicked.connect(self._skip_version)
        buttons.addWidget(self._skip)
        buttons.addStretch(1)
        self._later = QPushButton("Later", self)
        self._later.clicked.connect(self.reject)
        buttons.addWidget(self._later)
        self._update = QPushButton(
            "Update and restart" if self._after_exit else "Update now", self)
        self._update.setDefault(True)
        self._update.clicked.connect(self._run_update)
        buttons.addWidget(self._update)
        self._restart = QPushButton("Restart", self)
        self._restart.setVisible(False)
        self._restart.clicked.connect(self.accept)
        buttons.addWidget(self._restart)
        layout.addLayout(buttons)

        if editable:
            # A source checkout is updated where it is; pip would replace it
            # with the released package.
            self._update.setEnabled(False)
            self._show_status("This copy runs from a source checkout: update it with git.")

        _in_background(lambda: notes(version),
                       lambda text, _error: self._show_notes(text or ""), self)

    # ── notes ────────────────────────────────────────────────────────────
    def _show_notes(self, text: str) -> None:
        page = updates.release_page(self._version)
        if text:
            self._notes.setMarkdown(f"{text}\n\n[The release on GitHub]({page})")
        else:
            self._notes.setMarkdown(f"[The notes of {self._version} on GitHub]({page})")

    # ── buttons ──────────────────────────────────────────────────────────
    def _skip_version(self) -> None:
        preferences.skip_version(self._version)
        self.reject()

    def _show_status(self, text: str) -> None:
        self._status.setText(text)
        self._status.setVisible(True)

    def _run_update(self) -> None:
        if self._after_exit:
            self.update_after_exit = True
            self.accept()
            return
        command = updates.update_command()
        self._notes.setVisible(False)
        self._log.setVisible(True)
        self._log.setPlainText(" ".join(command) + "\n")
        self._update.setEnabled(False)
        self._skip.setEnabled(False)
        self._later.setEnabled(False)
        self._show_status(f"Installing CRYSTALLine {self._version}…")

        process = QProcess(self)
        process.setProcessChannelMode(QProcess.MergedChannels)
        process.readyReadStandardOutput.connect(self._read_output)
        process.finished.connect(self._finished)
        process.errorOccurred.connect(self._failed_to_start)
        self._process = process
        process.start(command[0], command[1:])

    def _read_output(self) -> None:
        if self._process is None:
            return
        text = bytes(self._process.readAllStandardOutput()).decode("utf-8", "replace")
        self._log.moveCursor(self._log.textCursor().MoveOperation.End)
        self._log.insertPlainText(text)
        self._log.ensureCursorVisible()

    def _finished(self, code: int, _status=None) -> None:
        self._read_output()
        self._later.setEnabled(True)
        if code == 0:
            self.updated = True
            preferences.remember_update_check(0.0, "")   # ask afresh next time
            self._show_status(f"CRYSTALLine {self._version} is installed. "
                              "Restart to use it.")
            self._later.setText("Restart later")
            self._restart.setVisible(True)
            self._restart.setDefault(True)
        else:
            self._show_status(f"The update did not complete (pip exited with code {code}). "
                              "What pip printed is above.")
            self._later.setText("Close")
            self._update.setText("Try again")
            self._update.setEnabled(True)

    def _failed_to_start(self, error) -> None:
        if error != QProcess.FailedToStart:
            return
        self._later.setEnabled(True)
        self._later.setText("Close")
        self._update.setEnabled(True)
        self._show_status("pip could not be started.")


def launch_update_helper(pid: int):
    """Start the helper that updates once process ``pid`` has ended, in a console."""
    import subprocess
    import sys as _sys

    command = updates.helper_command(pid)
    flags = 0
    if _sys.platform == "win32":
        flags = subprocess.CREATE_NEW_CONSOLE | subprocess.CREATE_NEW_PROCESS_GROUP
    return subprocess.Popen(command, creationflags=flags, close_fds=True)


def update_after_exit(window) -> bool:
    """Close ``window`` and leave the update to the helper; ``False`` if it stays open."""
    import os

    if not window.close():
        return False
    launch_update_helper(os.getpid())
    return True


def restart(window) -> bool:
    """Close ``window`` and start the program again; ``False`` if it stays open."""
    if not window.close():
        return False
    command = updates.restart_command()
    QProcess.startDetached(command[0], command[1:])
    return True


def show_no_update(parent, latest: Optional[str], error: Optional[Exception]) -> None:
    """The answer to **Check for updates…** when there is nothing to install."""
    if error is not None:
        QMessageBox.warning(parent, "Check for updates",
                            f"PyPI could not be reached:\n{error}")
        return
    QMessageBox.information(parent, "Check for updates",
                            f"CRYSTALLine {_current()} is the latest version.")


def open_release_page(version: str) -> None:
    QDesktopServices.openUrl(QUrl(updates.release_page(version)))


__all__ = ["UpdateChecker", "UpdateDialog", "launch_update_helper", "open_release_page",
           "restart", "show_no_update", "update_after_exit"]
