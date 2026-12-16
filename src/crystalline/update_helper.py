"""Install an update once CRYSTALLine has closed, then start it again.

    python -m crystalline.update_helper --wait PID [--log PATH]

What the update dialog runs on Windows. There, a file a running program uses
cannot be replaced: ``pip`` fails on ``Scripts\\crystalline.exe`` while the
program runs, and cannot always put the old one back either. So the dialog
closes the program and starts this, in a console of its own, which waits for
process ``PID`` to end, runs ``pip``, and starts the program again: the new
version if ``pip`` succeeded, the old one if not, once what ``pip`` printed has
been read.

Only the standard library is imported here, and nothing from the rest of the
package: anything else would load DLLs from the environment being updated, and
hold them while ``pip`` tries to replace them.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
from typing import Callable, List, Optional

PACKAGE = "CRYSTALLine"
#: How long to wait for the program to close before giving up, in seconds.
WAIT_TIMEOUT = 300.0
#: How many times pip is run when a file is still in use, and how far apart.
ATTEMPTS = 3
RETRY_DELAY = 5.0
#: How long a failure stays on screen before the program starts again.
PAUSE_ON_FAILURE = 600.0

_IN_USE = ("WinError 32", "being used by another process", "Access is denied", "WinError 5")


def default_log() -> str:
    return os.path.join(tempfile.gettempdir(), "crystalline-update.log")


def interpreter(windowed: bool) -> str:
    """This environment's Python: ``pythonw`` for the program, ``python`` for pip.

    ``sys.executable`` is whichever started this helper; on Windows the other
    one sits beside it.
    """
    here = sys.executable
    if sys.platform != "win32":
        return here
    folder, name = os.path.split(here)
    wanted = "pythonw.exe" if windowed else "python.exe"
    if name.lower() != wanted:
        candidate = os.path.join(folder, wanted)
        if os.path.exists(candidate):
            return candidate
    return here


def install_command() -> List[str]:
    return [interpreter(windowed=False), "-m", "pip", "install", "--upgrade", PACKAGE]


def start_command() -> List[str]:
    return [interpreter(windowed=True), "-m", "crystalline"]


def wait_for_exit(pid: int, timeout: float = WAIT_TIMEOUT) -> bool:
    """Wait for process ``pid`` to end; ``False`` if it is still running at ``timeout``."""
    if sys.platform == "win32":
        import ctypes

        synchronize, wait_timeout = 0x00100000, 0x00000102
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(synchronize, False, int(pid))
        if not handle:
            return True   # already gone
        try:
            return kernel32.WaitForSingleObject(handle, int(timeout * 1000)) != wait_timeout
        finally:
            kernel32.CloseHandle(handle)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(int(pid), 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            pass   # alive, and someone else's
        time.sleep(0.2)
    return False


def _say(log, text: str) -> None:
    print(text, flush=True)
    if log is not None:
        log.write(text + "\n")
        log.flush()


def install(command: List[str], log, *, attempts: int = ATTEMPTS,
            delay: float = RETRY_DELAY) -> int:
    """Run ``command``, its output to the console and the log; pip's exit code.

    Run again, a few seconds later, when it failed on a file still in use:
    the program's launcher can outlive the program by a moment.
    """
    code = 1
    for attempt in range(1, attempts + 1):
        lines = []
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding="utf-8", errors="replace")
        for line in process.stdout:
            line = line.rstrip("\r\n")
            lines.append(line)
            _say(log, line)
        code = process.wait()
        if code == 0:
            return 0
        if attempt < attempts and any(any(m in l for m in _IN_USE) for l in lines):
            _say(log, f"A file is still in use; trying again in {delay:.0f} s.")
            time.sleep(delay)
            continue
        break
    return code


def _pause(seconds: float) -> None:
    """Keep the console up for ``seconds``, or until a key is pressed."""
    if sys.platform == "win32":
        import msvcrt

        print(f"Press any key to continue (or wait {seconds / 60:.0f} minutes).", flush=True)
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if msvcrt.kbhit():
                msvcrt.getwch()
                return
            time.sleep(0.1)
    else:
        time.sleep(min(seconds, 5.0))


def start(command: List[str], log) -> Optional[int]:
    """Start the program, detached from this console; its process id."""
    flags = 0
    if sys.platform == "win32":
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    try:
        process = subprocess.Popen(command, creationflags=flags, close_fds=True,
                                   stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL)
    except OSError as exc:
        _say(log, f"CRYSTALLine could not be started: {exc}")
        return None
    _say(log, f"started pid {process.pid}")
    return process.pid


def main(argv=None, *, install_with: Optional[List[str]] = None,
         start_with: Optional[List[str]] = None, pause: Callable[[float], None] = _pause,
         wait_timeout: float = WAIT_TIMEOUT, retry_delay: float = RETRY_DELAY) -> int:
    parser = argparse.ArgumentParser(prog="python -m crystalline.update_helper")
    parser.add_argument("--wait", type=int, required=True,
                        help="the process id of the CRYSTALLine to wait for")
    parser.add_argument("--log", default=default_log())
    parser.add_argument("--no-start", action="store_true",
                        help="do not start CRYSTALLine afterwards")
    args = parser.parse_args(argv)

    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.kernel32.SetConsoleTitleW("Updating CRYSTALLine")
        except Exception:  # noqa: BLE001 - a title is a nicety
            pass

    with open(args.log, "w", encoding="utf-8") as log:
        _say(log, "Updating CRYSTALLine.")
        _say(log, "Waiting for CRYSTALLine to close…")
        if not wait_for_exit(args.wait, wait_timeout):
            _say(log, "CRYSTALLine is still running. Close it, then update again.")
            pause(PAUSE_ON_FAILURE)
            return 2
        time.sleep(1.0)   # the launcher closes just after the program

        code = install(install_with or install_command(), log, delay=retry_delay)
        if code == 0:
            _say(log, "The update is installed. Starting CRYSTALLine…")
        else:
            _say(log, f"The update did not complete (pip exited with code {code}). "
                      "CRYSTALLine will start again as it was.")
            pause(PAUSE_ON_FAILURE)
        if not args.no_start:
            start(start_with or start_command(), log)
        _say(log, f"pip exit {code}")
    return code


if __name__ == "__main__":
    sys.exit(main())
