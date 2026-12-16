"""Whether a newer CRYSTALLine has been released, and how to install it.

The latest release is read from PyPI, where ``pip`` installs from, so a version
reported here is one ``pip`` can install. Its notes are read from the GitHub
release of the same tag. Both are plain HTTPS requests that send nothing about
the user beyond what any request does (the address it comes from) and a
User-Agent naming the program and its version.

The update itself is ``pip install --upgrade`` run by the Python the program is
running in, so it lands in the environment the program was started from,
whichever conda environment or virtual environment that is. On Windows it is
run once the program has closed, by :mod:`crystalline.update_helper`: there a
file in use cannot be replaced, and the program's own launcher is one.
"""

from __future__ import annotations

import json
import re
import sys
import urllib.request
from typing import Callable, List, Optional, Tuple

PACKAGE = "CRYSTALLine"
PYPI_URL = "https://pypi.org/pypi/CRYSTALLine/json"
RELEASE_API_URL = "https://api.github.com/repos/crystaldevs/CRYSTALLine/releases/tags/v{version}"
RELEASE_PAGE_URL = "https://github.com/crystaldevs/CRYSTALLine/releases/tag/v{version}"

#: How long a check is good for, in seconds: one a day at most.
CHECK_INTERVAL = 24 * 3600
#: How long a request may take before the check gives up, in seconds.
TIMEOUT = 10.0

_RELEASE = re.compile(r"^\d+(\.\d+)*$")


def parse_version(text) -> Optional[Tuple[int, ...]]:
    """``"0.3.1"`` as ``(0, 3, 1)``; ``None`` for a pre-release or anything else.

    Only plain releases count: a ``0.4.0rc1`` or a ``0.4.0.dev2`` is not
    offered to anyone who has not asked ``pip`` for pre-releases.
    """
    text = str(text).strip().lstrip("v")
    if not _RELEASE.match(text):
        return None
    numbers = [int(part) for part in text.split(".")]
    while len(numbers) > 1 and numbers[-1] == 0:
        numbers.pop()   # 0.4 and 0.4.0 are one version
    return tuple(numbers)


def is_newer(candidate, current) -> bool:
    """Whether release ``candidate`` comes after ``current``."""
    new, old = parse_version(candidate), parse_version(current)
    if new is None:
        return False
    if old is None:
        # Not a plain release. A development build or pre-release of 0.4.0
        # comes before 0.4.0, so 0.4.0 itself is newer; a post-release of
        # 0.3.1 comes after 0.3.1, so only what follows 0.3.1 is.
        text = str(current).strip().lstrip("v")
        match = re.match(r"^(\d+(?:\.\d+)*)(.*)$", text)
        if not match:
            return False
        base = parse_version(match.group(1).rstrip("."))
        if base is None:
            return False
        return new > base if "post" in match.group(2).lower() else new >= base
    return new > old


def _get_json(url: str):
    from crystalline import __version__

    request = urllib.request.Request(url, headers={
        "User-Agent": f"{PACKAGE}/{__version__}",
        "Accept": "application/json",
    })
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response:  # noqa: S310 - fixed https URLs
        return json.loads(response.read().decode("utf-8"))


def latest_release(fetch: Callable[[str], object] = _get_json) -> Optional[str]:
    """The newest release on PyPI that can be installed, or ``None``.

    Pre-releases, and releases whose files have all been yanked, are passed
    over. Raises whatever the request raises (no network, a timeout).
    """
    data = fetch(PYPI_URL)
    best = None
    for version, files in (data.get("releases") or {}).items():
        number = parse_version(version)
        if number is None or not files:
            continue
        if all(isinstance(f, dict) and f.get("yanked") for f in files):
            continue
        if best is None or number > best[0]:
            best = (number, version)
    return best[1] if best else None


def release_notes(version: str, fetch: Callable[[str], object] = _get_json) -> str:
    """The notes of the GitHub release ``v<version>``, as Markdown."""
    data = fetch(RELEASE_API_URL.format(version=version))
    return str(data.get("body") or "").strip()


def release_page(version: str) -> str:
    return RELEASE_PAGE_URL.format(version=version)


def is_editable_install() -> bool:
    """Whether the program runs from a source checkout (``pip install -e``).

    pip records how a package was installed in ``direct_url.json``; an
    editable install is updated where its source is, not by ``pip``.
    """
    from importlib import metadata

    try:
        text = metadata.distribution(PACKAGE).read_text("direct_url.json")
    except Exception:  # noqa: BLE001 - not installed as a distribution at all
        return True
    if not text:
        return False
    try:
        return bool(json.loads(text).get("dir_info", {}).get("editable"))
    except ValueError:
        return False


def update_command() -> List[str]:
    """The command that installs the latest release into this environment."""
    return [sys.executable, "-m", "pip", "install", "--upgrade", PACKAGE]


def updates_after_exit() -> bool:
    """Whether ``pip`` has to wait for the program to close (on Windows)."""
    return sys.platform == "win32"


def helper_command(pid: int) -> List[str]:
    """The command that installs the update once process ``pid`` has ended.

    Run by ``python`` rather than ``pythonw``, so the helper has a console to
    show what ``pip`` prints.
    """
    from crystalline.update_helper import interpreter

    return [interpreter(windowed=False), "-m", "crystalline.update_helper", "--wait", str(int(pid))]


def restart_command() -> List[str]:
    """The command that starts the program again, in this environment."""
    return [sys.executable, "-m", "crystalline"]


__all__ = ["CHECK_INTERVAL", "PACKAGE", "helper_command", "is_editable_install", "is_newer",
           "latest_release", "parse_version", "release_notes", "release_page",
           "restart_command", "update_command", "updates_after_exit"]
