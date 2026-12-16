"""An undo history that keeps every branch — Qt-free so it can be unit-tested.

The GUI records a snapshot of what is on screen after every change; this class
keeps them as a tree. It is deliberately agnostic about *what* a snapshot is: it
only stores and hands them back.

Model
-----
Each recorded state is a :class:`Step`. The *current* step is the state on
screen. :meth:`record` adds a child of the current step and moves to it;
:meth:`undo` moves to the parent, :meth:`redo` to the child last visited. A new
change made after an undo starts a new branch beside the old one, and the old
one stays reachable: :meth:`go_to` moves to any step. :meth:`reset` starts a
fresh tree (a file load).

Steps carry a ``label`` for the History panel, and a ``merge`` key: a change
recorded with the same key as the step just recorded, soon enough after it,
updates that step rather than adding another, so a slider dragged in several
pulls is one step.
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Hashable, Iterator, List, Optional

#: Changes recorded with the same merge key this close together are one step.
MERGE_WINDOW = 2.0


@dataclass
class Step:
    """One state in the tree."""

    id: int
    snapshot: Any
    label: str
    parent: Optional["Step"]
    created: float
    merge: Optional[Hashable] = None
    children: List["Step"] = field(default_factory=list)
    # The child :meth:`UndoHistory.redo` goes to: the one last visited.
    active: Optional["Step"] = None

    @property
    def depth(self) -> int:
        n, step = 0, self.parent
        while step is not None:
            n, step = n + 1, step.parent
        return n


class UndoHistory:
    """A bounded tree of snapshots.

    Parameters
    ----------
    limit:
        The most steps kept besides the first. Past it the oldest branch tip
        off the current path goes first, then the oldest step of the path.
    clock:
        Seconds, for merging; ``time.monotonic`` unless a test supplies one.
    """

    def __init__(self, limit: int = 200, clock: Callable[[], float] = time.monotonic) -> None:
        if limit < 1:
            raise ValueError("undo limit must be >= 1")
        self._limit = limit
        self._clock = clock
        self._ids = itertools.count()
        self._root: Optional[Step] = None
        self._current: Optional[Step] = None
        self._last_recorded: Optional[Step] = None
        self._size = 0

    # ── building ────────────────────────────────────────────────────────
    def reset(self, snapshot: Optional[Any], label: str = "Opened") -> None:
        """Drop all history and start again from ``snapshot`` (``None``: empty)."""
        self._root = self._current = self._last_recorded = None
        self._size = 0
        if snapshot is not None:
            self._root = self._current = self._new(snapshot, label, None, None)

    def record(self, snapshot: Any, label: str = "", merge: Optional[Hashable] = None) -> None:
        """Note that a change produced ``snapshot``; the state before it stays reachable.

        With ``merge`` equal to that of the step just recorded, made less than
        :data:`MERGE_WINDOW` seconds ago and still the current step with nothing
        after it, the change is folded into that step instead.
        """
        if self._current is None:
            self.reset(snapshot, label or "Opened")
            return
        now = self._clock()
        step = self._current
        if (merge is not None and step is self._last_recorded and step.merge == merge
                and not step.children and step.parent is not None
                and now - step.created < MERGE_WINDOW):
            step.snapshot = snapshot
            step.created = now
            return
        child = self._new(snapshot, label, step, merge)
        step.children.append(child)
        step.active = child
        self._current = self._last_recorded = child
        self._prune()

    def rebase(self, snapshot: Any) -> None:
        """Make ``snapshot`` the current state without adding a step.

        For a change that should not be undoable in itself, but which the steps
        recorded after it have to be measured against.
        """
        if self._current is None:
            self.reset(snapshot)
        else:
            self._current.snapshot = snapshot

    def _new(self, snapshot, label, parent, merge) -> Step:
        self._size += 1
        return Step(next(self._ids), snapshot, label, parent, self._clock(), merge)

    def _prune(self) -> None:
        """Forget the oldest steps while there are more than the limit allows."""
        while self._size > self._limit + 1:
            path = set(map(id, self.path()))
            tips = [s for s in self.steps() if not s.children and id(s) not in path]
            if tips:
                oldest = min(tips, key=lambda s: s.id)
                parent = oldest.parent
                parent.children.remove(oldest)
                if parent.active is oldest:
                    parent.active = parent.children[-1] if parent.children else None
            else:
                # Everything left is the path itself: the first step goes.
                old = self._root
                self._root = old.active if old.active is not None else old.children[0]
                self._root.parent = None
            self._size -= 1

    # ── moving ──────────────────────────────────────────────────────────
    @property
    def baseline(self) -> Optional[Any]:
        """The snapshot of the current step.

        Exposed so a caller can tell a real change from a rebuild that produced
        the state already held, and skip recording a step that puts nothing back.
        """
        return None if self._current is None else self._current.snapshot

    @property
    def current(self) -> Optional[Step]:
        return self._current

    def can_undo(self) -> bool:
        return self._current is not None and self._current.parent is not None

    def can_redo(self) -> bool:
        return self._current is not None and bool(self._current.children)

    def undo(self) -> Optional[Any]:
        """Move to the parent step; its snapshot, or ``None`` if there is none."""
        if not self.can_undo():
            return None
        parent = self._current.parent
        parent.active = self._current
        self._current = parent
        return parent.snapshot

    def redo(self) -> Optional[Any]:
        """Move to the child last visited; its snapshot, or ``None`` if there is none."""
        if not self.can_redo():
            return None
        step = self._current.active or self._current.children[-1]
        self._current = step
        return step.snapshot

    def go_to(self, step_id: int) -> Optional[Any]:
        """Move to the step ``step_id``, on any branch; its snapshot.

        ``None`` if there is no such step. Every step on the way down to it
        remembers the way, so :meth:`redo` from an ancestor follows it.
        """
        target = self.find(step_id)
        if target is None:
            return None
        step = target
        while step.parent is not None:
            step.parent.active = step
            step = step.parent
        self._current = target
        return target.snapshot

    # ── reading ─────────────────────────────────────────────────────────
    def steps(self) -> Iterator[Step]:
        """Every step, parents before children, siblings oldest first."""
        if self._root is None:
            return
        stack = [self._root]
        while stack:
            step = stack.pop()
            yield step
            stack.extend(reversed(step.children))

    def find(self, step_id: int) -> Optional[Step]:
        return next((s for s in self.steps() if s.id == step_id), None)

    def path(self) -> List[Step]:
        """The steps from the first to the current one."""
        out, step = [], self._current
        while step is not None:
            out.append(step)
            step = step.parent
        return out[::-1]

    def __len__(self) -> int:
        """How many times :meth:`undo` can go back from here."""
        return 0 if self._current is None else self._current.depth


__all__ = ["MERGE_WINDOW", "Step", "UndoHistory"]
