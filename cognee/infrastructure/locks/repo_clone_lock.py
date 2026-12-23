"""Per-clone lock for a repository clone on disk — in-process, loop-agnostic registry.

``repo_clone_lock(directory)`` serializes the git commands that write one clone: the
first ``git clone`` and every later fetch and reset. git guards a clone with lock
files of its own (``shallow.lock``, ``index.lock``) and fails a command that meets
one, so of several callers resolving one repository at the same moment all but one
would fail.

The lock is per clone directory: another repository, another branch and another
tenant's clone of the same repository never wait. It is held only while git runs,
not while the repository is read or indexed, and a waiter parks on the event loop,
never on a thread (see ``loop_agnostic_lock.py``).

Process-local, like the other locks in this package: workers of one deployment that
share a clones directory still race.
"""

import os
import threading
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

from .loop_agnostic_lock import LoopAgnosticLock

# Guarded by a threading.Lock held only for the dict lookup, never while waiting.
_clone_locks: dict[str, LoopAgnosticLock] = {}
_clone_locks_guard = threading.Lock()


def _get_lock(directory: str | Path) -> LoopAgnosticLock:
    """The lock of a clone directory, by its canonical path: two spellings of one
    directory share a lock."""
    key = os.path.normcase(os.path.realpath(directory))
    with _clone_locks_guard:
        return _clone_locks.setdefault(key, LoopAgnosticLock())


@asynccontextmanager
async def repo_clone_lock(directory: str | Path) -> AsyncGenerator[None]:
    """Hold the clone directory's lock for the duration of the block."""
    async with _get_lock(directory):
        yield
