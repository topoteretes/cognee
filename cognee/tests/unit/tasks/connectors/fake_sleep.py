"""Fake ``time.sleep`` for the calling test's thread only.

``time.sleep`` is process-wide, and background threads look it up on every call:
dataset_queue's idle reaper sleeps up to 60s per sweep. Patching it outright hands
their sleeps to the test's fake, so a recorded ``delays`` list picks up stray
``60.0`` entries and the thread's loop turns into a busy spin. Whether that happens
depends on which earlier test in the process started such a thread, which makes
the failure flaky. Here only the test's own thread is faked; every other thread
sleeps for real.
"""

import threading
import time
from collections.abc import Callable


def patch_sleep(monkeypatch, fake: Callable[[float], object]) -> None:
    """Route this thread's ``time.sleep(seconds)`` to ``fake(seconds)`` for the test."""
    real_sleep = time.sleep
    test_thread = threading.get_ident()

    def sleep(seconds: float) -> None:
        if threading.get_ident() == test_thread:
            fake(seconds)
        else:
            real_sleep(seconds)

    monkeypatch.setattr(time, "sleep", sleep)
