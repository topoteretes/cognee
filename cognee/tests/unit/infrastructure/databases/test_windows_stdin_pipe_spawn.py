"""Regression test for database workers spawned from a stdio-backed process."""

from __future__ import annotations

import subprocess
import sys
import textwrap

import pytest

pytestmark = pytest.mark.skipif(
    sys.platform != "win32",
    reason="Win32 standard-handle inheritance is Windows-specific",
)


_CHILD = textwrap.dedent(
    r"""
    import ctypes
    import multiprocessing as mp
    import msvcrt
    import time

    from cognee_db_workers.harness import spawn_without_main

    STD_INPUT_HANDLE = 0xFFFFFFF6
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetStdHandle.argtypes = [ctypes.c_uint32]
    kernel32.GetStdHandle.restype = ctypes.c_void_p

    original_std_handle = kernel32.GetStdHandle(STD_INPUT_HANDLE)
    original_fd0_handle = msvcrt.get_osfhandle(0)
    process = mp.get_context("spawn").Process(target=time.sleep, args=(0.05,))

    try:
        with spawn_without_main():
            process.start()
            if kernel32.GetStdHandle(STD_INPUT_HANDLE) == original_std_handle:
                raise AssertionError("STD_INPUT_HANDLE was not redirected during Process.start()")
            if msvcrt.get_osfhandle(0) != original_fd0_handle:
                raise AssertionError("Python file descriptor 0 was unexpectedly changed")

        process.join(timeout=10)
        if process.is_alive():
            raise AssertionError("spawned worker did not exit")
        if process.exitcode != 0:
            raise AssertionError(f"spawned worker exited with {process.exitcode}")
        if kernel32.GetStdHandle(STD_INPUT_HANDLE) != original_std_handle:
            raise AssertionError("original STD_INPUT_HANDLE was not restored")
        if msvcrt.get_osfhandle(0) != original_fd0_handle:
            raise AssertionError("Python file descriptor 0 was not preserved")
    finally:
        if process.pid is not None and process.is_alive():
            process.terminate()
            process.join(timeout=5)
    """
)


def test_worker_starts_when_parent_stdin_is_a_pipe():
    """A child with piped stdin can still start a multiprocessing worker."""
    parent = subprocess.Popen(
        [sys.executable, "-c", _CHILD],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        stdout, stderr = parent.communicate(timeout=25)
    except subprocess.TimeoutExpired:
        subprocess.run(
            ["taskkill", "/PID", str(parent.pid), "/T", "/F"],
            capture_output=True,
            check=False,
            timeout=10,
        )
        stdout, stderr = parent.communicate(timeout=10)
        pytest.fail(
            "worker startup hung while the parent's stdin was a pipe; "
            f"stdout={stdout!r}; stderr={stderr!r}"
        )

    assert parent.returncode == 0, (
        f"child process failed with exit code {parent.returncode}; "
        f"stdout={stdout!r}; stderr={stderr!r}"
    )
