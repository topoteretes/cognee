"""Which enola binary the parity tests hold cognee against.

The parity tests compare what cognee answers with what the enola binary
answers. By default that is the binary the environment pins (the ``enola-cli``
wheel next to the interpreter). ``ENOLA_PARITY_BINARY`` names another one, so
the same tests can run against a newer release and report where it drifts.
"""

import os
from pathlib import Path

from cognee.tasks.code_graph.enola import EnolaNotInstalledError, find_enola_binary

PARITY_BINARY_VARIABLE = "ENOLA_PARITY_BINARY"


def enola_available() -> bool:
    """Whether there is a binary to run the parity tests against."""
    if os.environ.get(PARITY_BINARY_VARIABLE):
        return True
    try:
        find_enola_binary()
        return True
    except EnolaNotInstalledError:
        return False


def use_parity_enola(monkeypatch, tmp_path: Path) -> None:
    """Point cognee at the parity binary and enola's home at a directory of the test.

    ``ENOLA_PATH`` is what ``find_enola_binary`` reads first: set to
    ``ENOLA_PARITY_BINARY`` when that is given, removed otherwise so the pinned
    binary answers whatever the developer's shell exports.
    """
    binary = os.environ.get(PARITY_BINARY_VARIABLE)
    if binary:
        monkeypatch.setenv("ENOLA_PATH", binary)
    else:
        monkeypatch.delenv("ENOLA_PATH", raising=False)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
