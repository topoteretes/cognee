"""Decide API mode before anything imports ``cognee``.

Any ``from cognee.<x> import ...`` runs ``cognee/__init__.py``, which loads the
whole SDK. API mode only forwards HTTP calls, so it needs none of it, and the
import dominated start-up (33.9 s cold on macOS, past Claude Desktop's 60 s
``initialize`` limit on a bad day). ``_deps`` reads ``API_MODE`` to pick light
stand-ins; see FR-0016.

The rule mirrors ``--api-url`` in ``server.main()``: set on the command line or
through ``COGNEE_BASE_URL``. ``--serve-url`` alone stays direct, because that
path calls ``cognee.serve``.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Mapping, Sequence


def api_mode_requested(argv: Sequence[str], environ: Mapping[str, str]) -> bool:
    """True when ``argv`` or ``environ`` gives an API URL."""
    # allow_abbrev=False: a prefix like --api would be accepted by the real
    # parser but not here. That errs toward direct mode, which is only slower.
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--api-url", default=environ.get("COGNEE_BASE_URL"))
    known, _ = parser.parse_known_args(list(argv))
    return bool(known.api_url)


API_MODE = api_mode_requested(sys.argv[1:], os.environ)
