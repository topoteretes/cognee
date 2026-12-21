"""The Open Memory Protocol capability declaration of this store (RUNTIME.md 4.7)."""

from typing import Any

from cognee.modules.migration.cogx import COGX_VERSION
from cognee.modules.migration.omp import OMP_PROTOCOL_VERSION


def omp_info() -> dict[str, Any]:
    """What this store implements of the OMP runtime surface.

    Only what exists is declared. Of the six runtime calls Cognee offers
    ``lookup`` in the protocol's shape; its own ``remember``, ``recall`` and
    ``forget`` have other signatures and do not return the protocol's memory
    object, so they are declared ``false``, and so are ``observe`` and
    ``decorate``. No shared-memory or sync profile is claimed, so neither
    section is present. ``cogx_version`` is Cognee's own key: the version of
    the export payload this store reads and writes.
    """
    return {
        "protocol_version": OMP_PROTOCOL_VERSION,
        "runtime": {
            "calls": {
                "remember": False,
                "recall": False,
                "lookup": True,
                "forget": False,
                "observe": False,
                "decorate": False,
            },
            "bindings": ["http"],
        },
        "cogx_version": COGX_VERSION,
    }
