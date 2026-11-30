"""The failure-reason table: the nine reasons, the key table and the function that picks one."""

import ast
import inspect
import re
from pathlib import Path
from typing import get_args

import pytest

from cognee.modules.integrations import failure_reasons
from cognee.modules.integrations.failure_reasons import (
    _REASON_BY_KEY,
    FAILURE_REASONS,
    failure_reason,
)
from cognee.modules.integrations.sync_progress import SyncReason

REPO_ROOT = Path(__file__).resolve().parents[5]
TREE_CONNECTORS = REPO_ROOT / "cognee" / "tasks" / "ingestion" / "connectors"
HOST_MODULES = REPO_ROOT / "cognee" / "modules" / "integrations"
PACKAGED_CONNECTORS = REPO_ROOT / "cognee-connectors" / "connectors"

KEY = re.compile(r"failed_[a-z_]+")

# The connectors that build a key at run time as ``f"failed_{reason}"``, and every suffix those
# builders produce (read from each connector's cut or failure reason, not guessed).
CONNECTORS_WITH_A_DYNAMIC_BUILDER = {
    "apollo",
    "asana",
    "dropbox",
    "google_calendar",
    "google_drive",
    "granola",
    "linear",
    "slack",
    "vercel",
}
DYNAMIC_SUFFIXES = {
    "auth",
    "budget",
    "rate_limit",
    "unavailable",
    "access",
    "listing",
    "calendar_sync",
}


def _connector_sources() -> list[tuple[str, Path]]:
    """(connector name, file) for the in-tree connectors, the host sync modules and the
    packaged copies. The packaged ``templates`` folder is not a connector."""
    sources = [(path.stem, path) for path in sorted(TREE_CONNECTORS.glob("*.py"))]
    sources += [(path.parent.name, path) for path in sorted(HOST_MODULES.glob("*/sync.py"))]
    for directory in sorted(PACKAGED_CONNECTORS.iterdir()):
        name = directory.name.replace("-", "_")
        for path in sorted(directory.rglob("source.py")):
            if {"tests", "templates"}.isdisjoint(path.parts):
                sources.append((name, path))
    return sources


def _parse(path: Path) -> ast.AST:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def test_the_nine_reasons_are_exactly_the_set():
    assert FAILURE_REASONS == (
        "reconnect",
        "access_blocked",
        "selection_gone",
        "limit_reached",
        "item_unreadable",
        "provider_unavailable",
        "rate_limited",
        "catching_up",
        "internal",
    )


def test_each_of_the_nine_reasons_has_a_key():
    assert set(_REASON_BY_KEY.values()) == set(FAILURE_REASONS)


def test_every_literal_failed_key_in_the_connectors_has_a_reason():
    missing: dict[str, set[str]] = {}
    for name, path in _connector_sources():
        for node in ast.walk(_parse(path)):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and KEY.fullmatch(node.value)
                and node.value not in _REASON_BY_KEY
            ):
                missing.setdefault(node.value, set()).add(f"{name}:{path.name}")
    assert not missing, f"a failed_* key has no row in failure_reasons: {missing}"


def test_every_dynamic_failed_key_builder_is_known():
    unknown = set()
    for name, path in _connector_sources():
        for node in ast.walk(_parse(path)):
            if (
                isinstance(node, ast.JoinedStr)
                and node.values
                and isinstance(node.values[0], ast.Constant)
                and node.values[0].value == "failed_"
                and name not in CONNECTORS_WITH_A_DYNAMIC_BUILDER
            ):
                unknown.add(f"{name}:{path}")
    assert not unknown, f"a new failed_{{...}} builder needs its suffixes in the table: {unknown}"
    assert {f"failed_{suffix}" for suffix in DYNAMIC_SUFFIXES} <= set(_REASON_BY_KEY)


def test_failure_reason_is_none_when_nothing_failed():
    assert failure_reason({}) is None
    assert failure_reason({"scanned": 4, "failed": 0, "failed_auth": 0}) is None


def test_failed_auth_is_reconnect():
    assert failure_reason({"failed": 1, "failed_auth": 1}) == "reconnect"


def test_reconnect_wins_over_item_unreadable():
    counts = {"failed_unreadable": 9, "failed_auth": 1, "failed_rate_limit": 1}
    assert failure_reason(counts) == "reconnect"


def test_the_priority_order_is_the_documented_one():
    # One key per reason, in the documented order: each wins over every reason after it.
    key_for = {reason: keys[0] for reason, keys in failure_reasons._KEYS_BY_REASON.items()}
    for position, reason in enumerate(FAILURE_REASONS):
        later = FAILURE_REASONS[position + 1 :]
        counts = {key_for[r]: 1 for r in (reason, *later)}
        assert failure_reason(counts) == reason


def test_an_unlisted_failed_key_is_internal():
    assert failure_reason({"failed_a_key_nobody_wrote": 2}) == "internal"
    # `internal` is the last reason, so a classified failure next to it wins.
    assert (
        failure_reason({"failed_rate_limit": 1, "failed_a_key_nobody_wrote": 2}) == "rate_limited"
    )


def test_a_plain_failed_count_is_internal():
    assert failure_reason({"failed": 3}) == "internal"
    # A keyed failure names the cause, so the plain count adds nothing.
    assert failure_reason({"failed": 3, "failed_rate_limit": 1}) == "rate_limited"


def test_failure_reason_returns_a_plain_string():
    assert type(failure_reason({"failed_budget": 1})) is str


def test_failure_reason_is_importable_from_ingestion():
    from cognee.modules.integrations import ingestion

    assert ingestion.failure_reason is failure_reason
    assert ingestion.FAILURE_REASONS is FAILURE_REASONS
    assert ingestion.FailureReason is failure_reasons.FailureReason


def test_failure_reason_lives_in_its_own_module():
    assert failure_reason.__module__ == "cognee.modules.integrations.failure_reasons"


def test_failure_reason_takes_only_counts():
    assert list(inspect.signature(failure_reason).parameters) == ["counts"]


def test_failure_reasons_module_has_one_public_function():
    public = [
        name
        for name, member in vars(failure_reasons).items()
        if inspect.isfunction(member)
        and member.__module__ == failure_reasons.__name__
        and not name.startswith("_")
    ]
    assert public == ["failure_reason"]


def test_a_key_cannot_have_two_reasons(monkeypatch):
    monkeypatch.setitem(
        failure_reasons._KEYS_BY_REASON,
        "internal",
        (*failure_reasons._KEYS_BY_REASON["internal"], "failed_auth"),
    )
    with pytest.raises(ValueError, match="failed_auth"):
        failure_reasons._reason_by_key()


def test_sync_reason_values_are_unchanged():
    assert get_args(SyncReason) == (
        "rate_limited",
        "waiting_for_worker",
        "waiting_for_lock",
        "resource_limit",
        "provider_error",
        "processing_error",
        "cancelled",
        "connection_changed",
        "incomplete",
        "outbound_http_disabled",
    )
