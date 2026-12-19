"""The failure-reason table: the nine reasons, the key table and the function that picks one."""

import ast
import inspect
import re
from pathlib import Path
from typing import get_args
from unittest.mock import MagicMock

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
DOCS = REPO_ROOT / "docs" / "integration-sync-progress.md"

# The documented priority, written here and not read from the code under test.
DOCUMENTED_ORDER = (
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

KEY = re.compile(r"failed_\w+")

# The files that build a key at run time as ``f"failed_{reason}"``, by path from the repository
# root, and every suffix those builders produce (read from each connector's cut or failure
# reason, not guessed). A builder in any other file fails the test below.
FILES_WITH_A_DYNAMIC_BUILDER = {
    "cognee/tasks/ingestion/connectors/apollo.py",
    "cognee/tasks/ingestion/connectors/asana.py",
    "cognee/tasks/ingestion/connectors/dropbox.py",
    "cognee/tasks/ingestion/connectors/google_calendar.py",
    "cognee/tasks/ingestion/connectors/google_drive.py",
    "cognee/tasks/ingestion/connectors/granola.py",
    "cognee/tasks/ingestion/connectors/linear.py",
    "cognee/tasks/ingestion/connectors/slack.py",
    "cognee/tasks/ingestion/connectors/vercel.py",
    "cognee-connectors/connectors/apollo/cognee_connector_apollo/source.py",
    "cognee-connectors/connectors/asana/cognee_connector_asana/source.py",
    "cognee-connectors/connectors/dropbox/cognee_connector_dropbox/source.py",
    "cognee-connectors/connectors/google-calendar/cognee_connector_google_calendar/source.py",
    "cognee-connectors/connectors/google-drive/cognee_connector_google_drive/source.py",
    "cognee-connectors/connectors/linear/cognee_connector_linear/source.py",
    "cognee-connectors/connectors/slack/cognee_connector_slack/source.py",
    "cognee-connectors/connectors/vercel/cognee_connector_vercel/source.py",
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


def _connector_sources() -> list[Path]:
    """Every Python file of the in-tree connectors, the host integration modules and the
    packaged connectors (their ``cognee_host`` classifiers included). Tests and the packaged
    ``templates`` folder are not connector code."""
    return [
        path
        for root in (TREE_CONNECTORS, HOST_MODULES, PACKAGED_CONNECTORS)
        for path in sorted(root.rglob("*.py"))
        if {"tests", "templates"}.isdisjoint(path.relative_to(root).parts)
    ]


def _relative(path: Path) -> str:
    return path.relative_to(REPO_ROOT).as_posix()


def _parse(path: Path) -> ast.AST:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def test_the_nine_reasons_are_exactly_the_set():
    assert FAILURE_REASONS == DOCUMENTED_ORDER


# Every key and the reason it was given, written out so that moving a key to another reason
# is a visible decision in a diff and not only an edit of the table.
KEY_TO_REASON = {
    "failed_auth": "reconnect",
    "failed_reconnect": "reconnect",
    "failed_missing_scope": "reconnect",
    "failed_account": "reconnect",
    "failed_bot_mismatch": "reconnect",
    "failed_access": "access_blocked",
    "failed_conflict": "access_blocked",
    "failed_team_not_found": "selection_gone",
    "failed_folder_gone": "selection_gone",
    "failed_folder_not_found": "selection_gone",
    "failed_not_found": "selection_gone",
    "failed_channel_unavailable": "selection_gone",
    "failed_cap": "limit_reached",
    "failed_day_too_large": "limit_reached",
    "failed_thread_unreadable": "item_unreadable",
    "failed_content_extraction": "item_unreadable",
    "failed_export_too_large": "item_unreadable",
    "failed_unreadable": "item_unreadable",
    "failed_read": "item_unreadable",
    "failed_unavailable": "provider_unavailable",
    "failed_provider": "provider_unavailable",
    "failed_listing": "provider_unavailable",
    "failed_retry": "provider_unavailable",
    "failed_deletion_check": "provider_unavailable",
    "failed_channel_access": "provider_unavailable",
    "failed_response": "provider_unavailable",
    "failed_rate_limit": "rate_limited",
    "failed_budget": "catching_up",
    "failed_ingestion": "internal",
    "failed_unexpected": "internal",
    "failed_error": "internal",
    "failed_state": "internal",
    "failed_message_fetch": "internal",
    "failed_calendar_sync": "internal",
    "failed_loader_unavailable": "internal",
}


def test_every_key_has_the_reason_it_was_given():
    assert _REASON_BY_KEY == KEY_TO_REASON


def test_each_of_the_nine_reasons_has_a_key():
    assert set(_REASON_BY_KEY.values()) == set(FAILURE_REASONS)


# Calls whose string arguments only mention the prefix: a prefix test or a log line.
PREFIX_AND_LOG_CALLS = {
    "startswith", "endswith", "removeprefix", "removesuffix",
    "debug", "info", "warning", "error", "exception", "critical", "log",
}  # fmt: skip


def _is_str(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, str)


def _placeholder_fragments(tree: ast.AST) -> set[int]:
    """The ids of the fixed parts of every f-string that has a placeholder: ``failed_rate_`` in
    ``f"failed_rate_{x}"`` is the start of a key, not a key."""
    return {
        id(part)
        for node in ast.walk(tree)
        if isinstance(node, ast.JoinedStr)
        and any(isinstance(value, ast.FormattedValue) for value in node.values)
        for part in node.values
    }


def _only_mentions_the_prefix(tree: ast.AST) -> set[int]:
    """The ids of the strings that mention ``failed_`` without building or writing a key: a
    direct argument of a prefix test or a log call (also as the template of ``%`` or the fixed
    part of an f-string), and an operand of ``in``."""
    ids: set[int] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in PREFIX_AND_LOG_CALLS
        ):
            operands = []
            for arg in node.args:
                operands += arg.elts if isinstance(arg, ast.Tuple) else [arg]
                operands = [o.left if isinstance(o, ast.BinOp) else o for o in operands]
        elif isinstance(node, ast.Compare) and any(
            isinstance(op, (ast.In, ast.NotIn)) for op in node.ops
        ):
            operands = [node.left, *node.comparators]
        else:
            continue
        for operand in operands:
            parts = operand.values if isinstance(operand, ast.JoinedStr) else [operand]
            ids |= {id(part) for part in parts if _is_str(part)}
    return ids


def _literal_keys(tree: ast.AST) -> list[str]:
    """Every complete ``failed_*`` key written as a string or as a keyword argument name. A
    string that ends in an underscore, or is the fixed part of an f-string with a placeholder,
    is the start of a key and is found by ``_dynamic_builders`` instead."""
    fragments = _placeholder_fragments(tree)
    keys = []
    for node in ast.walk(tree):
        if _is_str(node) and id(node) not in fragments and not node.value.endswith("_"):
            keys.append(node.value)
        elif isinstance(node, ast.keyword) and node.arg:
            keys.append(node.arg)
    return [key for key in keys if KEY.fullmatch(key)]


def _dynamic_builders(tree: ast.AST) -> list[ast.Constant]:
    """Every string that starts like a key but is not a whole one: ``"failed_"`` held in a name,
    ``"failed_" + x``, ``"failed_%s" % x``, ``"failed_{}".format(x)``, ``"".join(["failed_", x])``
    and the fixed part of an f-string. Strings that only mention the prefix are left out."""
    fragments = _placeholder_fragments(tree)
    mentions = _only_mentions_the_prefix(tree)
    return [
        node
        for node in ast.walk(tree)
        if _is_str(node)
        and node.value.startswith("failed_")
        and id(node) not in mentions
        and (id(node) in fragments or node.value.endswith("_") or not KEY.fullmatch(node.value))
    ]


def test_every_literal_failed_key_in_the_connectors_has_a_reason():
    missing: dict[str, set[str]] = {}
    for path in _connector_sources():
        for key in _literal_keys(_parse(path)):
            if key not in _REASON_BY_KEY:
                missing.setdefault(key, set()).add(_relative(path))
    assert not missing, f"a failed_* key has no row in failure_reasons: {missing}"


def test_the_scan_reaches_the_host_classifiers():
    scanned = {_relative(path) for path in _connector_sources()}
    assert FILES_WITH_A_DYNAMIC_BUILDER <= scanned
    assert any("/cognee_host/" in path for path in scanned)
    assert "cognee/modules/integrations/slack/sync.py" in scanned


def test_every_dynamic_failed_key_builder_is_known():
    unknown = {
        _relative(path)
        for path in _connector_sources()
        if _dynamic_builders(_parse(path)) and _relative(path) not in FILES_WITH_A_DYNAMIC_BUILDER
    }
    assert not unknown, f"a new failed_{{...}} builder needs its suffixes in the table: {unknown}"
    assert {f"failed_{suffix}" for suffix in DYNAMIC_SUFFIXES} <= set(_REASON_BY_KEY)


# What a connector added later could write. The first row of each table is the shape the scan
# was built for; the others are the same thing written another way.
BUILDERS = {
    "f-string": 's[f"failed_{reason}"] += 1',
    "f-string with a longer prefix": 's[f"failed_rate_{reason}"] += 1',
    "concatenation": 's["failed_" + reason] += 1',
    "percent format": 's["failed_%s" % reason] += 1',
    "str.format": 's["failed_{}".format(reason)] += 1',
    "two placeholders": 's["failed_{}_{}".format(a, b)] += 1',
    "named placeholder": 's["failed_%(r)s" % d] += 1',
    "format_map": 's["failed_{r}".format_map(d)] += 1',
    "prefix held in a name": 'P = "failed_"\ns[P + reason] += 1',
    "prefix in an f-string": 'P = "failed_"\ns[f"{P}{reason}"] += 1',
    "join": 's["".join(["failed_", reason])] += 1',
    "longer prefix and concatenation": 's["failed_rate_" + reason] += 1',
    "f-string start that looks like a key": 's[f"failed_quota{n}"] += 1',
}
LITERAL_KEYS = {
    "string constant": 's["failed_quota"] += 1',
    "keyword argument": "stats.update(failed_quota=1)",
    "digit in the key": 's["failed_s3_read"] += 1',
    "capitals in the key": 's["failed_HTTP"] += 1',
    "f-string without a placeholder": 's["x"] = f"failed_quota"',
}

# Code that mentions the prefix but builds nothing and writes no key.
HARMLESS = {
    "startswith with a tuple": 'key.startswith(("failed_", "skipped_"))',
    "removeprefix": 'key.removeprefix("failed_")',
    "membership test": '"failed_" in key',
    "log text": 'logger.info("failed_ingestion for %s", x)',
    "f-string log text": 'logger.info(f"failed_count={n}")',
    "percent log text": 'logger.info("failed_items=%d" % n)',
}


@pytest.mark.parametrize("source", BUILDERS.values(), ids=BUILDERS.keys())
def test_a_dynamic_builder_in_a_new_file_is_found(source):
    tree = ast.parse(source)
    assert _dynamic_builders(tree), f"the scan does not see this builder: {source}"
    # The start of a builder is not a complete key, so the key scan leaves it alone.
    assert _literal_keys(tree) == []


@pytest.mark.parametrize("source", HARMLESS.values(), ids=HARMLESS.keys())
def test_code_that_only_mentions_the_prefix_is_not_a_key_or_a_builder(source):
    tree = ast.parse(source)
    assert _dynamic_builders(tree) == []
    assert _literal_keys(tree) == []


@pytest.mark.parametrize("source", LITERAL_KEYS.values(), ids=LITERAL_KEYS.keys())
def test_a_literal_key_in_a_new_file_is_found(source):
    assert _literal_keys(ast.parse(source)), f"the scan does not see this key: {source}"


def test_failure_reason_is_none_when_nothing_failed():
    assert failure_reason({}) is None
    assert failure_reason({"scanned": 4, "failed": 0, "failed_auth": 0}) is None


def test_failed_auth_is_reconnect():
    assert failure_reason({"failed": 1, "failed_auth": 1}) == "reconnect"


def test_only_retryable_auth_failures_do_not_require_reconnecting():
    assert failure_reason({"failed_auth": 2, "retryable_auth": 2}) == "provider_unavailable"
    assert failure_reason({"failed_auth": 2, "retryable_auth": 1}) == "reconnect"
    assert (
        failure_reason({"failed_auth": 1, "retryable_auth": 1, "failed_access": 1})
        == "access_blocked"
    )


def test_reconnect_wins_over_item_unreadable():
    counts = {"failed_unreadable": 9, "failed_auth": 1, "failed_rate_limit": 1}
    assert failure_reason(counts) == "reconnect"


def test_the_priority_order_is_the_documented_one():
    # One key per reason, in the documented order: each wins over every reason after it.
    key_for = {reason: keys[0] for reason, keys in failure_reasons._KEYS_BY_REASON.items()}
    for position, reason in enumerate(DOCUMENTED_ORDER):
        later = DOCUMENTED_ORDER[position + 1 :]
        counts = {key_for[r]: 1 for r in (reason, *later)}
        assert failure_reason(counts) == reason


def test_an_unlisted_failed_key_is_internal():
    assert failure_reason({"failed_a_key_nobody_wrote": 2}) == "internal"
    # `internal` is the last reason, so a classified failure next to it wins.
    assert (
        failure_reason({"failed_rate_limit": 1, "failed_a_key_nobody_wrote": 2}) == "rate_limited"
    )


def test_an_unlisted_failed_key_is_logged_once_with_its_name(monkeypatch):
    logger = MagicMock()
    monkeypatch.setattr(failure_reasons, "logger", logger)
    counts = {"failed_rate_limit": 1, "failed_b_key": 2, "failed_a_key": 1, "failed_zero": 0}
    assert failure_reason(counts) == "rate_limited"
    logger.warning.assert_called_once_with(
        "No failure reason row for %s; read as internal", ["failed_a_key", "failed_b_key"]
    )


def test_listed_keys_a_plain_failed_and_zero_counts_log_nothing(monkeypatch):
    logger = MagicMock()
    monkeypatch.setattr(failure_reasons, "logger", logger)
    failure_reason({"failed": 2, "failed_budget": 1})
    failure_reason({"failed": 2})
    failure_reason({"failed_a_key_nobody_wrote": 0})
    logger.warning.assert_not_called()


# A writer that counts every error of one call under one key reads as the cause its row names,
# and a specific key the host writes beside it must win over that row.
def test_a_slack_outage_in_the_channel_check_is_not_an_access_refusal():
    # slack/sync.py counts a 5xx, an unreachable Slack or an unusable answer here.
    assert failure_reason({"failed": 1, "failed_channel_access": 1}) == "provider_unavailable"
    assert (
        failure_reason({"failed": 1, "failed_channel_access": 1, "failed_rate_limit": 1})
        == "provider_unavailable"
    )


def test_a_gmail_rate_limit_beside_the_message_fetch_key_reads_rate_limited():
    # gmail.py counts every fetch error here, and the host adds failed_rate_limit for a 429.
    assert failure_reason({"failed": 1, "failed_message_fetch": 1}) == "internal"
    assert (
        failure_reason({"failed": 1, "failed_message_fetch": 1, "failed_rate_limit": 1})
        == "rate_limited"
    )


def test_a_plain_failed_count_is_internal():
    assert failure_reason({"failed": 1}) == "internal"
    assert failure_reason({"failed": 3}) == "internal"
    # A keyed failure names the cause, so the plain count adds nothing.
    assert failure_reason({"failed": 3, "failed_rate_limit": 1}) == "rate_limited"


# The counts are integers. A value that cannot be compared with 0 is our own data gone wrong, so
# it raises where it is read and is not read as zero. A plain ``failed`` is read only when no
# ``failed_*`` count is above zero.
NOT_COUNTS = {
    "keyed failure is None": {"failed_auth": None},
    "keyed failure is a string": {"failed_auth": "1"},
    "plain failed is None": {"failed": None},
    "plain failed is a string": {"failed": "1"},
}


@pytest.mark.parametrize("counts", NOT_COUNTS.values(), ids=NOT_COUNTS.keys())
def test_a_count_that_is_not_an_integer_raises(counts):
    with pytest.raises(TypeError):
        failure_reason(counts)


def test_the_docs_say_when_no_reason_is_returned():
    # A plain `failed` count gives `internal`, so "no reason" needs that count at zero too.
    assert failure_reason({"failed": 3}) == "internal"
    sentence = re.search(r"or `None` when ([^.:]*)[.:]", " ".join(DOCS.read_text().split()))
    assert sentence, "the docs no longer say when failure_reason returns None"
    assert "plain `failed`" in sentence.group(1), sentence.group(0)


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
        failure_reasons._build_reason_by_key()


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
