"""Dataset names never leave the process in telemetry (SDK-739, SDK-775, FR-0001).

`Search API Endpoint Invoked` and `cognee.recall` carry the request's dataset
names under ``datasets``; `cognee.remember` / `cognee.forget` carry one under
``dataset_name`` and `cognee.push` / `cognee.export` under ``dataset``. Names
are user-chosen and descriptive, so `send_telemetry` replaces each one with a
keyed ``hmac:`` pseudonym; dataset ids pass through.
"""

import base64
from typing import Any

import pytest

from cognee.shared import utils

NAMES = ["acme-confidential", "patient_service_15f2f3f1"]
TEST_KEY = base64.b64encode(b"k" * 32).decode("ascii")


@pytest.fixture(autouse=True)
def _set_telemetry_key(monkeypatch):
    monkeypatch.setenv("TELEMETRY_PSEUDONYM_KEY", TEST_KEY)


def test_sanitizer_pseudonymizes_each_name_in_a_list():
    out = utils._sanitize_nested_properties(
        {"datasets": NAMES, "top_k": 5}, utils.TELEMETRY_CLEARTEXT_KEYS
    )

    assert out["datasets"] == [utils.telemetry_pseudonym(name) for name in NAMES]
    assert out["top_k"] == 5


def test_sanitizer_pseudonymizes_unapproved_string_lists_and_keeps_uuids():
    dataset_id = "3f2c9a10-6b7d-4c1e-9a2b-8d5e4f6a7b8c"
    out = utils._sanitize_nested_properties(
        {
            "datasets": NAMES[0],
            "dataset_ids": [dataset_id, "not-a-sanitized-key"],
            "nested": {"datasets": NAMES},
        },
        utils.TELEMETRY_CLEARTEXT_KEYS,
    )

    assert out["datasets"] == utils.telemetry_pseudonym(NAMES[0])
    assert out["dataset_ids"][0] == dataset_id
    assert out["dataset_ids"][1].startswith("hmac:")
    assert out["nested"]["datasets"] == [utils.telemetry_pseudonym(name) for name in NAMES]


def test_sanitizer_keeps_non_string_list_elements():
    out = utils._sanitize_nested_properties({"datasets": [None, 3]}, utils.TELEMETRY_CLEARTEXT_KEYS)

    assert out["datasets"] == [None, 3]


def test_sanitizer_passes_dataset_ids_through_and_fingerprints_names():
    """The datasets status events put dataset UUIDs under the same key; ids are not content."""
    dataset_id = "3f2c9a10-6b7d-4c1e-9a2b-8d5e4f6a7b8c"

    out = utils._sanitize_nested_properties(
        {"datasets": [dataset_id, NAMES[0]]}, utils.TELEMETRY_CLEARTEXT_KEYS
    )

    pseudonym = utils.telemetry_pseudonym(NAMES[0])
    assert out["datasets"] == [dataset_id, pseudonym]
    assert pseudonym.startswith("hmac:")
    assert not dataset_id.startswith("hmac:")


def test_sanitizer_passes_uuid_shaped_string_value_through():
    session_id = "3f2c9a10-6b7d-4c1e-9a2b-8d5e4f6a7b8c"

    out = utils._sanitize_nested_properties(
        {"session_id": session_id}, utils.TELEMETRY_CLEARTEXT_KEYS
    )

    assert out["session_id"] == session_id


@pytest.mark.asyncio
@pytest.mark.parametrize("event_name", ["Search API Endpoint Invoked", "cognee.recall"])
async def test_send_telemetry_ships_fingerprints_not_names(monkeypatch, event_name):
    payloads: list[dict[str, Any]] = []

    monkeypatch.setenv("ENV", "prod")
    monkeypatch.delenv("TELEMETRY_DISABLED", raising=False)
    monkeypatch.setattr(utils._telemetry_sender, "enqueue", payloads.append)
    monkeypatch.setattr(utils, "get_anonymous_id", lambda: "anon")
    monkeypatch.setattr(utils, "get_persistent_id", lambda: "persistent")

    utils.send_telemetry(event_name, None, additional_properties={"datasets": NAMES})

    assert len(payloads) == 1
    assert payloads[0]["properties"]["datasets"] == [
        utils.telemetry_pseudonym(name) for name in NAMES
    ]
    for name in NAMES:
        assert name not in repr(payloads[0])


def test_sanitizer_masks_a_single_dataset_name_and_passes_an_id_through():
    """remember/forget send ``dataset_name``, push/export send ``dataset`` — the
    live 1.6.0 payloads carried both in clear. Same rule as the ``datasets`` list."""
    dataset_id = "3f2c9a10-6b7d-4c1e-9a2b-8d5e4f6a7b8c"

    out = utils._sanitize_nested_properties(
        {"dataset_name": NAMES[0], "dataset": dataset_id, "dataset_id": dataset_id},
        utils.TELEMETRY_CLEARTEXT_KEYS,
    )

    assert out["dataset_name"] == utils.telemetry_pseudonym(NAMES[0])
    assert out["dataset"] == dataset_id
    assert out["dataset_id"] == dataset_id


def test_sanitizer_pseudonymizes_an_empty_dataset_name_like_any_other_string():
    """forget() sends ``""`` when no dataset was given. Unlike upstream, which keeps it empty,
    the fork's sanitizer pseudonymizes every non-allowlisted string; a constant keyed value
    reveals nothing."""
    out = utils._sanitize_nested_properties({"dataset_name": ""}, utils.TELEMETRY_CLEARTEXT_KEYS)

    assert out["dataset_name"] == utils.telemetry_pseudonym("")


@pytest.mark.parametrize(
    ("event_name", "key"),
    [
        ("cognee.remember", "dataset_name"),
        ("cognee.forget", "dataset_name"),
        ("cognee.push", "dataset"),
    ],
)
def test_send_telemetry_ships_a_pseudonym_for_a_single_dataset_name(monkeypatch, event_name, key):
    payloads: list[dict[str, Any]] = []

    monkeypatch.setenv("ENV", "prod")
    monkeypatch.delenv("TELEMETRY_DISABLED", raising=False)
    monkeypatch.setattr(utils._telemetry_sender, "enqueue", payloads.append)
    monkeypatch.setattr(utils, "get_anonymous_id", lambda: "anon")
    monkeypatch.setattr(utils, "get_persistent_id", lambda: "persistent")

    utils.send_telemetry(event_name, None, additional_properties={key: NAMES[0]})

    assert payloads[0]["properties"][key] == utils.telemetry_pseudonym(NAMES[0])
    assert NAMES[0] not in repr(payloads[0])
