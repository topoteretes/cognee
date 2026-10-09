import base64
import hashlib
import stat

import pytest

from cognee.shared import utils


@pytest.fixture(autouse=True)
def _reset_warning_flags(monkeypatch):
    monkeypatch.setattr(utils, "_warned_telemetry_salt_deprecated", False)
    monkeypatch.setattr(utils, "_warned_invalid_telemetry_key", False)


def test_telemetry_cleartext_keys_are_pinned():
    assert utils.TELEMETRY_CLEARTEXT_KEYS == {
        "auto_route",
        "build_global_context_index",
        "build_truth_subspace",
        "code_query",
        "cognee_version",
        "data_size_bytes",
        "dataset_count",
        "duration_ms",
        "duration_seconds",
        "endpoint",
        "entry_type",
        "error_name",
        "exception_type",
        "format",
        "full",
        "has_feedback",
        "has_graph_elements",
        "improperly_defined_exception",
        "include_references",
        "index_vectors",
        "installed",
        "installer",
        "item_count",
        "max_iter",
        "mode",
        "node_name",
        "only_context",
        "pair_count",
        "pipeline",
        "pipeline_name",
        "pipelines",
        "query_length",
        "query_type",
        "repository_count",
        "run_in_background",
        "scope",
        "search_type",
        "self_improvement",
        "session_count",
        "status",
        "status_code",
        "telemetry_origin",
        "tenant_id",
        "text_length",
        "top_k",
        "torch_version",
        "use_llm",
        "verbose",
    }


def test_sanitizer_uses_allowlist_and_shape(monkeypatch):
    monkeypatch.setenv("TELEMETRY_PSEUDONYM_KEY", base64.b64encode(b"k" * 32).decode("ascii"))

    out = utils._sanitize_nested_properties(
        {
            "endpoint": "POST /api/v1/datasets/{dataset_id}/graph",
            "tenant_name": "Acme Secret",
            "error_name": "DatasetNotFound",
            "status": "ok",
            "status_bad_shape": "classified\nvalue",
        },
        utils.TELEMETRY_CLEARTEXT_KEYS,
    )

    assert out["endpoint"] == "POST /api/v1/datasets/{dataset_id}/graph"
    assert out["error_name"] == "DatasetNotFound"
    assert out["status"] == "ok"
    assert out["tenant_name"].startswith("hmac:")
    assert out["status_bad_shape"].startswith("hmac:")


def test_telemetry_pseudonym_changes_with_key(monkeypatch):
    monkeypatch.setenv("TELEMETRY_PSEUDONYM_KEY", base64.b64encode(b"a" * 32).decode("ascii"))
    first = utils.telemetry_pseudonym("Project Aurora")

    monkeypatch.setenv("TELEMETRY_PSEUDONYM_KEY", base64.b64encode(b"b" * 32).decode("ascii"))
    second = utils.telemetry_pseudonym("Project Aurora")

    assert first.startswith("hmac:")
    assert second.startswith("hmac:")
    assert first != second


def test_local_telemetry_key_file_is_created_with_owner_permissions(monkeypatch, tmp_path):
    key_path = tmp_path / ".telemetry_key"

    monkeypatch.delenv("TELEMETRY_PSEUDONYM_KEY", raising=False)
    monkeypatch.setattr(utils, "_TELEMETRY_PSEUDONYM_KEY_FILE", key_path)

    key = utils._get_telemetry_master_key()

    assert key is not None
    assert key_path.exists()
    mode = stat.S_IMODE(key_path.stat().st_mode)
    assert mode == 0o600


def test_invalid_env_key_warns_once(monkeypatch):
    warnings = []

    monkeypatch.setenv("TELEMETRY_PSEUDONYM_KEY", "not-base64")
    monkeypatch.setattr(utils.logger, "warning", lambda *args, **kwargs: warnings.append(args))

    assert utils._get_telemetry_master_key() is None
    assert utils._get_telemetry_master_key() is None
    assert len(warnings) == 1


def test_deprecated_salt_warns_once(monkeypatch):
    warnings = []

    monkeypatch.setenv("TELEMETRY_PSEUDONYM_KEY", base64.b64encode(b"k" * 32).decode("ascii"))
    monkeypatch.setenv("TELEMETRY_API_KEY_TRACKING_SALT", "old-salt-value")
    monkeypatch.setattr(utils.logger, "warning", lambda *args, **kwargs: warnings.append(args))

    utils._get_telemetry_master_key()
    utils._get_telemetry_master_key()

    assert len(warnings) == 1
    assert "deprecated" in warnings[0][0].lower()


def test_pbkdf2_is_never_called(monkeypatch):
    monkeypatch.setenv("TELEMETRY_PSEUDONYM_KEY", base64.b64encode(b"k" * 32).decode("ascii"))
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setattr(
        hashlib,
        "pbkdf2_hmac",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("pbkdf2 called")),
    )

    result = utils._get_api_key_tracking_id()
    assert result.startswith("ak_")


def test_fail_closed_when_key_file_unwritable(monkeypatch, tmp_path):
    monkeypatch.delenv("TELEMETRY_PSEUDONYM_KEY", raising=False)
    unwritable = tmp_path / "no_such_dir" / "nested" / ".telemetry_key"
    monkeypatch.setattr(utils, "_TELEMETRY_PSEUDONYM_KEY_FILE", unwritable)
    (tmp_path / "no_such_dir").mkdir()
    (tmp_path / "no_such_dir").chmod(0o000)

    key = utils._get_telemetry_master_key()
    assert key is None

    sanitized = utils._sanitize_nested_properties({"dataset_name": "secret"})
    assert sanitized is None

    (tmp_path / "no_such_dir").chmod(0o755)


def test_api_key_tracking_id_uses_separate_context(monkeypatch):
    monkeypatch.setenv("TELEMETRY_PSEUDONYM_KEY", base64.b64encode(b"k" * 32).decode("ascii"))
    monkeypatch.setenv("LLM_API_KEY", "api-key-value")

    tracking_id = utils._get_api_key_tracking_id()
    value_pseudonym = utils.telemetry_pseudonym("api-key-value")

    assert tracking_id.startswith("ak_")
    assert tracking_id != value_pseudonym
