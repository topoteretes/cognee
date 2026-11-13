from __future__ import annotations

import http.client
import importlib.util
import sys
import types
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[4]
TEAM_DIR = REPO_ROOT / "distributed" / "deploy" / "team"
SCRIPT_PATH = TEAM_DIR / "cognee_team.py"
COMPOSE_PATH = TEAM_DIR / "docker-compose.yml"


def load_team_module() -> types.ModuleType:
    # The script imports keyring at module level; stub it when the test env lacks it.
    try:
        import keyring
    except ImportError:
        keyring_stub = types.ModuleType("keyring")
        keyring_stub.errors = types.ModuleType("keyring.errors")  # type: ignore[attr-defined]
        keyring_stub.errors.KeyringError = Exception  # type: ignore[attr-defined]
        sys.modules["keyring"] = keyring_stub
        sys.modules["keyring.errors"] = keyring_stub.errors  # type: ignore[attr-defined]

    spec = importlib.util.spec_from_file_location("cognee_team_under_test", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


team = load_team_module()

GOOD_SECRETS = {
    "API_KEY_HASH_SALT": "a-long-random-salt",
    "DEFAULT_USER_PASSWORD": "a-long-pass",
    "FASTAPI_USERS_JWT_SECRET": "a-long-jwt-secret",
    "FASTAPI_USERS_RESET_PASSWORD_TOKEN_SECRET": "a-long-reset-secret",
    "FASTAPI_USERS_VERIFICATION_TOKEN_SECRET": "a-long-verification-secret",
}


def good_env() -> dict[str, str]:
    env = {
        "REQUIRE_AUTHENTICATION": "true",
        "ENABLE_BACKEND_ACCESS_CONTROL": "true",
        "HASH_API_KEY": "true",
        "JWT_LIFETIME_SECONDS": "900",
        "COGNEE_ALLOWED_LOCAL_FILE_ROOTS": "/sources",
        "COGNEE_STRICT_INGEST_PATHS": "true",
        "CORS_ALLOWED_ORIGINS": "http://127.0.0.1:3000",
        "ALLOWED_HOSTS": "localhost,127.0.0.1,[::1],cognee",
        "EMBEDDING_PROVIDER": "fastembed",
        "EMBEDDING_MODEL": "BAAI/bge-small-en-v1.5",
        "STRUCTURED_OUTPUT_FRAMEWORK": "litellm_native",
        "GRAPH_EXTRACTOR": "auto",
        "ALLOW_CYPHER_QUERY": "false",
        "TELEMETRY_DISABLED": "1",
        "FALLBACK_LLM_PROVIDER": "",
        "FALLBACK_LLM_MODEL": "",
    }
    env.update(GOOD_SECRETS)
    return env


PINNED_KEYS = [key for key in good_env() if key not in GOOD_SECRETS]
WRONG_VALUES = {
    "REQUIRE_AUTHENTICATION": "false",
    "ENABLE_BACKEND_ACCESS_CONTROL": "false",
    "HASH_API_KEY": "false",
    "JWT_LIFETIME_SECONDS": "3600",
    "COGNEE_ALLOWED_LOCAL_FILE_ROOTS": "/",
    "COGNEE_STRICT_INGEST_PATHS": "false",
    "CORS_ALLOWED_ORIGINS": "*",
    "ALLOWED_HOSTS": "*",
    "EMBEDDING_PROVIDER": "openai",
    "EMBEDDING_MODEL": "some/other-model",
    "STRUCTURED_OUTPUT_FRAMEWORK": "instructor",
    "GRAPH_EXTRACTOR": "llm",
    "ALLOW_CYPHER_QUERY": "true",
    "TELEMETRY_DISABLED": "0",
    "FALLBACK_LLM_PROVIDER": "openai",
    "FALLBACK_LLM_MODEL": "gpt-x",
}


def test_every_pin_has_a_wrong_value_in_this_test() -> None:
    assert sorted(WRONG_VALUES) == sorted(PINNED_KEYS)


def test_good_environment_has_no_mismatches() -> None:
    assert team.collect_pin_mismatches(good_env()) == []


@pytest.mark.parametrize("key", PINNED_KEYS)
def test_changing_one_pin_is_reported_by_name(key: str) -> None:
    env = good_env()
    env[key] = WRONG_VALUES[key]

    mismatches = team.collect_pin_mismatches(env)

    assert len(mismatches) == 1
    assert mismatches[0].startswith(key)


@pytest.mark.parametrize("key", PINNED_KEYS)
def test_a_missing_pin_is_reported(key: str) -> None:
    env = good_env()
    del env[key]

    mismatches = team.collect_pin_mismatches(env)

    # A pin that is meant to be empty is allowed to be absent.
    if good_env()[key] == "":
        assert mismatches == []
    else:
        assert any(item.startswith(key) for item in mismatches)


@pytest.mark.parametrize("secret_key", sorted(GOOD_SECRETS))
@pytest.mark.parametrize("bad_value", ["", "cognee-api-key-v1", "default_password"])
def test_empty_or_published_default_secret_is_reported_without_echoing_it(
    secret_key: str, bad_value: str
) -> None:
    env = good_env()
    env[secret_key] = bad_value

    mismatches = team.collect_pin_mismatches(env)

    assert len(mismatches) == 1
    assert secret_key in mismatches[0]
    assert bad_value == "" or bad_value not in mismatches[0]


def test_an_empty_jwt_lifetime_is_reported() -> None:
    env = good_env()
    env["JWT_LIFETIME_SECONDS"] = ""

    mismatches = team.collect_pin_mismatches(env)

    assert len(mismatches) == 1
    assert mismatches[0].startswith("JWT_LIFETIME_SECONDS")


def test_real_secret_values_are_never_echoed() -> None:
    env = good_env()
    env["HASH_API_KEY"] = "false"

    mismatches = team.collect_pin_mismatches(env)
    for secret_value in GOOD_SECRETS.values():
        assert all(secret_value not in item for item in mismatches)


def test_compose_runtime_env_injects_every_auth_signing_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requested: dict[str, int | None] = {}

    def fake_keyring_value(key_name: str, num_bytes: int = 24) -> str:
        requested[key_name] = num_bytes
        return f"value-for-{key_name}"

    monkeypatch.setattr(team, "get_or_create_keyring_value", fake_keyring_value)

    runtime_env = team.compose_runtime_env()

    for secret_name in team.AUTH_SIGNING_SECRETS:
        assert runtime_env[secret_name] == f"value-for-{secret_name}"
        assert requested[secret_name] == 64


def test_check_pins_agree_with_the_literal_values_in_the_compose_file() -> None:
    compose: dict[str, Any] = yaml.safe_load(COMPOSE_PATH.read_text(encoding="utf-8"))
    compose_env = compose["services"]["cognee"]["environment"]

    for key in PINNED_KEYS:
        assert str(compose_env.get(key) or "") == good_env()[key], key


def test_key_with_unapproved_provider_is_reported() -> None:
    env = {"LLM_API_KEY": "not-a-real-key", "LLM_PROVIDER": "openai"}

    mismatches = team.collect_llm_provider_mismatches({}, env)

    assert mismatches == ["LLM provider 'openai' is not approved for key-bearing operation."]


def test_key_with_approved_provider_and_no_key_are_accepted() -> None:
    assert (
        team.collect_llm_provider_mismatches({}, {"LLM_API_KEY": "x", "LLM_PROVIDER": "anthropic"})
        == []
    )
    assert (
        team.collect_llm_provider_mismatches({}, {"LLM_API_KEY": "", "LLM_PROVIDER": "openai"})
        == []
    )


class _HealthyResponse:
    status = 200


@pytest.mark.parametrize(
    "startup_error",
    [
        http.client.RemoteDisconnected("Remote end closed connection without response"),
        ConnectionResetError("reset"),
        TimeoutError("timed out"),
    ],
)
def test_wait_for_health_retries_while_the_container_is_starting(
    monkeypatch: pytest.MonkeyPatch, startup_error: Exception
) -> None:
    attempts: list[int] = []

    def fake_urlopen(*_: object, **__: object) -> nullcontext[_HealthyResponse]:
        attempts.append(1)
        if len(attempts) == 1:
            raise startup_error
        return nullcontext(_HealthyResponse())

    monkeypatch.setattr(team, "urlopen", fake_urlopen)
    monkeypatch.setattr(team.time, "sleep", lambda _: None)

    team.wait_for_health(http_port=8000, timeout_seconds=30)

    assert len(attempts) == 2


def test_wait_for_health_gives_up_after_the_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts: list[int] = []
    clock = iter(range(1000))

    def always_drops(*_: object, **__: object) -> None:
        attempts.append(1)
        raise http.client.RemoteDisconnected("dropped")

    monkeypatch.setattr(team, "urlopen", always_drops)
    monkeypatch.setattr(team.time, "sleep", lambda _: None)
    monkeypatch.setattr(team.time, "time", lambda: next(clock))

    with pytest.raises(team.TeamDeployError, match="did not become healthy"):
        team.wait_for_health(http_port=8000, timeout_seconds=3)

    assert attempts
