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
    # A stub installed by an earlier-loaded deploy test module may lack these.
    _kr = sys.modules["keyring"]
    if not hasattr(_kr, "get_password"):
        _kr.get_password = lambda *a, **k: None  # type: ignore[attr-defined]
    if not hasattr(_kr, "set_password"):
        _kr.set_password = lambda *a, **k: None  # type: ignore[attr-defined]

    spec = importlib.util.spec_from_file_location("cognee_team_under_test", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


team = load_team_module()

GOOD_SECRETS = {
    "INTEGRATION_CREDENTIALS_KEY": "a-long-credentials-key",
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
        "JWT_LIFETIME_SECONDS": "518400",
        "COGNEE_ALLOWED_LOCAL_FILE_ROOTS": "/sources",
        "COGNEE_STRICT_INGEST_PATHS": "true",
        "COGNEE_DOCUMENTS_ONLY": "true",
        "COGNEE_INGEST_PREFLIGHT": "gitleaks",
        "INTEGRATIONS_SYNC_SCHEDULER_ENABLED": "true",
        "ACCEPT_LOCAL_FILE_PATH": "true",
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
    "COGNEE_DOCUMENTS_ONLY": "false",
    "COGNEE_INGEST_PREFLIGHT": "none",
    "INTEGRATIONS_SYNC_SCHEDULER_ENABLED": "false",
    "ACCEPT_LOCAL_FILE_PATH": "false",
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


def test_ladybug_capacity_check_reports_undersized_pool(tmp_path: Path) -> None:
    graph_dir = tmp_path / "01a2cec4.lbug"
    graph_dir.mkdir()
    (graph_dir / "data.mdb").write_bytes(b"x" * 100)

    mismatches = team.collect_ladybug_capacity_mismatches(tmp_path, 50)

    assert len(mismatches) == 1
    assert str(graph_dir) in mismatches[0]
    assert "100 bytes" in mismatches[0]
    assert "50 bytes" in mismatches[0]


def test_ladybug_capacity_check_accepts_sufficient_pool(tmp_path: Path) -> None:
    graph_dir = tmp_path / "01a2cec4.lbug"
    graph_dir.mkdir()
    (graph_dir / "data.mdb").write_bytes(b"x" * 100)

    assert team.collect_ladybug_capacity_mismatches(tmp_path, 200) == []
    assert team.ladybug_directory_size(graph_dir) == 100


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


# --- FR-0020: explicit team image, precedence, persistence, teardown ------------------------


@pytest.fixture
def image_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    env_file = tmp_path / ".env"
    monkeypatch.setattr(team, "ENV_FILE", env_file)
    monkeypatch.delenv("COGNEE_IMAGE", raising=False)
    return env_file


def test_image_resolution_prefers_flag_then_environment_then_env_file(
    image_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    image_env.write_text("COGNEE_IMAGE=from-file:1\n", encoding="utf-8")
    assert team.resolve_image(None) == "from-file:1"

    monkeypatch.setenv("COGNEE_IMAGE", "from-env:2")
    assert team.resolve_image(None) == "from-env:2"
    assert team.resolve_image("from-flag:3") == "from-flag:3"


def test_image_resolution_ignores_blank_values(
    image_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    image_env.write_text("COGNEE_IMAGE=\n", encoding="utf-8")
    monkeypatch.setenv("COGNEE_IMAGE", "   ")

    assert team.resolve_image("") is None


def test_image_with_whitespace_is_rejected_so_it_cannot_inject_env_lines(
    image_env: Path,
) -> None:
    with pytest.raises(team.TeamDeployError):
        team.resolve_image("cognee-team:dev\nFASTAPI_USERS_JWT_SECRET=x")


def test_require_image_raises_with_build_and_flag_guidance(image_env: Path) -> None:
    with pytest.raises(team.TeamDeployError) as excinfo:
        team.require_image(None)

    assert "docker build" in str(excinfo.value)
    assert "--image" in str(excinfo.value)


def test_write_env_file_persists_the_image_in_stable_order_without_secrets(
    tmp_path: Path,
) -> None:
    env_file = tmp_path / ".env"
    team.write_env_file(env_file, {"ENV": "team", "COGNEE_IMAGE": "cognee-team:dev"})

    lines = env_file.read_text(encoding="utf-8").splitlines()
    keys = [line.split("=", 1)[0] for line in lines if "=" in line]

    assert "COGNEE_IMAGE=cognee-team:dev" in lines
    assert keys[:2] == ["ENV", "COGNEE_IMAGE"]
    assert not any(secret in "\n".join(lines) for secret in team.AUTH_SIGNING_SECRETS)
    assert "DEFAULT_USER_PASSWORD" not in "\n".join(lines)


def test_env_file_round_trips_a_windows_style_path(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    windows_path = "C:\\Users\\dev\\.cognee\\team-local\\system"
    team.write_env_file(env_file, {"COGNEE_SYSTEM_DIR": windows_path})

    assert team.parse_env_file(env_file)["COGNEE_SYSTEM_DIR"] == windows_path


class _Completed:
    def __init__(self, returncode: int = 0, stderr: str = "") -> None:
        self.returncode = returncode
        self.stderr = stderr
        self.stdout = ""


@pytest.fixture
def stubbed_up(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, image_env: Path) -> dict[str, Any]:
    source = tmp_path / "docs"
    source.mkdir()
    calls: dict[str, Any] = {"compose": [], "source": str(source)}

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(team, "get_or_create_keyring_value", lambda *a, **k: "kr-value")
    monkeypatch.setattr(team, "ensure_docker_running", lambda: None)
    monkeypatch.setattr(team, "wait_for_health", lambda **_: None)

    def fake_compose(args: list[str], env: dict[str, str], capture_output: bool = False):
        calls["compose"].append((args, dict(env)))
        return _Completed()

    monkeypatch.setattr(team, "run_compose", fake_compose)
    return calls


def _up_args(source: str, image: str | None, no_ui: bool = True) -> Any:
    return types.SimpleNamespace(
        sources=[source],
        env_name="team-local",
        http_port=8000,
        debug_port=5678,
        with_ui=False,
        no_ui=no_ui,
        skip_check=True,
        timeout_seconds=1,
        image=image,
    )


def test_up_with_image_flag_persists_it_and_pins_it_for_compose(
    stubbed_up: dict[str, Any], image_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("COGNEE_IMAGE", "stale-shell:1")

    team.command_up(_up_args(stubbed_up["source"], "cognee-team:dev"))

    assert team.parse_env_file(image_env)["COGNEE_IMAGE"] == "cognee-team:dev"
    args, env = stubbed_up["compose"][0]
    assert args == ["up", "-d", "cognee"]
    assert env["COGNEE_IMAGE"] == "cognee-team:dev"
    assert team.TEARDOWN_PLACEHOLDER_IMAGE not in env.values()


def test_up_without_any_image_fails_before_compose_and_before_writing_env(
    stubbed_up: dict[str, Any], image_env: Path
) -> None:
    with pytest.raises(team.TeamDeployError):
        team.command_up(_up_args(stubbed_up["source"], None))

    assert stubbed_up["compose"] == []
    assert not image_env.exists()


def test_up_reuses_the_image_saved_in_a_previous_env_file(
    stubbed_up: dict[str, Any], image_env: Path
) -> None:
    image_env.write_text("COGNEE_IMAGE=saved:7\n", encoding="utf-8")

    team.command_up(_up_args(stubbed_up["source"], None))

    assert stubbed_up["compose"][0][1]["COGNEE_IMAGE"] == "saved:7"
    assert team.parse_env_file(image_env)["COGNEE_IMAGE"] == "saved:7"


def test_down_succeeds_with_no_image_by_using_the_teardown_placeholder(
    stubbed_up: dict[str, Any], image_env: Path
) -> None:
    team.command_down(types.SimpleNamespace())

    args, env = stubbed_up["compose"][0]
    assert args == ["down", "--remove-orphans"]
    assert env["COGNEE_IMAGE"] == team.TEARDOWN_PLACEHOLDER_IMAGE


def test_down_prefers_a_real_image_over_the_placeholder(
    stubbed_up: dict[str, Any], image_env: Path
) -> None:
    image_env.write_text("COGNEE_IMAGE=saved:7\n", encoding="utf-8")

    team.command_down(types.SimpleNamespace())

    assert stubbed_up["compose"][0][1]["COGNEE_IMAGE"] == "saved:7"


def test_build_parser_accepts_image_on_up_only() -> None:
    parser = team.build_parser()

    assert parser.parse_args(["up", "--image", "cognee-team:dev"]).image == "cognee-team:dev"
    with pytest.raises(SystemExit):
        parser.parse_args(["down", "--image", "cognee-team:dev"])


def test_up_starts_the_ui_profile_by_default_with_the_fork_tag(
    stubbed_up: dict[str, Any], image_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("COGNEE_UI_TAG", raising=False)
    inspected: list[list[str]] = []

    def fake_run(cmd: list[str], **_: Any) -> _Completed:
        inspected.append(cmd)
        return _Completed()

    monkeypatch.setattr(team.subprocess, "run", fake_run)

    team.command_up(_up_args(stubbed_up["source"], "cognee-team:dev", no_ui=False))

    assert stubbed_up["compose"][0][0] == ["up", "-d", "cognee"]
    args, env = stubbed_up["compose"][1]
    assert args == ["--profile", "ui", "up", "-d", "--force-recreate", "frontend"]
    assert env["COGNEE_UI_TAG"] == "fork"
    assert ["docker", "image", "inspect", "cognee/cognee-ui:fork"] in inspected
    assert not any(cmd[:2] == ["docker", "build"] for cmd in inspected)


def test_up_builds_the_fork_ui_image_when_it_is_missing(
    stubbed_up: dict[str, Any], image_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("COGNEE_UI_TAG", raising=False)
    commands: list[list[str]] = []

    def fake_run(cmd: list[str], **_: Any) -> _Completed:
        commands.append(cmd)
        return _Completed(returncode=1 if cmd[:3] == ["docker", "image", "inspect"] else 0)

    monkeypatch.setattr(team.subprocess, "run", fake_run)

    team.command_up(_up_args(stubbed_up["source"], "cognee-team:dev", no_ui=False))

    build = next(cmd for cmd in commands if cmd[:2] == ["docker", "build"])
    assert build[2:4] == ["-t", "cognee/cognee-ui:fork"]
    assert build[-1] == str(team.FRONTEND_DIR)
    assert stubbed_up["compose"][1][0] == [
        "--profile",
        "ui",
        "up",
        "-d",
        "--force-recreate",
        "frontend",
    ]


def test_up_never_pulls_or_builds_an_explicit_ui_tag_that_is_missing(
    stubbed_up: dict[str, Any], image_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("COGNEE_UI_TAG", "latest")
    monkeypatch.setattr(team.subprocess, "run", lambda cmd, **_: _Completed(returncode=1))

    with pytest.raises(team.TeamDeployError, match="not present locally"):
        team.command_up(_up_args(stubbed_up["source"], "cognee-team:dev", no_ui=False))

    assert stubbed_up["compose"] == []


def test_up_with_no_ui_skips_the_ui_profile_and_the_image_check(
    stubbed_up: dict[str, Any], image_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_run(cmd: list[str], **_: Any) -> _Completed:
        raise AssertionError(f"unexpected subprocess call: {cmd}")

    monkeypatch.setattr(team.subprocess, "run", fail_run)

    team.command_up(_up_args(stubbed_up["source"], "cognee-team:dev", no_ui=True))

    assert stubbed_up["compose"][0][0] == ["up", "-d", "cognee"]


def test_write_env_file_includes_fr0032_interpolation_keys(tmp_path) -> None:
    """Regression (FR-0032 live `up` failure): keys in env_values but not in
    write_env_file's ordered list were silently dropped, so compose
    interpolated `:/state:ro` and refused the spec."""
    env_file = tmp_path / ".env"
    team.write_env_file(
        env_file,
        {
            "COGNEE_STATE_DIR": "/state/root",
            "COGNEE_SOURCE_1_HOST": "/host/one",
            "COGNEE_SOURCE_2_HOST": "",
            "COGNEE_SOURCE_3_HOST": "/host/three",
        },
    )
    written = team.parse_env_file(env_file)
    assert written["COGNEE_STATE_DIR"] == "/state/root"
    assert written["COGNEE_SOURCE_1_HOST"] == "/host/one"
    assert written["COGNEE_SOURCE_3_HOST"] == "/host/three"


def test_compose_runtime_env_carries_state_dir_from_saved_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    saved = tmp_path / ".env"
    saved.write_text("COGNEE_STATE_DIR=/state/root\nCOGNEE_SOURCE_1_HOST=/host/one\n")
    monkeypatch.setattr(team, "ENV_FILE", saved)
    monkeypatch.delenv("COGNEE_STATE_DIR", raising=False)
    monkeypatch.setattr(team, "get_or_create_keyring_value", lambda name, num_bytes=24: "x")

    runtime_env = team.compose_runtime_env()

    assert runtime_env["COGNEE_STATE_DIR"] == "/state/root"
    assert runtime_env["COGNEE_SOURCE_1_HOST"] == "/host/one"


def test_check_api_key_prefers_owner_write_key_over_reader_key(monkeypatch) -> None:
    """Regression: COGNEE_API_KEY held the MCP reader key (not superuser), so
    `check` got HTTP 403 from the settings endpoint on an otherwise healthy
    stack. The owner/write key must be preferred."""
    keys = {"COGNEE_API_KEY": "reader-key", "COGNEE_WRITE_API_KEY": "owner-key"}
    monkeypatch.setattr(team, "get_keyring_value", lambda name: keys.get(name))
    assert team.check_api_key() == "owner-key"

    keys.pop("COGNEE_WRITE_API_KEY")
    assert team.check_api_key() == "reader-key"


# --- FR-0032 P2: check negatives (host pins, scheduler/preflight pins, workers) ---


def test_source_host_mismatch_when_pin_missing_or_differing() -> None:
    mounted = {"COGNEE_SOURCE_1": "/host/one", "COGNEE_SOURCE_2": "/host/two"}
    # Differing pin.
    differing = team.collect_source_host_mismatches(
        {"COGNEE_SOURCE_1_HOST": "/elsewhere", "COGNEE_SOURCE_2_HOST": "/host/two"}, mounted
    )
    assert any("COGNEE_SOURCE_1_HOST" in m and "/elsewhere" in m for m in differing)
    # Missing pin entirely.
    missing = team.collect_source_host_mismatches({}, mounted)
    assert len(missing) == 2
    # Pin set for a slot that is not mounted.
    stray = team.collect_source_host_mismatches({"COGNEE_SOURCE_3_HOST": "/host/three"}, {})
    assert any("not mounted" in m for m in stray)
    # Exact pins pass.
    assert (
        team.collect_source_host_mismatches(
            {"COGNEE_SOURCE_1_HOST": "/host/one", "COGNEE_SOURCE_2_HOST": "/host/two"}, mounted
        )
        == []
    )


def test_pin_mismatches_flag_scheduler_and_preflight_off() -> None:
    env = good_env()
    env["INTEGRATIONS_SYNC_SCHEDULER_ENABLED"] = "false"
    env["COGNEE_INGEST_PREFLIGHT"] = "none"
    mismatches = team.collect_pin_mismatches(env)
    assert any("INTEGRATIONS_SYNC_SCHEDULER_ENABLED" in m for m in mismatches)
    assert any("COGNEE_INGEST_PREFLIGHT" in m for m in mismatches)
    assert team.collect_pin_mismatches(good_env()) == []


def test_worker_mismatches_require_exactly_one() -> None:
    assert team.collect_worker_mismatches("gunicorn -w 1 --bind 0.0.0.0:8000 app:app") == []
    two = team.collect_worker_mismatches("gunicorn -w 2 --bind 0.0.0.0:8000 app:app")
    assert any("2 gunicorn workers" in m for m in two)
    unknown = team.collect_worker_mismatches("sleep infinity")
    assert any("could not find" in m for m in unknown)
