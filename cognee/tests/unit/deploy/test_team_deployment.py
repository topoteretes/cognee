from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[4]
COMPOSE_PATH = REPO_ROOT / "distributed" / "deploy" / "team" / "docker-compose.yml"


def load_compose() -> dict[str, Any]:
    return yaml.safe_load(COMPOSE_PATH.read_text(encoding="utf-8"))


def env_to_dict(raw_env: Any) -> dict[str, str | None]:
    if isinstance(raw_env, dict):
        return {str(k): (None if v is None else str(v)) for k, v in raw_env.items()}

    if isinstance(raw_env, list):
        mapped: dict[str, str | None] = {}
        for entry in raw_env:
            key, _, value = str(entry).partition("=")
            mapped[key] = value or None
        return mapped

    raise AssertionError("Unexpected environment definition type.")


def test_compose_binds_only_on_loopback() -> None:
    compose = load_compose()

    cognee_ports = compose["services"]["cognee"]["ports"]
    frontend = compose["services"]["frontend"]

    assert cognee_ports
    assert all(str(port).startswith("127.0.0.1:") for port in cognee_ports)
    # The UI shares the API container's network, so it publishes nothing itself and its
    # port (3000) is published, on loopback only, by the API service.
    assert "ports" not in frontend
    assert frontend["network_mode"] == "service:cognee"
    assert any(str(port) == "127.0.0.1:${COGNEE_UI_HOST_PORT-3000}:3000" for port in cognee_ports)


def test_compose_mounts_three_read_only_sources_and_no_root_env_bind() -> None:
    compose = load_compose()
    volumes = compose["services"]["cognee"]["volumes"]

    assert all("./cognee:/app/cognee" not in str(volume) for volume in volumes)
    assert all(".env:/app/.env" not in str(volume) for volume in volumes)

    source_mounts = [volume for volume in volumes if str(volume).startswith("${COGNEE_SOURCE_")]
    assert len(source_mounts) == 3
    assert all(str(volume).endswith(":ro") for volume in source_mounts)

    assert "${COGNEE_STATE_DIR}/global.cogneeignore:/app/.cognee/.cogneeignore:ro" in volumes

    # FR-0032: the reviewed-fingerprints state dir is mounted read-only, and
    # its interpolation input must be a variable cognee_team.py provides.
    assert "${COGNEE_STATE_DIR}:/state:ro" in volumes


def test_compose_keeps_every_database_on_a_named_volume() -> None:
    """FR-0036: Ladybug and SQLite fail on a host folder that Docker Desktop shares."""
    compose = load_compose()
    cognee = compose["services"]["cognee"]
    mounted = {
        target: source
        for source, target in (str(volume).split(":")[:2] for volume in cognee["volumes"])
        if target.startswith("/cognee-storage")
    }

    assert mounted == {"/cognee-storage/system": "system", "/cognee-storage/data": "data"}
    assert set(mounted.values()) <= set(compose["volumes"])
    cognee_env = env_to_dict(cognee["environment"])
    assert cognee_env["SYSTEM_ROOT_DIRECTORY"] in mounted
    assert cognee_env["DATA_ROOT_DIRECTORY"] in mounted


def test_compose_takes_every_name_from_the_stack_and_nothing_from_the_checkout() -> None:
    """Two stacks, or a stack whose worktree was removed, must not depend on each other."""
    compose = load_compose()

    for service in compose["services"].values():
        assert service["container_name"].startswith("${COGNEE_INSTANCE")
        assert "env_file" not in service
        assert not any(str(volume).startswith(".") for volume in service.get("volumes", []))
    # A volume with a fixed `name:` would be shared by every stack on the host.
    assert not any(options for options in compose["volumes"].values())


def test_compose_pins_fr0032_preflight_scheduler_and_slot_hosts() -> None:
    compose = load_compose()
    cognee_env = env_to_dict(compose["services"]["cognee"]["environment"])

    assert cognee_env["COGNEE_DOCUMENTS_ONLY"] == "true"
    assert cognee_env["COGNEE_INGEST_PREFLIGHT"] == "gitleaks"
    assert cognee_env["COGNEE_GITLEAKS_IGNORE_FILE"] == "/state/gitleaks.ignore"
    assert cognee_env["INTEGRATIONS_SYNC_SCHEDULER_ENABLED"] == "true"
    for slot in (1, 2, 3):
        assert f"COGNEE_SOURCE_{slot}_HOST" in cognee_env


def test_compose_pins_required_environment_values() -> None:
    compose = load_compose()
    cognee_env = env_to_dict(compose["services"]["cognee"]["environment"])

    expected_values = {
        "REQUIRE_AUTHENTICATION": "true",
        "ENABLE_BACKEND_ACCESS_CONTROL": "true",
        "HASH_API_KEY": "true",
        "JWT_LIFETIME_SECONDS": "518400",
        "COGNEE_ALLOWED_LOCAL_FILE_ROOTS": "/sources",
        "COGNEE_STRICT_INGEST_PATHS": "true",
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

    for key, expected in expected_values.items():
        assert cognee_env.get(key, "") == expected

    # Secret-bearing values must be pass-through only (no committed literals).
    for secret_key in (
        "DEFAULT_USER_PASSWORD",
        "API_KEY_HASH_SALT",
        "FASTAPI_USERS_JWT_SECRET",
        "FASTAPI_USERS_RESET_PASSWORD_TOKEN_SECRET",
        "FASTAPI_USERS_VERIFICATION_TOKEN_SECRET",
    ):
        assert cognee_env.get(secret_key) is None, secret_key


def test_frontend_has_no_default_user_password_env() -> None:
    compose = load_compose()
    frontend_env = env_to_dict(compose["services"]["frontend"]["environment"])

    assert "DEFAULT_USER_PASSWORD" not in frontend_env
    # One address serves the browser and the UI's own server routes: loopback, shared network.
    assert frontend_env["COGNEE_BACKEND_URL"] == "http://127.0.0.1:${HTTP_PORT:-8000}"


def test_compose_has_no_committed_absolute_laptop_paths() -> None:
    text = COMPOSE_PATH.read_text(encoding="utf-8")

    assert "/Users/" not in text
    assert "C:\\\\" not in text


def test_compose_persists_model_caches_outside_the_container() -> None:
    compose = load_compose()
    cognee = compose["services"]["cognee"]
    cognee_env = env_to_dict(cognee["environment"])

    # Both model caches (Hugging Face and fastembed) live under /app/.cache and must survive
    # a container re-create, or every re-create downloads about 750 MB again.
    assert "${COGNEE_CACHE_DIR:-cognee_cache}:/app/.cache" in cognee["volumes"]
    assert cognee_env["FASTEMBED_CACHE_PATH"] == "/app/.cache/fastembed"
    assert "cognee_cache" in compose["volumes"]


def test_guide_named_by_the_deployment_files_exists() -> None:
    guide = "docs/guides-this-custom-fork/cognee-team-local-deployment.md"

    assert (REPO_ROOT / guide).is_file()
    assert guide in (REPO_ROOT / "FORK-SETUP.md").read_text(encoding="utf-8")


def test_image_build_excludes_local_databases_and_settings() -> None:
    rules = (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()

    assert {"**/.cognee_system", "**/.data_storage", "**/.env"} <= set(rules)


def test_compose_requires_an_explicit_image_and_has_no_fallback_digest() -> None:
    compose = load_compose()
    image = compose["services"]["cognee"]["image"]

    # `${VAR:?message}` makes Compose fail before any registry contact when the variable is unset.
    assert image.startswith("${COGNEE_IMAGE:?")
    assert "docs/guides-this-custom-fork/cognee-team-local-deployment.md" in image
    assert "sha256:" not in COMPOSE_PATH.read_text(encoding="utf-8")
    assert ":-" not in image


def test_cognify_processing_mode_defaults_to_parallel_and_is_overridable() -> None:
    # FR-0025: the team stack ships parallel (today's behaviour) and lets an operator opt in
    # to sequential from the shell that runs `cognee_team.py up`.
    compose = load_compose()
    cognee_env = env_to_dict(compose["services"]["cognee"]["environment"])

    assert cognee_env["COGNIFY_PROCESSING_MODE"] == "${COGNIFY_PROCESSING_MODE:-parallel}"
