from __future__ import annotations

import argparse
import contextlib
import http.client
import json
import os
import re
import secrets
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin
from urllib.request import Request, urlopen

import keyring
from keyring import errors as keyring_errors

KEY_API_KEY = "COGNEE_API_KEY"
KEY_INTEGRATION_CREDENTIALS_KEY = "INTEGRATION_CREDENTIALS_KEY"
KEY_WRITE_API_KEY = "COGNEE_WRITE_API_KEY"
KEY_DEFAULT_USER_PASSWORD = "COGNEE_DEFAULT_USER_PASSWORD"
KEY_API_KEY_HASH_SALT = "COGNEE_API_KEY_HASH_SALT"

# Stable auth-signing secrets. Generated into the keyring if absent and passed
# to Compose at runtime, so sessions survive a restart without the values ever
# being written to a file or printed.
AUTH_SIGNING_SECRETS = (
    "FASTAPI_USERS_JWT_SECRET",
    "FASTAPI_USERS_RESET_PASSWORD_TOKEN_SECRET",
    "FASTAPI_USERS_VERIFICATION_TOKEN_SECRET",
)

# Published defaults; a deployment that still uses one has no secret at all (D-3).
PUBLIC_DEFAULT_SECRETS = {"", "cognee-api-key-v1", "default_password"}

TEAM_DIR = Path(__file__).resolve().parent
COMPOSE_FILE = TEAM_DIR / "docker-compose.yml"
REPO_ROOT = TEAM_DIR.parents[2]
GLOBAL_IGNORE_FILE = TEAM_DIR / "global.cogneeignore"

IMAGE_ENV_KEY = "COGNEE_IMAGE"

# The web UI is part of the standard stack. Its image is built from this repository's
# `cognee-frontend` (the fork's UI, FR-0006/FR-0008) and never pulled: upstream
# `cognee/cognee-ui:latest` is unpinned and lacks the fork's logout and address fixes.
UI_TAG_ENV_KEY = "COGNEE_UI_TAG"
DEFAULT_UI_TAG = "fork"
UI_IMAGE_REPOSITORY = "cognee/cognee-ui"
FRONTEND_DIR = REPO_ROOT / "cognee-frontend"

# Compose interpolates the whole file for every subcommand, so the required-image expression
# also fires for `down` and `exec`. Those commands never pull or start the service, so they get
# this clearly named stand-in when no real image resolves. `up` never uses it.
TEARDOWN_PLACEHOLDER_IMAGE = "cognee-team:teardown-placeholder"

# `down` ignores a service whose profile is not active, which would leave the UI container behind.
DOWN = ("--profile", "ui", "down")

DEFAULT_ENV_NAME = "team"
# The default name before FR-0036, when the databases were folders on the host.
LEGACY_DEFAULT_ENV_NAME = "team-local"
ENV_NAME_RE = re.compile(r"[a-z0-9][a-z0-9-]*")

# The databases need the container's own filesystem. Docker Desktop shares host folders over
# these, and a read there can return nothing for bytes the file holds, which Ladybug reports
# as a failed checkpoint (FR-0036, ADR-0005).
STORAGE_MOUNTS = ("/cognee-storage/system", "/cognee-storage/data")
SHARED_FILESYSTEMS = ("virtiofs", "fuse", "9p", "osxfs", "nfs", "cifs")

GRAPH_SIZES_SCRIPT = (
    "import json, pathlib; "
    "print(json.dumps({str(p): p.stat().st_size "
    "for p in pathlib.Path('/cognee-storage/system').rglob('*.lbug') if p.is_file()}))"
)


class TeamDeployError(RuntimeError):
    """Raised when the team deployment workflow cannot continue safely."""


@dataclass(frozen=True)
class Stack:
    """One team stack. Everything it owns is derived from its name, so stacks never share state."""

    name: str

    def __post_init__(self) -> None:
        if not ENV_NAME_RE.fullmatch(self.name):
            raise TeamDeployError(
                f"Invalid --env-name {self.name!r}: use lowercase letters, digits and hyphens."
            )

    @property
    def instance(self) -> str:
        """The Compose project, the API container name and the keyring service."""
        return f"cognee-{self.name}"

    @property
    def state_root(self) -> Path:
        return (Path.home() / ".cognee" / self.name).resolve()

    @property
    def env_file(self) -> Path:
        return self.state_root / "compose.env"


def is_linked_worktree(checkout: Path) -> bool:
    """A linked git worktree has a ``.git`` file that points into ``.git/worktrees/``."""
    git_file = checkout / ".git"
    return git_file.is_file() and "/worktrees/" in git_file.read_text(encoding="utf-8")


def assert_worktree_uses_its_own_stack(stack: Stack) -> None:
    if stack.name == DEFAULT_ENV_NAME and is_linked_worktree(REPO_ROOT):
        raise TeamDeployError(
            f"This checkout is a git worktree, so it may not start the {DEFAULT_ENV_NAME!r} stack. "
            "Give it its own: up --env-name <name> --http-port <port> --debug-port <port> --no-ui"
        )


def assert_no_host_databases(stack: Stack) -> None:
    """Stop when this stack's databases are still host folders, so nobody starts an empty one."""
    roots = [stack.state_root]
    if stack.name == DEFAULT_ENV_NAME:
        roots.append(Path.home() / ".cognee" / LEGACY_DEFAULT_ENV_NAME)
    for root in roots:
        databases = root / "system" / "databases"
        if databases.is_dir() and any(databases.iterdir()):
            raise TeamDeployError(
                f"Found databases from an older deployment in {databases}. The stack now keeps its "
                "databases in Docker volumes and does not import these. Move or delete "
                f"{root / 'system'} and {root / 'data'}, then run up again."
            )


def parse_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip()
    return values


def write_env_file(path: Path, values: dict[str, str]) -> None:
    ordered_keys = [
        "ENV",
        IMAGE_ENV_KEY,
        "HTTP_PORT",
        "DEBUG",
        "DEBUG_PORT",
        "COGNEE_HOME_DIR",
        "COGNEE_CACHE_DIR",
        "COGNEE_SOURCE_1",
        "COGNEE_SOURCE_2",
        "COGNEE_SOURCE_3",
        # FR-0032 mount pins and the read-only state mount, written by `up`.
        "COGNEE_SOURCE_1_HOST",
        "COGNEE_SOURCE_2_HOST",
        "COGNEE_SOURCE_3_HOST",
        "COGNEE_STATE_DIR",
    ]
    lines = ["# Generated by distributed/deploy/team/cognee_team.py", "# Do not commit this file."]
    for key in ordered_keys:
        lines.append(f"{key}={values.get(key, '')}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def resolve_source_paths(raw_paths: list[str]) -> list[Path]:
    resolved: list[Path] = []
    for raw_path in raw_paths:
        candidate = Path(raw_path).expanduser().resolve()
        if not candidate.exists():
            raise TeamDeployError(f"Source path does not exist: {candidate}")
        if not candidate.is_dir():
            raise TeamDeployError(f"Source path is not a directory: {candidate}")
        resolved.append(candidate)
    return resolved


def assert_no_state_overlap(state_root: Path, source_paths: list[Path]) -> None:
    for source_path in source_paths:
        if is_relative_to(source_path, state_root) or is_relative_to(state_root, source_path):
            raise TeamDeployError(
                "Source paths must not overlap with the service state directory: "
                f"{source_path} vs {state_root}"
            )


def prompt_sources() -> list[str]:
    if not sys.stdin.isatty():
        return []

    print("Configure up to three read-only source directories for ingestion.")
    print("Press Enter to skip any slot.")
    sources: list[str] = []
    for index in range(1, 4):
        value = input(f"Source window {index}: ").strip()
        if value:
            sources.append(value)
    return sources


def get_or_create_keyring_value(stack: Stack, key_name: str, num_bytes: int = 24) -> str:
    try:
        current = keyring.get_password(stack.instance, key_name)
        if current:
            return current

        generated = secrets.token_urlsafe(num_bytes)
        keyring.set_password(stack.instance, key_name, generated)
        return generated
    except keyring_errors.KeyringError as exc:  # pragma: no cover - backend-specific failures
        raise TeamDeployError(f"Keyring operation failed for {key_name}: {exc}") from exc


def get_keyring_value(stack: Stack, key_name: str) -> str | None:
    try:
        return keyring.get_password(stack.instance, key_name)
    except keyring_errors.KeyringError as exc:  # pragma: no cover - backend-specific failures
        raise TeamDeployError(f"Keyring read failed for {key_name}: {exc}") from exc


def delete_api_keys(stack: Stack) -> None:
    """Drop the stored API keys: they were rows in the database that ``reset`` removed."""
    for key_name in (KEY_WRITE_API_KEY, KEY_API_KEY):
        if get_keyring_value(stack, key_name) is None:
            continue
        try:
            keyring.delete_password(stack.instance, key_name)
        except keyring_errors.KeyringError as exc:  # pragma: no cover - backend-specific failures
            raise TeamDeployError(f"Keyring delete failed for {key_name}: {exc}") from exc


def _decodes_to_32_bytes(value: str) -> bool:
    import base64

    try:
        return len(base64.b64decode(value, validate=True)) == 32
    except Exception:  # noqa: BLE001 - any undecodable value is replaced by the caller
        return False


def _ensure_integration_credentials_key(stack: Stack) -> str:
    """The AES-256-GCM key for stored integration credentials, generated once.

    Must be standard base64 of exactly 32 bytes (the crypto keyring refuses
    anything else). Generated only when absent: an existing value, however
    it was seeded, is left untouched so rows encrypted under it stay readable.
    Without this key every credential write (OAuth connect, local-folder
    source creation) fails with HTTP 500.
    """
    import base64

    existing = get_or_create_keyring_value(stack, KEY_INTEGRATION_CREDENTIALS_KEY, num_bytes=32)
    if _decodes_to_32_bytes(existing):
        return existing
    # Absent (get_or_create just minted a urlsafe token) or undecodable: such
    # a value never satisfied the crypto keyring, so replace it properly.
    generated = base64.b64encode(secrets.token_bytes(32)).decode()
    with contextlib.suppress(Exception):  # stubbed keyrings in tests do not persist
        keyring.set_password(stack.instance, KEY_INTEGRATION_CREDENTIALS_KEY, generated)
    return generated


def compose_runtime_env(stack: Stack) -> dict[str, str]:
    runtime_env = os.environ.copy()

    # The settings `up` saved describe this stack, so they beat a value left in the caller's
    # shell. The image is resolved separately (resolve_image).
    saved_env = parse_env_file(stack.env_file)
    saved_env.pop(IMAGE_ENV_KEY, None)
    runtime_env.update(saved_env)
    runtime_env["COGNEE_INSTANCE"] = stack.instance
    runtime_env["COGNEE_STATE_DIR"] = str(stack.state_root)

    # Secrets stay in the keyring and are injected into Compose at runtime only.
    runtime_env["DEFAULT_USER_PASSWORD"] = get_or_create_keyring_value(
        stack, KEY_DEFAULT_USER_PASSWORD
    )
    runtime_env["API_KEY_HASH_SALT"] = get_or_create_keyring_value(stack, KEY_API_KEY_HASH_SALT)
    runtime_env["INTEGRATION_CREDENTIALS_KEY"] = _ensure_integration_credentials_key(stack)
    for secret_name in AUTH_SIGNING_SECRETS:
        runtime_env[secret_name] = get_or_create_keyring_value(stack, secret_name, num_bytes=64)

    return runtime_env


def validate_image(image: str, source: str) -> str:
    """Reject values that would corrupt the saved settings or the Compose image reference."""
    if any(char.isspace() or ord(char) < 32 for char in image):
        raise TeamDeployError(f"Invalid {IMAGE_ENV_KEY} from {source}: whitespace is not allowed.")
    return image


def resolve_image(stack: Stack, cli_image: str | None = None) -> str | None:
    """Return the team image: --image, then COGNEE_IMAGE, then the saved settings, else None."""
    sources = (
        ("--image", cli_image),
        (f"the {IMAGE_ENV_KEY} environment variable", os.environ.get(IMAGE_ENV_KEY)),
        (str(stack.env_file), parse_env_file(stack.env_file).get(IMAGE_ENV_KEY)),
    )
    for source, value in sources:
        if value is not None and value.strip():
            return validate_image(value.strip(), source)
    return None


def require_image(stack: Stack, cli_image: str | None = None) -> str:
    image = resolve_image(stack, cli_image)
    if image is None:
        raise TeamDeployError(
            f"No team image is set. Build one (docker build -t cognee-team:dev .) and pass it "
            f"with --image cognee-team:dev, or set {IMAGE_ENV_KEY}. See "
            "docs/guides-this-custom-fork/cognee-team-local-deployment.md."
        )
    return image


def image_or_placeholder(stack: Stack, runtime_env: dict[str, str]) -> dict[str, str]:
    """For commands that never pull or start the service (down, exec)."""
    runtime_env[IMAGE_ENV_KEY] = resolve_image(stack) or TEARDOWN_PLACEHOLDER_IMAGE
    return runtime_env


def run_compose(
    args: list[str], env: dict[str, str], capture_output: bool = False
) -> subprocess.CompletedProcess[str]:
    # The explicit --env-file also stops Compose from loading a .env left in this checkout.
    cmd = ["docker", "compose", "-p", env["COGNEE_INSTANCE"]]
    cmd += ["--env-file", str(Path(env["COGNEE_STATE_DIR"]) / "compose.env")]
    cmd += ["-f", str(COMPOSE_FILE), *args]
    return subprocess.run(
        cmd,
        cwd=str(TEAM_DIR),
        env=env,
        check=False,
        text=True,
        capture_output=capture_output,
    )


def ensure_ui_image(runtime_env: dict[str, str]) -> str:
    """Pin the UI image tag for Compose and make sure it exists locally before `up`.

    The default tag is the fork build. A missing fork image is built from ``cognee-frontend``;
    any other tag (an explicit ``COGNEE_UI_TAG``) must already exist, so `up` never pulls an
    image it did not build.
    """
    tag = (runtime_env.get(UI_TAG_ENV_KEY) or DEFAULT_UI_TAG).strip()
    if not tag or any(char.isspace() for char in tag):
        raise TeamDeployError(f"Invalid {UI_TAG_ENV_KEY}: {tag!r}.")
    runtime_env[UI_TAG_ENV_KEY] = tag
    reference = f"{UI_IMAGE_REPOSITORY}:{tag}"

    present = subprocess.run(
        ["docker", "image", "inspect", reference],
        check=False,
        text=True,
        capture_output=True,
    )
    if present.returncode == 0:
        return reference

    if tag != DEFAULT_UI_TAG:
        raise TeamDeployError(
            f"UI image {reference} is not present locally. Build it "
            f"(docker build -t {reference} cognee-frontend), unset {UI_TAG_ENV_KEY} to use the "
            f"default {DEFAULT_UI_TAG!r} build, or start without the UI (--no-ui)."
        )

    print(f"Building the fork UI image {reference} (first run only; takes a few minutes)...")
    build = subprocess.run(
        ["docker", "build", "-t", reference, str(FRONTEND_DIR)],
        check=False,
        text=True,
        capture_output=True,
    )
    if build.returncode != 0:
        raise TeamDeployError(
            f"Building {reference} failed. Retry, or start without the UI (--no-ui):\n"
            + build.stderr.strip()[-2000:]
        )
    return reference


def ensure_docker_running() -> None:
    check = subprocess.run(
        ["docker", "info"],
        check=False,
        text=True,
        capture_output=True,
    )
    if check.returncode != 0:
        raise TeamDeployError("Docker is not available. Start Docker Desktop and retry.")


def wait_for_health(http_port: int, timeout_seconds: int) -> None:
    health_url = f"http://127.0.0.1:{http_port}/health"
    deadline = time.time() + timeout_seconds

    while time.time() < deadline:
        request = Request(health_url, method="GET")
        try:
            with urlopen(request, timeout=5) as response:
                if response.status == 200:
                    return
        # Docker's port proxy accepts and then drops connections until the app listens.
        except (URLError, ConnectionError, http.client.HTTPException, TimeoutError):
            pass
        time.sleep(2)

    raise TeamDeployError(f"Service did not become healthy within {timeout_seconds} seconds.")


def collect_container_env(runtime_env: dict[str, str]) -> dict[str, str]:
    result = run_compose(["exec", "-T", "cognee", "env"], env=runtime_env, capture_output=True)
    if result.returncode != 0:
        raise TeamDeployError("Unable to read container environment. Is the service running?")

    env_map: dict[str, str] = {}
    for line in result.stdout.splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        env_map[key] = value
    return env_map


def check_settings_endpoint(http_port: int, api_key: str) -> dict[str, object]:
    base_url = f"http://127.0.0.1:{http_port}"
    endpoint = urljoin(base_url, "/api/v1/settings")
    request = Request(endpoint, method="GET")
    request.add_header("X-Api-Key", api_key)

    try:
        with urlopen(request, timeout=10) as response:
            payload = response.read().decode("utf-8")
            return json.loads(payload)
    except HTTPError as exc:
        raise TeamDeployError(f"Settings endpoint returned HTTP {exc.code}.") from exc
    except URLError as exc:
        raise TeamDeployError("Cannot reach settings endpoint.") from exc


def parse_approved_providers() -> set[str]:
    configured = os.getenv("COGNEE_APPROVED_LLM_PROVIDERS", "anthropic")
    return {provider.strip() for provider in configured.split(",") if provider.strip()}


def collect_pin_mismatches(container_env: dict[str, str]) -> list[str]:
    expected = {
        "REQUIRE_AUTHENTICATION": "true",
        "ENABLE_BACKEND_ACCESS_CONTROL": "true",
        "HASH_API_KEY": "true",
        "JWT_LIFETIME_SECONDS": "518400",
        "COGNEE_ALLOWED_LOCAL_FILE_ROOTS": "/sources",
        "COGNEE_STRICT_INGEST_PATHS": "true",
        "COGNEE_DOCUMENTS_ONLY": "true",
        # FR-0032: server-side secret scan and the folder-sync scheduler are pinned on.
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

    mismatches: list[str] = []
    for key, expected_value in expected.items():
        actual = container_env.get(key)
        if (actual or "") != expected_value:
            mismatches.append(f"{key} expected {expected_value!r}, got {(actual or '')!r}")

    # Never echo these values: report only that they are empty or a published default.
    for secret_key in (
        "API_KEY_HASH_SALT",
        "DEFAULT_USER_PASSWORD",
        "INTEGRATION_CREDENTIALS_KEY",
        *AUTH_SIGNING_SECRETS,
    ):
        if container_env.get(secret_key, "") in PUBLIC_DEFAULT_SECRETS:
            mismatches.append(f"{secret_key} is empty or a published default value")
    return mismatches


def collect_source_host_mismatches(
    container_env: dict[str, str], env_values: dict[str, str]
) -> list[str]:
    """Each slot's container-side host pin must equal the mount cognee_team.py set (FR-0032)."""
    mismatches: list[str] = []
    for slot in range(1, 4):
        expected = env_values.get(f"COGNEE_SOURCE_{slot}", "")
        actual = container_env.get(f"COGNEE_SOURCE_{slot}_HOST")
        if expected and (actual or "") != expected:
            mismatches.append(
                f"COGNEE_SOURCE_{slot}_HOST expected {expected!r} (the mounted slot), "
                f"got {(actual or '')!r}"
            )
        elif not expected and actual:
            mismatches.append(
                f"COGNEE_SOURCE_{slot}_HOST is set to {actual!r} but slot {slot} is not mounted"
            )
    return mismatches


def collect_worker_mismatches(process_listing: str) -> list[str]:
    """The API must run exactly one gunicorn worker (FR-0032 E5): the in-process
    scheduler and FR-0027 cancel assume one process per database."""
    match = re.search(r"gunicorn[^\n]*?-w\s+(\d+)", process_listing)
    if match is None:
        return ["could not find the gunicorn worker count in the container process list"]
    if match.group(1) != "1":
        return [f"API runs {match.group(1)} gunicorn workers; exactly 1 is required"]
    return []


def get_effective_llm_provider(
    settings_payload: dict[str, object], container_env: dict[str, str]
) -> str:
    llm_settings = settings_payload.get("llm")
    if isinstance(llm_settings, dict):
        raw_provider = llm_settings.get("provider")
        if isinstance(raw_provider, str) and raw_provider:
            return raw_provider
    return container_env.get("LLM_PROVIDER", "")


def collect_llm_provider_mismatches(
    settings_payload: dict[str, object], container_env: dict[str, str]
) -> list[str]:
    if not container_env.get("LLM_API_KEY"):
        return []

    approved = parse_approved_providers()
    provider = get_effective_llm_provider(settings_payload, container_env)
    if provider in approved:
        return []
    return [f"LLM provider {provider!r} is not approved for key-bearing operation."]


def collect_ladybug_capacity_mismatches(
    graph_sizes: dict[str, int], configured_pool: int
) -> list[str]:
    """Report Ladybug graph files that are larger than the configured buffer pool."""
    return [
        f"Ladybug graph {path} is {size} bytes; "
        f"KUZU_BUFFER_POOL_SIZE is {configured_pool} bytes. "
        "Set KUZU_BUFFER_POOL_SIZE above the graph file size (2x is recommended)."
        for path, size in sorted(graph_sizes.items())
        if configured_pool < size
    ]


def collect_storage_mismatches(proc_mounts: str) -> list[str]:
    """Each database folder must be its own mount, and not one shared from the host (FR-0036)."""
    filesystems: dict[str, str] = {}
    for line in proc_mounts.splitlines():
        fields = line.split()
        if len(fields) >= 3:
            filesystems[fields[1]] = fields[2]

    mismatches: list[str] = []
    for mount in STORAGE_MOUNTS:
        filesystem = filesystems.get(mount)
        if filesystem is None:
            mismatches.append(f"{mount} is not on a volume, so its data is lost with the container")
        elif filesystem.startswith(SHARED_FILESYSTEMS):
            mismatches.append(
                f"{mount} is on {filesystem}, a folder shared from the host. Databases there fail "
                "during cognify; mount a Docker volume."
            )
    return mismatches


def check_api_key(stack: Stack) -> str | None:
    """The key `check` sends to the superuser-only settings endpoint.

    COGNEE_API_KEY may hold the reader key minted for MCP clients (see the
    runbook), which authenticates but is not a superuser and gets HTTP 403
    there; the owner/write key is the one check must send. Falls back to
    COGNEE_API_KEY for first runs where only one key exists.
    """
    return get_keyring_value(stack, KEY_WRITE_API_KEY) or get_keyring_value(stack, KEY_API_KEY)


def run_container_python(
    code: str, runtime_env: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    return run_compose(
        ["exec", "-T", "cognee", "python", "-c", code], env=runtime_env, capture_output=True
    )


def run_checks(stack: Stack, http_port: int) -> None:
    api_key = check_api_key(stack)
    if not api_key:
        raise TeamDeployError(
            "Missing COGNEE_WRITE_API_KEY/COGNEE_API_KEY in keyring. Mint a key first, then retry check."
        )

    runtime_env = image_or_placeholder(stack, compose_runtime_env(stack))
    settings_payload = check_settings_endpoint(http_port=http_port, api_key=api_key)
    container_env = collect_container_env(runtime_env)

    mismatches = collect_pin_mismatches(container_env)
    mismatches.extend(collect_llm_provider_mismatches(settings_payload, container_env))
    mismatches.extend(collect_source_host_mismatches(container_env, parse_env_file(stack.env_file)))
    ps_result = run_container_python(
        "import glob; "
        "print('\\n'.join(open(p, 'rb').read().replace(b'\\0', b' ').decode(errors='replace') "
        "for p in glob.glob('/proc/[0-9]*/cmdline')))",
        runtime_env,
    )
    if ps_result.returncode == 0:
        mismatches.extend(collect_worker_mismatches(ps_result.stdout))
    else:
        mismatches.append("could not read the container process list for the worker check")
    # FR-0034: the baked GLiNER runtime must import DeBERTa-v2 (torch>=2.16
    # removed torch.jit.script, which transformers uses at import time).
    gliner_result = run_container_python(
        "import torch; assert hasattr(torch.jit, 'script'); "
        "from transformers.models.deberta_v2.modeling_deberta_v2 import DebertaV2Model",
        runtime_env,
    )
    if gliner_result.returncode != 0:
        mismatches.append(
            "GLiNER runtime probe failed in the API container (keyless entity "
            "extraction will fail): rebuild the API image "
            "(docker build --build-arg COGNEE_EXTRAS=docs -t cognee-team:dev .)"
        )
    mounts_result = run_container_python("print(open('/proc/mounts').read())", runtime_env)
    if mounts_result.returncode == 0:
        mismatches.extend(collect_storage_mismatches(mounts_result.stdout))
    else:
        mismatches.append("could not read the container mounts for the storage check")
    pool_raw = container_env.get("KUZU_BUFFER_POOL_SIZE", "")
    if pool_raw:
        sizes_result = run_container_python(GRAPH_SIZES_SCRIPT, runtime_env)
        if not pool_raw.isdigit():
            mismatches.append(f"KUZU_BUFFER_POOL_SIZE must be an integer, got {pool_raw!r}")
        elif sizes_result.returncode != 0:
            mismatches.append("could not read the graph file sizes for the buffer pool check")
        else:
            mismatches.extend(
                collect_ladybug_capacity_mismatches(json.loads(sizes_result.stdout), int(pool_raw))
            )

    if mismatches:
        raise TeamDeployError("Configuration check failed:\n- " + "\n- ".join(mismatches))


def detect_http_port(stack: Stack, cli_port: int | None) -> int:
    if cli_port is not None:
        return cli_port

    value = parse_env_file(stack.env_file).get("HTTP_PORT", "8000")
    try:
        return int(value)
    except ValueError as exc:
        raise TeamDeployError(f"Invalid HTTP_PORT in {stack.env_file}: {value!r}") from exc


def require_known_stack(stack: Stack) -> None:
    if not stack.env_file.is_file():
        raise TeamDeployError(
            f"No stack named {stack.name!r}: {stack.env_file} does not exist. Run up first, or "
            "pass the --env-name it was started with."
        )


def command_up(args: argparse.Namespace) -> None:
    stack = Stack(args.env_name)
    assert_worktree_uses_its_own_stack(stack)
    assert_no_host_databases(stack)
    # Resolved before any state is written: a missing image is a usage error.
    image = require_image(stack, args.image)

    sources = args.sources or prompt_sources()
    if len(sources) > 3:
        raise TeamDeployError("At most three --source values are allowed.")

    source_paths = resolve_source_paths(sources)

    state_root = stack.state_root
    home_dir = state_root / "home"
    # Downloaded models only (about 800 MB), so every stack on this host shares one copy.
    cache_dir = (Path.home() / ".cognee" / "model-cache").resolve()

    home_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    assert_no_state_overlap(state_root, source_paths)

    source_values = [str(path) for path in source_paths]
    while len(source_values) < 3:
        source_values.append("")

    env_values = {
        "ENV": "team",
        IMAGE_ENV_KEY: image,
        "HTTP_PORT": str(args.http_port),
        "DEBUG": "false",
        "DEBUG_PORT": str(args.debug_port),
        "COGNEE_HOME_DIR": str(home_dir),
        "COGNEE_CACHE_DIR": str(cache_dir),
        "COGNEE_SOURCE_1": source_values[0],
        "COGNEE_SOURCE_2": source_values[1],
        "COGNEE_SOURCE_3": source_values[2],
        # Mount pin inputs (FR-0032 D8): the API records each slot's host path
        # on its folder sources and refuses a run when a slot moves.
        "COGNEE_SOURCE_1_HOST": source_values[0],
        "COGNEE_SOURCE_2_HOST": source_values[1],
        "COGNEE_SOURCE_3_HOST": source_values[2],
        "COGNEE_STATE_DIR": str(state_root),
    }
    # The reviewed-fingerprints file the API mounts read-only (FR-0032 D2):
    # created empty at 0600 on first up; accepting a finding stays a manual
    # host edit of this file.
    gitleaks_ignore = state_root / "gitleaks.ignore"
    if not gitleaks_ignore.exists():
        fd = os.open(gitleaks_ignore, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        os.close(fd)
    # Mounted from the state folder, so the stack keeps running after its checkout is removed.
    (state_root / GLOBAL_IGNORE_FILE.name).write_bytes(GLOBAL_IGNORE_FILE.read_bytes())
    write_env_file(stack.env_file, env_values)

    ensure_docker_running()

    # Creates any missing keyring entry before the stack starts.
    runtime_env = compose_runtime_env(stack)
    # The shell value beats the saved one for Compose interpolation, so pin the resolved image.
    runtime_env[IMAGE_ENV_KEY] = image

    if args.no_ui:
        # Empty publishes the unused UI port on a free host port, so 3000 stays available to
        # the one stack that runs the UI.
        runtime_env["COGNEE_UI_HOST_PORT"] = ""
    else:
        ensure_ui_image(runtime_env)

    # Two-phase up: the frontend shares the API container's network namespace
    # (network_mode: service:cognee), and a single combined recreate can bind
    # it to the previous API container ("joining network namespace of
    # container: No such container"). Start the API first, wait healthy, then
    # force-recreate the frontend against the current API container.
    up_result = run_compose(["up", "-d", "cognee"], env=runtime_env, capture_output=True)
    if up_result.returncode != 0:
        raise TeamDeployError("docker compose up failed:\n" + up_result.stderr.strip())

    wait_for_health(http_port=args.http_port, timeout_seconds=args.timeout_seconds)

    if not args.no_ui:
        frontend_result = run_compose(
            ["--profile", "ui", "up", "-d", "--force-recreate", "frontend"],
            env=runtime_env,
            capture_output=True,
        )
        if frontend_result.returncode != 0:
            raise TeamDeployError(
                "docker compose up (frontend) failed:\n" + frontend_result.stderr.strip()
            )

    if not args.skip_check:
        run_checks(stack, http_port=args.http_port)


def command_down(args: argparse.Namespace) -> None:
    stack = Stack(args.env_name)
    require_known_stack(stack)
    ensure_docker_running()
    runtime_env = image_or_placeholder(stack, compose_runtime_env(stack))
    down_result = run_compose([*DOWN, "--remove-orphans"], env=runtime_env, capture_output=True)
    if down_result.returncode != 0:
        raise TeamDeployError("docker compose down failed:\n" + down_result.stderr.strip())


def command_reset(args: argparse.Namespace) -> None:
    """Remove one stack's containers, databases and API keys.

    Keeps ``gitleaks.ignore`` (human review decisions), the logs and the shared model cache.
    """
    stack = Stack(args.env_name)
    require_known_stack(stack)
    if not args.yes:
        raise TeamDeployError(
            f"reset permanently deletes every dataset in the {stack.name!r} stack. "
            "Repeat with --yes to confirm."
        )
    ensure_docker_running()
    runtime_env = image_or_placeholder(stack, compose_runtime_env(stack))
    # Compose scopes --volumes to this project, so another stack's data cannot be removed.
    result = run_compose(
        [*DOWN, "--volumes", "--remove-orphans"], env=runtime_env, capture_output=True
    )
    if result.returncode != 0:
        raise TeamDeployError("docker compose down --volumes failed:\n" + result.stderr.strip())
    delete_api_keys(stack)


def command_check(args: argparse.Namespace) -> None:
    stack = Stack(args.env_name)
    require_known_stack(stack)
    ensure_docker_running()
    run_checks(stack, http_port=detect_http_port(stack, args.http_port))


def add_env_name_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--env-name",
        default=DEFAULT_ENV_NAME,
        help=(
            "Name of the stack (default: %(default)s). It names the containers and volumes "
            "(cognee-<name>), the keyring service and the state folder ~/.cognee/<name>."
        ),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Manage local cognee team stacks.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    up_parser = subparsers.add_parser("up", help="Start the team stack and run checks.")
    add_env_name_argument(up_parser)
    up_parser.add_argument(
        "--http-port",
        type=int,
        default=8000,
        help="Loopback port published for the cognee API.",
    )
    up_parser.add_argument(
        "--debug-port",
        type=int,
        default=5678,
        help="Loopback port published for debugpy.",
    )
    up_parser.add_argument(
        "--source",
        action="append",
        dest="sources",
        help="Host directory mounted read-only into /sources/<n>.",
    )
    up_parser.add_argument(
        "--image",
        default=None,
        help=(
            "Team API image tag or pinned digest (for example cognee-team:dev). Beats the "
            "COGNEE_IMAGE environment variable, which beats the value saved by an earlier up."
        ),
    )
    up_parser.add_argument(
        "--no-ui",
        action="store_true",
        help=(
            "Do not start the web UI. By default `up` also starts the fork UI on "
            "127.0.0.1:3000 and builds its image from cognee-frontend when it is missing."
        ),
    )
    up_parser.add_argument(
        "--with-ui",
        action="store_true",
        help="Accepted for older commands; the UI is already on by default.",
    )
    up_parser.add_argument(
        "--skip-check",
        action="store_true",
        help="Skip the post-start policy check.",
    )
    up_parser.add_argument(
        "--timeout-seconds",
        type=int,
        default=180,
        help="How long to wait for /health before failing.",
    )
    up_parser.set_defaults(func=command_up)

    down_parser = subparsers.add_parser("down", help="Stop the team stack.")
    add_env_name_argument(down_parser)
    down_parser.set_defaults(func=command_down)

    reset_parser = subparsers.add_parser(
        "reset", help="Stop a stack and permanently delete its databases."
    )
    add_env_name_argument(reset_parser)
    reset_parser.add_argument("--yes", action="store_true", help="Confirm the deletion.")
    reset_parser.set_defaults(func=command_reset)

    check_parser = subparsers.add_parser("check", help="Validate runtime policy pins.")
    add_env_name_argument(check_parser)
    check_parser.add_argument(
        "--http-port",
        type=int,
        default=None,
        help="API port to check (defaults to the saved value).",
    )
    check_parser.set_defaults(func=command_check)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    try:
        args.func(args)
    except TeamDeployError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
