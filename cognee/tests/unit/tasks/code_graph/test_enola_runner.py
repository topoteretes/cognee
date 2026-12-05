import asyncio
import importlib
import json

import pytest

enola_module = importlib.import_module("cognee.tasks.code_graph.enola")


def _make_fake_binary(tmp_path):
    fake_binary = tmp_path / "enola"
    fake_binary.write_text("#!/bin/sh\nexit 0\n")
    fake_binary.chmod(0o755)
    return fake_binary


def test_find_enola_binary_missing_raises(monkeypatch, tmp_path):
    monkeypatch.delenv("ENOLA_PATH", raising=False)
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    monkeypatch.setenv("PATH", str(empty_dir))
    # The enola-cli wheel may be installed in the test environment; hide it too.
    monkeypatch.setattr(enola_module.sysconfig, "get_path", lambda name: str(empty_dir))

    with pytest.raises(enola_module.EnolaNotInstalledError):
        enola_module.find_enola_binary()


def test_find_enola_binary_respects_enola_path_override(monkeypatch, tmp_path):
    fake_binary = _make_fake_binary(tmp_path)
    monkeypatch.setenv("ENOLA_PATH", str(fake_binary))
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    monkeypatch.setenv("PATH", str(empty_dir))

    assert enola_module.find_enola_binary() == str(fake_binary)


@pytest.mark.parametrize(
    ("system", "binary_name"),
    [("Linux", "enola"), ("Darwin", "enola"), ("Windows", "enola.exe")],
)
def test_find_enola_binary_prefers_environment_scripts_dir(
    monkeypatch, tmp_path, system, binary_name
):
    """The enola-cli wheel installs the binary next to the interpreter; that wins over PATH.

    The wheel's console-script shim is ``enola.exe`` on Windows and ``enola``
    everywhere else, and the lookup builds that name from ``platform.system()``.
    The platform is driven here rather than inherited from the host so all three
    names are covered on every runner: a fixture that only matched the host's
    naming passed on Linux and macOS while failing on Windows for the whole
    lifetime of the test.
    """
    monkeypatch.delenv("ENOLA_PATH", raising=False)
    monkeypatch.setattr(enola_module.platform, "system", lambda: system)
    scripts_dir = tmp_path / "venv-bin"
    scripts_dir.mkdir()
    wheel_binary = scripts_dir / binary_name
    wheel_binary.write_text("#!/bin/sh\n")
    wheel_binary.chmod(0o755)
    monkeypatch.setattr(enola_module.sysconfig, "get_path", lambda name: str(scripts_dir))
    monkeypatch.setattr(enola_module.shutil, "which", lambda _name: "/usr/local/bin/enola")

    assert enola_module.find_enola_binary() == str(wheel_binary)


def test_find_enola_binary_falls_back_to_path_when_scripts_dir_has_none(monkeypatch, tmp_path):
    monkeypatch.delenv("ENOLA_PATH", raising=False)
    monkeypatch.setattr(enola_module.sysconfig, "get_path", lambda name: str(tmp_path))
    monkeypatch.setattr(enola_module.shutil, "which", lambda _name: "/usr/local/bin/enola")

    assert enola_module.find_enola_binary() == "/usr/local/bin/enola"


def test_find_enola_binary_invalid_enola_path_raises(monkeypatch, tmp_path):
    monkeypatch.setenv("ENOLA_PATH", str(tmp_path / "does_not_exist"))

    with pytest.raises(enola_module.EnolaNotInstalledError):
        enola_module.find_enola_binary()


class _FakeProcess:
    def __init__(self, returncode, stderr=b"", stdout=b""):
        self.returncode = returncode
        self._stderr = stderr
        self._stdout = stdout
        self.stdin_received = None
        self.killed = False

    async def communicate(self, input=None):
        self.stdin_received = input
        return self._stdout, self._stderr

    def kill(self):
        self.killed = True

    async def wait(self):
        pass


@pytest.mark.asyncio
async def test_run_enola_generate_nonzero_exit_raises_with_stderr(monkeypatch, tmp_path):
    fake_binary = _make_fake_binary(tmp_path)
    monkeypatch.setenv("ENOLA_PATH", str(fake_binary))
    repo_path = tmp_path / "repo"
    repo_path.mkdir()

    async def fake_create_subprocess_exec(*args, **kwargs):
        return _FakeProcess(returncode=3, stderr=b"parse failure: boom")

    monkeypatch.setattr(enola_module.asyncio, "create_subprocess_exec", fake_create_subprocess_exec)

    with pytest.raises(enola_module.EnolaSnapshotError) as exc_info:
        await enola_module.run_enola_generate(repo_path)

    assert "boom" in str(exc_info.value)


@pytest.mark.asyncio
async def test_run_enola_generate_missing_facts_raises(monkeypatch, tmp_path):
    fake_binary = _make_fake_binary(tmp_path)
    monkeypatch.setenv("ENOLA_PATH", str(fake_binary))
    repo_path = tmp_path / "repo"
    repo_path.mkdir()

    async def fake_create_subprocess_exec(*args, **kwargs):
        return _FakeProcess(returncode=0)

    monkeypatch.setattr(enola_module.asyncio, "create_subprocess_exec", fake_create_subprocess_exec)

    with pytest.raises(enola_module.EnolaSnapshotError):
        await enola_module.run_enola_generate(repo_path)


@pytest.mark.asyncio
async def test_run_enola_generate_returns_snapshot_dir(monkeypatch, tmp_path):
    fake_binary = _make_fake_binary(tmp_path)
    monkeypatch.setenv("ENOLA_PATH", str(fake_binary))
    repo_path = tmp_path / "repo"
    repo_path.mkdir()

    async def fake_create_subprocess_exec(*args, **kwargs):
        snapshot_dir = repo_path / ".enola"
        snapshot_dir.mkdir(exist_ok=True)
        (snapshot_dir / "facts.jsonl").write_text('{"kind": "module", "name": "app"}\n')
        return _FakeProcess(returncode=0)

    monkeypatch.setattr(enola_module.asyncio, "create_subprocess_exec", fake_create_subprocess_exec)

    snapshot_dir = await enola_module.run_enola_generate(repo_path)

    assert snapshot_dir == repo_path / ".enola"
    assert (snapshot_dir / "facts.jsonl").is_file()


# --- clusters: the config is rendered from the members and never persisted ---

CLUSTER_OUTPUT_DIR = ".enola-7d4e1c2a-0000-4000-8000-000000000000"


def test_render_cluster_config_sets_output_dirs_lists_absolute_paths_and_disables_history(
    tmp_path,
):
    odd = tmp_path / "re: po"

    cluster_dir = tmp_path / "clusters" / "ds: 1"

    config = enola_module.render_cluster_config(
        [tmp_path / "golf", odd], CLUSTER_OUTPUT_DIR, cluster_dir
    )

    # Paths are JSON-quoted (so Windows backslashes are escaped, and a path
    # with YAML punctuation stays one scalar), absolute, in cluster order.
    golf = json.dumps(str(tmp_path / "golf"))
    assert config == (
        f'output:\n  dir: "{CLUSTER_OUTPUT_DIR}"\n'
        f"  cluster_dir: {json.dumps(str(cluster_dir))}\n"
        f"repos:\n  - {golf}\n  - {json.dumps(str(odd))}\nhistory:\n  enabled: false\n"
    )


def _cluster_repos(tmp_path):
    golf, ui = tmp_path / "golf", tmp_path / "ui"
    golf.mkdir()
    ui.mkdir()
    return golf, ui


def _capture_subprocess(monkeypatch, on_run):
    calls = []

    async def fake_create_subprocess_exec(*args, **kwargs):
        process = _FakeProcess(returncode=0)
        calls.append((args, kwargs, process))
        on_run()
        return process

    monkeypatch.setattr(enola_module.asyncio, "create_subprocess_exec", fake_create_subprocess_exec)
    return calls


@pytest.mark.asyncio
async def test_run_enola_cluster_pipes_the_config_and_writes_no_file(monkeypatch, tmp_path):
    fake_binary = _make_fake_binary(tmp_path)
    monkeypatch.setenv("ENOLA_PATH", str(fake_binary))
    monkeypatch.setattr(enola_module, "_config_via_stdin", lambda: True)
    golf, ui = _cluster_repos(tmp_path)

    cluster_dir = tmp_path / "clusters" / "dataset"

    def write_snapshot():
        cluster_dir.mkdir(parents=True, exist_ok=True)
        (cluster_dir / "facts.jsonl").write_text("")

    calls = _capture_subprocess(monkeypatch, write_snapshot)

    snapshot_dir = await enola_module.run_enola_cluster(
        [golf, ui], CLUSTER_OUTPUT_DIR, cluster_dir, timeout=5.0
    )

    # The cluster's graph is read from its own directory, not from a member.
    assert snapshot_dir == cluster_dir
    (args, kwargs, process), *_ = calls
    assert args == (str(fake_binary), "--generate", "/dev/stdin")
    assert kwargs["stdin"] == asyncio.subprocess.PIPE
    assert (
        process.stdin_received
        == enola_module.render_cluster_config([golf, ui], CLUSTER_OUTPUT_DIR, cluster_dir).encode()
    )
    # Neutral working directory, nothing written next to the repositories.
    assert kwargs["cwd"] not in {str(golf), str(ui)}
    assert not list(tmp_path.rglob("*.yaml"))


@pytest.mark.asyncio
async def test_run_enola_cluster_on_windows_uses_a_temporary_file_it_removes(monkeypatch, tmp_path):
    fake_binary = _make_fake_binary(tmp_path)
    monkeypatch.setenv("ENOLA_PATH", str(fake_binary))
    # Patch the seam, not os.name: a patched os.name makes pathlib refuse to
    # build paths on this interpreter, and pytest's reporter with it.
    monkeypatch.setattr(enola_module, "_config_via_stdin", lambda: False)
    monkeypatch.setattr(enola_module.tempfile, "gettempdir", lambda: str(tmp_path))
    golf, ui = _cluster_repos(tmp_path)
    seen_configs = []

    cluster_dir = tmp_path / "clusters" / "dataset"

    def write_snapshot():
        cluster_dir.mkdir(parents=True, exist_ok=True)
        (cluster_dir / "facts.jsonl").write_text("")
        # The config exists while enola runs ...
        seen_configs.extend(path.read_text() for path in tmp_path.glob("cognee-enola-cluster-*"))

    calls = _capture_subprocess(monkeypatch, write_snapshot)

    await enola_module.run_enola_cluster([golf, ui], CLUSTER_OUTPUT_DIR, cluster_dir, timeout=5.0)

    (args, _kwargs, process), *_ = calls
    assert args[:2] == (str(fake_binary), "--generate")
    assert args[2].endswith(".yaml") and process.stdin_received is None
    assert seen_configs == [
        enola_module.render_cluster_config([golf, ui], CLUSTER_OUTPUT_DIR, cluster_dir)
    ]
    # ... and is gone once it has exited.
    assert not list(tmp_path.glob("cognee-enola-cluster-*"))


@pytest.mark.asyncio
async def test_run_enola_cluster_rejects_a_missing_repository_before_running(monkeypatch, tmp_path):
    fake_binary = _make_fake_binary(tmp_path)
    monkeypatch.setenv("ENOLA_PATH", str(fake_binary))
    golf, _ui = _cluster_repos(tmp_path)
    calls = _capture_subprocess(monkeypatch, lambda: None)

    with pytest.raises(enola_module.EnolaSnapshotError):
        await enola_module.run_enola_cluster(
            [golf, tmp_path / "gone"], CLUSTER_OUTPUT_DIR, tmp_path / "clusters" / "dataset"
        )

    assert calls == []


def _fake_command(monkeypatch, tmp_path, process):
    """Run enola commands against ``process``; returns the recorded exec calls."""
    monkeypatch.setenv("ENOLA_PATH", str(_make_fake_binary(tmp_path)))
    calls = []

    async def fake_create_subprocess_exec(*args, **kwargs):
        calls.append((args, kwargs))
        return process

    monkeypatch.setattr(enola_module.asyncio, "create_subprocess_exec", fake_create_subprocess_exec)
    return calls


@pytest.mark.asyncio
async def test_run_enola_command_returns_exit_code_and_stdout(monkeypatch, tmp_path):
    process = _FakeProcess(returncode=0, stdout=b'{"status": "clean"}', stderr=b"[engine] noise")
    calls = _fake_command(monkeypatch, tmp_path, process)

    result = await enola_module.run_enola_command(
        ["check", "-format=json", "-base=main", str(tmp_path)], tmp_path, 30.0, "the repo"
    )

    assert result == enola_module.EnolaCommandResult(returncode=0, stdout='{"status": "clean"}')
    (args, kwargs) = calls[0]
    assert args == (
        str(tmp_path / "enola"),
        "check",
        "-format=json",
        "-base=main",
        str(tmp_path),
    )
    assert kwargs["cwd"] == str(tmp_path)
    assert kwargs["stdin"] is None
    assert kwargs["env"]["ENOLA_NO_UPDATE_CHECK"] == "1"


@pytest.mark.asyncio
@pytest.mark.parametrize("returncode", [1, 3])
async def test_run_enola_command_returns_an_answering_exit_code(monkeypatch, tmp_path, returncode):
    """check exits 1 for a regression and 3 for a declined baseline: verdicts, not crashes."""
    process = _FakeProcess(returncode=returncode, stdout=b'{"status": "regression"}')
    _fake_command(monkeypatch, tmp_path, process)

    result = await enola_module.run_enola_command(
        ["check"], tmp_path, 30.0, "the repo", answer_exit_codes=frozenset({1, 3})
    )

    assert result.returncode == returncode
    assert result.stdout == '{"status": "regression"}'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("returncode", "answer_exit_codes"),
    [
        (2, frozenset({1, 3})),  # enola's own "could not run"
        (1, frozenset()),  # a command that gives exit 1 no meaning
        (3, frozenset({1})),
        (-9, frozenset({1, 3})),  # killed
    ],
)
async def test_run_enola_command_raises_when_the_command_could_not_run(
    monkeypatch, tmp_path, returncode, answer_exit_codes
):
    process = _FakeProcess(
        returncode=returncode,
        stdout=b"No baseline pinned",
        stderr=b"enola check: --base nosuchref: no such commit or ref",
    )
    _fake_command(monkeypatch, tmp_path, process)

    with pytest.raises(enola_module.EnolaCommandError) as exc_info:
        await enola_module.run_enola_command(
            ["check"], tmp_path, 30.0, "the repo", answer_exit_codes=answer_exit_codes
        )

    assert exc_info.value.status_code == 422
    assert f"exited with code {returncode}" in exc_info.value.message
    assert "no such commit or ref" in exc_info.value.message
    assert "No baseline pinned" in exc_info.value.message
    assert not isinstance(exc_info.value, enola_module.EnolaSnapshotError)


@pytest.mark.asyncio
async def test_run_enola_command_feeds_stdin(monkeypatch, tmp_path):
    process = _FakeProcess(returncode=0, stdout=b"[]")
    calls = _fake_command(monkeypatch, tmp_path, process)

    await enola_module.run_enola_command(
        ["coverage", "-json", "/dev/stdin"], tmp_path, 30.0, "the cluster", stdin_data=b"repos:"
    )

    assert process.stdin_received == b"repos:"
    assert calls[0][1]["stdin"] == asyncio.subprocess.PIPE


@pytest.mark.asyncio
async def test_run_enola_command_kills_a_run_past_its_timeout(monkeypatch, tmp_path):
    class _HangingProcess(_FakeProcess):
        async def communicate(self, input=None):
            await asyncio.sleep(30)

    process = _HangingProcess(returncode=None)
    _fake_command(monkeypatch, tmp_path, process)

    with pytest.raises(enola_module.EnolaSnapshotError) as exc_info:
        await enola_module.run_enola_command(["flows"], tmp_path, 0.01, "the repo")

    assert "timed out" in exc_info.value.message
    assert process.killed


@pytest.mark.asyncio
async def test_run_enola_command_without_a_binary_raises_not_installed(monkeypatch, tmp_path):
    monkeypatch.setenv("ENOLA_PATH", str(tmp_path / "missing"))

    with pytest.raises(enola_module.EnolaNotInstalledError):
        await enola_module.run_enola_command(["flows"], tmp_path, 30.0, "the repo")


@pytest.mark.asyncio
async def test_enola_version_reads_the_release_manifest(monkeypatch, tmp_path):
    process = _FakeProcess(returncode=0, stdout=b'{"version":"0.5.4","extractor_version":"v724"}')
    calls = _fake_command(monkeypatch, tmp_path, process)

    assert await enola_module.enola_version() == "0.5.4"
    assert calls[0][0][1:] == ("--version", "--json")
