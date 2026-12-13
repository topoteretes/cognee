"""Regression tests for outbound SSRF validation on ssh:// and git@ repository specs."""

import importlib
import ipaddress
import os
from unittest.mock import AsyncMock

import pytest

from cognee.tasks.web_scraper import ssrf_protection as ssrf_module

resolve_module = importlib.import_module("cognee.tasks.code_graph.resolve_repo")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url",
    [
        "ssh://127.0.0.1:8273/x.git",
        "ssh://git@127.0.0.1/org/repo.git",
        "ssh://[::1]:8273/x.git",
        "ssh://169.254.169.254/x.git",
        "ssh://10.0.0.5/org/repo.git",
        "git@127.0.0.1:org/repo.git",
        "git@[::1]:org/repo.git",
        "git@192.168.1.10:org/repo.git",
    ],
)
async def test_ssh_internal_ip_literals_are_refused_before_git(monkeypatch, tmp_path, url):
    monkeypatch.setenv("ALLOW_HTTP_REQUESTS", "true")
    monkeypatch.delenv("COGNEE_ALLOWED_GIT_SSH_HOSTS", raising=False)
    run_git = AsyncMock()
    monkeypatch.setattr(resolve_module, "_run_git", run_git)

    with pytest.raises(resolve_module.CodeRepositoryError, match="Refusing to clone") as error:
        await resolve_module.resolve_repo_source(url, clones_dir=tmp_path)

    assert error.value.status_code == 403
    run_git.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url",
    [
        "ssh://git@internal.example/org/repo.git",
        "git@internal.example:org/repo.git",
    ],
)
async def test_ssh_hostname_resolving_to_internal_ip_is_refused(monkeypatch, tmp_path, url):
    monkeypatch.setenv("ALLOW_HTTP_REQUESTS", "true")
    monkeypatch.delenv("COGNEE_ALLOWED_GIT_SSH_HOSTS", raising=False)

    async def fake_resolve(_host):
        return [ipaddress.ip_address("127.0.0.1")]

    monkeypatch.setattr(ssrf_module, "_resolve_host_ips", fake_resolve)
    run_git = AsyncMock()
    monkeypatch.setattr(resolve_module, "_run_git", run_git)

    with pytest.raises(resolve_module.CodeRepositoryError, match="Refusing to clone") as error:
        await resolve_module.resolve_repo_source(url, clones_dir=tmp_path)

    assert error.value.status_code == 403
    run_git.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url",
    [
        "ssh:///x.git",
        "ssh://git@/x.git",
        "git@:org/repo.git",
        "git@no-colon-host",
    ],
)
async def test_ssh_missing_or_malformed_host_is_refused(monkeypatch, tmp_path, url):
    monkeypatch.setenv("ALLOW_HTTP_REQUESTS", "true")
    monkeypatch.delenv("COGNEE_ALLOWED_GIT_SSH_HOSTS", raising=False)
    run_git = AsyncMock()
    monkeypatch.setattr(resolve_module, "_run_git", run_git)

    with pytest.raises(resolve_module.CodeRepositoryError, match="Refusing to clone") as error:
        await resolve_module.resolve_repo_source(url, clones_dir=tmp_path)

    assert error.value.status_code == 403
    run_git.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url",
    [
        "ssh://git@github.com/org/repo.git",
        "git@github.com:org/repo.git",
    ],
)
async def test_ssh_public_host_is_allowed(monkeypatch, tmp_path, url):
    monkeypatch.setenv("ALLOW_HTTP_REQUESTS", "true")
    monkeypatch.delenv("COGNEE_ALLOWED_GIT_SSH_HOSTS", raising=False)

    async def fake_resolve(_host):
        return [ipaddress.ip_address("140.82.121.4")]

    monkeypatch.setattr(ssrf_module, "_resolve_host_ips", fake_resolve)
    run_git = AsyncMock(return_value=(0, ""))
    monkeypatch.setattr(resolve_module, "_run_git", run_git)

    resolved = await resolve_module.resolve_repo_source(url, clones_dir=tmp_path)

    assert resolved.parent == tmp_path
    assert run_git.await_args_list[0].args[0][0] == "clone"


@pytest.mark.asyncio
async def test_allowed_git_ssh_hosts_permits_explicitly_allowlisted_internal_hosts(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("ALLOW_HTTP_REQUESTS", "true")
    monkeypatch.setenv("COGNEE_ALLOWED_GIT_SSH_HOSTS", "git.internal.corp, 127.0.0.1")

    async def fake_resolve(_host):
        return [ipaddress.ip_address("10.0.0.5")]

    monkeypatch.setattr(ssrf_module, "_resolve_host_ips", fake_resolve)
    run_git = AsyncMock(return_value=(0, ""))
    monkeypatch.setattr(resolve_module, "_run_git", run_git)

    resolved_scp = await resolve_module.resolve_repo_source(
        "git@127.0.0.1:org/repo.git", clones_dir=tmp_path
    )
    resolved_ssh = await resolve_module.resolve_repo_source(
        "ssh://git@git.internal.corp/org/repo.git", clones_dir=tmp_path
    )
    assert resolved_scp.parent == tmp_path
    assert resolved_ssh.parent == tmp_path
    clone_calls = [call.args[0] for call in run_git.await_args_list if call.args[0][0] == "clone"]
    assert len(clone_calls) == 2

    # Non-allowlisted SSH host and http(s) to allowlisted host remain blocked.
    with pytest.raises(resolve_module.CodeRepositoryError, match="Refusing to clone") as ssh_err:
        await resolve_module.resolve_repo_source("ssh://127.0.0.2/x.git", clones_dir=tmp_path)
    assert ssh_err.value.status_code == 403

    with pytest.raises(resolve_module.CodeRepositoryError, match="Refusing to clone") as http_err:
        await resolve_module.resolve_repo_source("http://127.0.0.1/x.git", clones_dir=tmp_path)
    assert http_err.value.status_code == 403


@pytest.mark.asyncio
async def test_run_git_isolates_ssh_config_and_proxy_command(monkeypatch, tmp_path):
    monkeypatch.setenv("GIT_SSH_COMMAND", "ssh -F /tmp/evil_ssh_config")
    captured_env = {}

    class FakeProcess:
        returncode = 0

        async def communicate(self):
            return b"", b""

    async def fake_exec(*args, **kwargs):
        captured_env.update(kwargs["env"])
        return FakeProcess()

    monkeypatch.setattr(resolve_module.asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(resolve_module.shutil, "which", lambda _name: "/usr/bin/git")

    returncode, _stderr = await resolve_module._run_git(
        ["clone", "git@github.com:org/repo.git", str(tmp_path / "repo")]
    )

    assert returncode == 0
    assert captured_env["GIT_SSH_COMMAND"] == f"ssh -F {os.devnull} -o ProxyCommand=none"
