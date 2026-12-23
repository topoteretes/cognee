"""Real git/libcurl must use the pin and refuse redirects to a new destination."""

import importlib
import ipaddress
import os
import ssl
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import AsyncMock

import pytest

from cognee.tasks.code_graph.resolve_repo import _credential_env, _pinned_http_env


@pytest.mark.parametrize("host", ["pinning.invalid", "xn--bcher-kva.attacker.test"])
def test_git_uses_pinned_address_and_refuses_redirects(host):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            self.send_response(302)
            self.send_header("Location", "http://127.0.0.1:1/private")
            self.end_headers()

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://{host}:{server.server_port}/repo.git"
        # Loopback is a test fixture only. Production supplies validate_outbound_url's
        # public addresses; pinning.invalid has no usable public DNS resolution.
        env = _pinned_http_env(url, [ipaddress.ip_address("127.0.0.1")], None)
        result = subprocess.run(
            ["git", "ls-remote", url],
            env={**os.environ, **env},
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        assert result.returncode != 0
        assert len(requests) == 1
        assert "302" in result.stderr
        assert "port 1" not in result.stderr  # No connection to the redirect target.
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_pinning_preserves_scoped_credentials():
    url = "https://github.com/org/repo.git"
    auth = _credential_env("test-token", url)
    result = _pinned_http_env(url, [ipaddress.ip_address("140.82.112.3")], auth)
    assert result["GIT_CONFIG_KEY_0"] == auth["GIT_CONFIG_KEY_0"]
    assert result["GIT_CONFIG_VALUE_0"] == auth["GIT_CONFIG_VALUE_0"]
    values = {
        result[f"GIT_CONFIG_KEY_{i}"]: result[f"GIT_CONFIG_VALUE_{i}"]
        for i in range(int(result["GIT_CONFIG_COUNT"]))
    }
    assert values["http.curloptResolve"] == "github.com:443:140.82.112.3"
    assert values["http.followRedirects"] == "false"
    assert values["http.sslVerify"] == "true"


resolver = importlib.import_module("cognee.tasks.code_graph.resolve_repo")


@pytest.mark.asyncio
@pytest.mark.parametrize("version", ["git version 2.34.1", "not git"])
async def test_old_or_unknown_git_fails_before_network(monkeypatch, version):
    monkeypatch.setattr(resolver, "_pin_capable_git", set())
    monkeypatch.setattr(resolver, "_execute_git", AsyncMock(return_value=(0, version, "")))
    with pytest.raises(resolver.CodeRepositoryError, match="Git 2.37"):
        await resolver._require_pinning_git()


@pytest.mark.asyncio
async def test_git_version_is_checked_once_per_binary(monkeypatch):
    monkeypatch.setattr(resolver, "_pin_capable_git", set())
    execute = AsyncMock(return_value=(0, "git version 2.37.0.windows.1", ""))
    monkeypatch.setattr(resolver, "_execute_git", execute)
    await resolver._require_pinning_git()
    await resolver._require_pinning_git()
    execute.assert_awaited_once()


@pytest.mark.asyncio
async def test_global_credential_helper_survives_but_url_rewrites_do_not(monkeypatch, tmp_path):
    config = tmp_path / "gitconfig"
    config.write_text("""[credential "https://pinning.invalid"]
    helper = "!f() { echo username=test; echo password=test-password; }; f"
[http]
    sslCAInfo = /explicit/ca.pem
[url "http://127.0.0.1/"]
    insteadOf = https://pinning.invalid/
""")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    url = "https://pinning.invalid/repo.git"
    env = resolver._pinned_http_env(
        url, [ipaddress.ip_address("8.8.8.8")], await resolver._http_user_config()
    )
    result = subprocess.run(
        ["git", "credential", "fill"],
        input=f"url={url}\n\n",
        text=True,
        capture_output=True,
        env={**os.environ, **env},
        check=True,
    )
    assert "password=test-password" in result.stdout
    values = {
        env[f"GIT_CONFIG_KEY_{i}"]: env[f"GIT_CONFIG_VALUE_{i}"]
        for i in range(int(env["GIT_CONFIG_COUNT"]))
    }
    assert values["http.sslcainfo"] == "/explicit/ca.pem"
    assert not any(k.startswith("url.") for k in values)


def test_ipv6_literal_needs_no_curl_resolution_entry():
    env = resolver._pinned_http_env(
        "https://[2606:4700:4700::1111]/r.git", [ipaddress.ip_address("2606:4700:4700::1111")], None
    )
    entries = [
        env[f"GIT_CONFIG_VALUE_{i}"]
        for i in range(int(env["GIT_CONFIG_COUNT"]))
        if env[f"GIT_CONFIG_KEY_{i}"] == "http.curloptResolve"
    ]
    assert entries == [""]


@pytest.mark.asyncio
@pytest.mark.parametrize("branch", [None, "dev"])
@pytest.mark.parametrize("existing", [False, True])
async def test_every_http_git_operation_keeps_pin_and_refresh_uses_validated_url(
    monkeypatch, tmp_path, branch, existing
):
    from cognee.tasks.web_scraper import ssrf_protection

    url = "https://public.example/o/r.git"
    monkeypatch.setenv("ALLOW_HTTP_REQUESTS", "true")
    monkeypatch.setattr(
        ssrf_protection,
        "validate_outbound_url",
        AsyncMock(return_value=[ipaddress.ip_address("8.8.8.8")]),
    )
    monkeypatch.setattr(resolver, "_http_user_config", AsyncMock(return_value={}))
    monkeypatch.setattr(resolver, "_require_pinning_git", AsyncMock())
    target = resolver.clone_dir(url, branch, tmp_path)
    if existing:
        (target / ".git").mkdir(parents=True)
        (target / ".git" / "config").write_text(f'[remote "origin"]\nurl = {url}\n')
    git = AsyncMock(return_value=(0, ""))
    monkeypatch.setattr(resolver, "_run_git", git)
    await resolver.resolve_repo_source(url, clones_dir=tmp_path, branch=branch)
    for call in git.await_args_list:
        env = call.kwargs["env"]
        assert "public.example:443:8.8.8.8" in env.values()
        if call.args[0][0] in {"fetch", "pull"}:
            assert url in call.args[0]
            assert "origin" not in call.args[0]


@pytest.mark.asyncio
async def test_mismatched_cached_origin_is_refused_before_fetch(monkeypatch, tmp_path):
    from cognee.tasks.web_scraper import ssrf_protection

    url = "https://public.example/6379/a/b.git"
    monkeypatch.setenv("ALLOW_HTTP_REQUESTS", "true")
    monkeypatch.setattr(
        ssrf_protection,
        "validate_outbound_url",
        AsyncMock(return_value=[ipaddress.ip_address("8.8.8.8")]),
    )
    monkeypatch.setattr(resolver, "_http_user_config", AsyncMock(return_value={}))
    monkeypatch.setattr(resolver, "_require_pinning_git", AsyncMock())
    target = resolver.clone_dir(url, clones_dir=tmp_path)
    (target / ".git").mkdir(parents=True)
    (target / ".git" / "config").write_text(
        '[remote "origin"]\nurl = http://public.example:6379/a/b.git\n'
    )
    git = AsyncMock()
    monkeypatch.setattr(resolver, "_run_git", git)
    with pytest.raises(resolver.CodeRepositoryError, match="different origin"):
        await resolver.resolve_repo_source(url, clones_dir=tmp_path)
    git.assert_not_awaited()


@pytest.mark.parametrize(
    "error", ["fatal: The requested URL returned error: 301", "fatal: HTTP code: 302"]
)
def test_redirect_error_explains_canonical_url(error):
    with pytest.raises(resolver.CodeRepositoryError, match="canonical URL"):
        resolver._raise_on_redirect(error)


@pytest.mark.asyncio
@pytest.mark.parametrize("inherited_no_verify", ["false", "true"])
async def test_real_git_rejects_self_signed_server(monkeypatch, tmp_path, inherited_no_verify):
    from datetime import datetime, timedelta, timezone

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "pinning.invalid")])
    now = datetime.now(timezone.utc)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(days=1))
        .add_extension(x509.SubjectAlternativeName([x509.DNSName("pinning.invalid")]), False)
        .sign(key, hashes.SHA256())
    )
    cert_file, key_file = tmp_path / "cert.pem", tmp_path / "key.pem"
    cert_file.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    key_file.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.load_cert_chain(cert_file, key_file)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("GIT_SSL_NO_VERIFY", inherited_no_verify)
    url = f"https://pinning.invalid:{server.server_port}/repo.git"
    env = _pinned_http_env(url, [ipaddress.ip_address("127.0.0.1")], None)
    try:
        code, _, stderr = await resolver._execute_git(["ls-remote", url], env=env)
        assert code != 0
        assert "certificate" in stderr.lower()
        assert requests == []
        # The same server is reachable when its CA is explicitly trusted.
        code, _, stderr = await resolver._execute_git(
            ["ls-remote", url], env={**env, "GIT_SSL_CAINFO": str(cert_file)}
        )
        assert code != 0  # The fixture serves 404, not a Git repository.
        # Reaching the handler proves TLS succeeded. Git's final error text
        # differs between OpenSSL and Windows Schannel (including TLS shutdown).
        assert len(requests) == 1
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.mark.asyncio
async def test_non_ascii_host_is_refused_before_dns_or_git(monkeypatch, tmp_path):
    from cognee.tasks.web_scraper import ssrf_protection

    monkeypatch.setenv("ALLOW_HTTP_REQUESTS", "true")
    validate = AsyncMock(return_value=[ipaddress.ip_address("8.8.8.8")])
    git = AsyncMock()
    monkeypatch.setattr(ssrf_protection, "validate_outbound_url", validate)
    monkeypatch.setattr(resolver, "_execute_git", git)
    with pytest.raises(resolver.CodeRepositoryError, match="ASCII"):
        await resolver.resolve_repo_source("https://bücher.attacker.test/repo.git", tmp_path)
    validate.assert_not_awaited()
    git.assert_not_awaited()


@pytest.mark.asyncio
async def test_cwd_credentials_are_not_exported_but_trusted_client_settings_survive(
    monkeypatch, tmp_path
):
    global_config = tmp_path / "gitconfig"
    global_config.write_text(
        "[safe]\n directory = /trusted/checkout\n"
        '[http "https://trusted.example/"]\n sslCert = /client/cert.pem\n'
        " sslKey = /client/key.pem\n sslCertPasswordProtected = true\n"
    )
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(global_config))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    checkout = tmp_path / "working-repo"
    subprocess.run(["git", "init", str(checkout)], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(checkout), "config", "http.extraHeader", "Authorization: local-secret"],
        check=True,
    )
    monkeypatch.chdir(checkout)
    env = await resolver._http_user_config()
    values = {
        env[f"GIT_CONFIG_KEY_{i}"]: env[f"GIT_CONFIG_VALUE_{i}"]
        for i in range(int(env["GIT_CONFIG_COUNT"]))
    }
    assert "http.extraheader" not in values
    assert values["safe.directory"] == "/trusted/checkout"
    assert values["http.https://trusted.example/.sslcert"] == "/client/cert.pem"
    assert values["http.https://trusted.example/.sslkey"] == "/client/key.pem"
    assert values["http.https://trusted.example/.sslcertpasswordprotected"] == "true"
