"""FR-0033: every DLT provider declares an ignore policy; attachment deny helper."""

import pytest

from cognee.modules.integrations.ingestion import (
    _PROVIDERS,
    attachment_denied,
    provider_ignore_policy,
)

ALLOWED_POLICIES = {"filesystem", "remote-paths", "attachments-only", "records-only"}


def test_every_provider_declares_a_valid_ignore_policy():
    assert _PROVIDERS, "provider registry unexpectedly empty"
    for name, provider in _PROVIDERS.items():
        assert provider.ignore_policy in ALLOWED_POLICIES, name


def test_file_bearing_providers_are_remote_paths():
    assert provider_ignore_policy("google_drive") == "remote-paths"
    assert provider_ignore_policy("dropbox") == "remote-paths"


@pytest.mark.parametrize(
    "filename",
    [".env", "aws_credentials.json", "id_rsa", "server.pem", "notes.tmp", "archive.zip"],
)
def test_attachment_denied_for_builtin_junk_and_secrets(filename):
    assert attachment_denied(filename) is True


@pytest.mark.parametrize("filename", ["notes.md", "report.pdf", "photo.png", "data.csv"])
def test_attachment_allowed_for_ordinary_files(filename):
    assert attachment_denied(filename) is False
