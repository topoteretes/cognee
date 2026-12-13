import pytest

from cognee.modules.conflicts import methods


@pytest.fixture(autouse=True)
def explanations_are_written(monkeypatch):
    """These tests exercise the release that writes explanations."""
    monkeypatch.setattr(methods, "EXPLANATIONS_WRITABLE", True)
