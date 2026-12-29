"""Release checks include late wheels and source distributions on every Python branch."""

import runpy
from datetime import datetime, timezone
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[4]
    / ".agents/skills/cognee-release-deps/scripts/check_dependency_age.py"
)
check_dependency_age = runpy.run_path(str(SCRIPT))["check_dependency_age"]

NOW = datetime(2026, 5, 10, 14, tzinfo=timezone.utc)
AT_CUTOFF = "2026-05-08T14:00:00Z"
TOO_NEW = "2026-05-08T14:00:00.001Z"


@pytest.fixture
def package():
    return {
        "name": "example",
        "version": "1.0",
        "source": {"registry": "https://pypi.org/simple"},
        "sdist": {"upload-time": AT_CUTOFF},
        "wheels": [{"upload-time": "2026-05-08T16:00:00+02:00"}],
    }


def test_accepts_exactly_48_hours_and_skips_only_the_local_project(package):
    root = {"name": "cognee", "source": {"editable": "."}}
    assert check_dependency_age([root, package], NOW) == 2


def test_rejects_a_late_wheel_even_on_an_old_release(package):
    package["wheels"].append({"upload-time": TOO_NEW})
    with pytest.raises(ValueError, match="example==1.0"):
        check_dependency_age([package], NOW)


@pytest.mark.parametrize("sdist", [{"upload-time": TOO_NEW}, {}, {"upload-time": "2026-05-08"}])
def test_rejects_recent_or_unverifiable_source_archives(package, sdist):
    package["sdist"] = sdist
    with pytest.raises(ValueError, match="example==1.0"):
        check_dependency_age([package], NOW)


def test_rejects_unverified_sources(package):
    package["source"] = {"editable": "../other"}
    with pytest.raises(ValueError, match="example==1.0"):
        check_dependency_age([package], NOW)
