"""A skill upload filename must not be able to name a file outside the staging root.

The skill upload path took the client-sent filename, stripped a leading slash and
rejected any ".." component. A Windows drive-absolute name ("C:\\Windows\\evil.txt")
has no ".." component, and joining it to the staging root yields a drive-absolute
path, so the upload was written outside the staging directory (GHSA-cfx4-mx52-vv2h).

The name is now resolved by _safe_skill_upload_path, which rejects absolute and
drive-qualified names on either platform and checks the resolved destination against
the resolved root before anything is written.
"""

import os
from pathlib import Path, PureWindowsPath

import pytest

from cognee.api.v1.remember.remember import (
    _materialize_uploaded_skill,
    _safe_skill_upload_path,
)

# Names that must never resolve to a path outside the staging root.
HOSTILE_NAMES = [
    # Windows drive-absolute: joins to a path outside the root.
    "C:\\Windows\\System32\\evil.txt",
    "c:/Windows/evil.txt",
    "C:\\evil.txt",
    # Windows drive-relative: still escapes when joined.
    "C:evil.txt",
    # Windows UNC.
    "\\\\host\\share\\evil.txt",
    # POSIX absolute.
    "/etc/cron.d/evil",
    # Traversal.
    "../evil.txt",
    "..\\evil.txt",
    "sub/../../evil.txt",
    # Nothing to name.
    "",
    "   ",
    ".",
]

# The same names minus the empty one: an upload with no filename falls back to
# the default name (SKILL.md) before it is resolved, so it never reaches the
# resolver as an empty name.
HOSTILE_UPLOAD_NAMES = [name for name in HOSTILE_NAMES if name != ""]


class _FakeUpload:
    """Stand-in for the UploadFile the remember router hands to the skills path."""

    def __init__(self, filename, payload=b"# skill"):
        self.filename = filename
        self._payload = payload

    def read(self):
        return self._payload


@pytest.fixture
def staging_root(tmp_path):
    root = tmp_path / "cognee-skills"
    root.mkdir()
    return root


@pytest.mark.parametrize("hostile_name", HOSTILE_NAMES)
def test_hostile_skill_filename_is_rejected(staging_root, hostile_name):
    """No client-sent name may resolve outside the staging root."""
    with pytest.raises(ValueError, match="Invalid skill filename"):
        _safe_skill_upload_path(staging_root, hostile_name)


@pytest.mark.parametrize("hostile_name", HOSTILE_NAMES)
def test_hostile_skill_filename_writes_nothing(staging_root, tmp_path, hostile_name):
    """A rejected name leaves the staging root, and the tree around it, untouched."""
    marker = tmp_path / "marker.txt"

    with pytest.raises(ValueError, match="Invalid skill filename"):
        _safe_skill_upload_path(staging_root, hostile_name)

    assert list(staging_root.iterdir()) == []
    assert not marker.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("hostile_name", HOSTILE_UPLOAD_NAMES)
async def test_materialize_uploaded_skill_rejects_hostile_name(staging_root, hostile_name):
    """The write path itself refuses a hostile name, before anything is written."""
    upload = _FakeUpload(hostile_name)

    with pytest.raises(ValueError, match="Invalid skill filename"):
        await _materialize_uploaded_skill(staging_root, upload)

    assert list(staging_root.iterdir()) == []


@pytest.mark.asyncio
async def test_materialize_uploaded_skill_writes_inside_the_root(staging_root):
    """An ordinary upload still lands in the staging root, under its own name."""
    upload = _FakeUpload("SKILL.md", b"# my skill")

    written = await _materialize_uploaded_skill(staging_root, upload)

    assert written == staging_root / "SKILL.md"
    assert written.read_bytes() == b"# my skill"
    assert staging_root.resolve() in written.resolve().parents


@pytest.mark.asyncio
async def test_materialize_uploaded_skill_keeps_a_nested_name_inside_the_root(staging_root):
    """A relative path in the name is kept, but stays under the staging root."""
    upload = _FakeUpload("nested/dir/SKILL.md", b"# nested skill")

    written = await _materialize_uploaded_skill(staging_root, upload)

    assert written == staging_root / "nested" / "dir" / "SKILL.md"
    assert written.read_bytes() == b"# nested skill"


def test_drive_absolute_name_escapes_the_root_with_the_old_normalization(staging_root):
    """The old normalization let a drive-absolute name out of the root on Windows.

    On Windows the join of a drive-absolute name with the staging root is the
    drive-absolute path itself, so the write landed outside the staging
    directory. The name has no ".." component, so the old check passed it.
    This is spelled out with PureWindowsPath so the regression is covered on
    every platform, not only where the bug was reported.
    """
    hostile_name = "C:\\Windows\\System32\\evil.txt"

    # What the old code computed: a leading slash stripped, ".." rejected, joined.
    old_relative = PureWindowsPath(hostile_name).as_posix().lstrip("/")
    assert ".." not in PureWindowsPath(old_relative).parts
    old_destination = PureWindowsPath(staging_root) / old_relative
    assert old_destination.drive, "the old normalization kept the drive"

    # The new one refuses it.
    with pytest.raises(ValueError, match="Invalid skill filename"):
        _safe_skill_upload_path(staging_root, hostile_name)


@pytest.mark.asyncio
async def test_materialize_uploaded_skill_without_a_filename_uses_the_default_name(staging_root):
    """An upload with no filename keeps the default name, as before."""
    written = await _materialize_uploaded_skill(staging_root, _FakeUpload(""))

    assert written == staging_root / "SKILL.md"
    assert written.read_bytes() == b"# skill"


def test_plain_skill_filename_resolves_inside_the_root(staging_root):
    """A plain name resolves to a path under the root."""
    resolved = _safe_skill_upload_path(staging_root, "SKILL.md")

    assert resolved == staging_root / "SKILL.md"
    assert staging_root.resolve() in resolved.resolve().parents


@pytest.mark.skipif(
    os.name == "nt" or not hasattr(os, "symlink"),
    reason="symlink creation needs a POSIX filesystem",
)
def test_symlinked_directory_inside_the_root_cannot_be_escaped(staging_root, tmp_path):
    """A name under a symlinked directory still cannot leave the staging root."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (staging_root / "link").symlink_to(outside, target_is_directory=True)

    with pytest.raises(ValueError, match="Invalid skill filename"):
        _safe_skill_upload_path(staging_root, "link/escaped.txt")
