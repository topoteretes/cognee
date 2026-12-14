"""Exercise skill uploads through remember() with real files and no external stores."""

import importlib
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from fastapi import UploadFile

remember_module = importlib.import_module("cognee.api.v1.remember.remember")


@pytest.fixture
def upload_root(tmp_path, monkeypatch, stub_dataset_context):
    root = tmp_path / "skills"
    user = SimpleNamespace(id=uuid4())
    dataset = SimpleNamespace(id=uuid4(), name="skills")
    monkeypatch.setattr(remember_module, "_skill_materialize_root", lambda _: root)
    monkeypatch.setattr(
        remember_module,
        "resolve_authorized_user_datasets",
        AsyncMock(return_value=(user, [dataset])),
    )
    monkeypatch.setattr("cognee.modules.migrations.startup.run_migrations_and_block", AsyncMock())
    monkeypatch.setattr("cognee.modules.engine.operations.setup.setup", AsyncMock())
    monkeypatch.setattr("cognee.modules.tools.ingest_skills.add_data_points", AsyncMock())
    return root


def _upload(filename):
    return UploadFile(file=BytesIO(b"# Review the changes"), filename=filename)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "filename",
    [
        r"C:\docs\SKILL.md",
        "C:/docs/SKILL.md",
        "C:SKILL.md",
        r"\\server\share\SKILL.md",
        r"\docs\SKILL.md",
        "/docs/SKILL.md",
        "../SKILL.md",
        r"docs\..\SKILL.md",
        "docs/SKILL.md:stream",
        ".",
    ],
)
async def test_invalid_name_rejects_batch_before_staging(upload_root, filename):
    first = _upload("review/SKILL.md")
    first.read = AsyncMock(side_effect=AssertionError("Read before validating the batch"))
    with pytest.raises(ValueError, match="Invalid skill filename"):
        await remember_module.remember([first, _upload(filename)], content_type="skills")

    assert not upload_root.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("link_name", ["", "docs"])
async def test_skill_upload_rejects_symlink_outside_root(upload_root, tmp_path, link_name):
    link = upload_root / link_name
    link.parent.mkdir(exist_ok=True)
    outside = tmp_path / "skills-other"
    outside.mkdir()
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError as error:
        if getattr(error, "winerror", None) == 1314:
            pytest.skip("Creating symlinks requires Windows developer mode or privileges")
        raise

    with pytest.raises(ValueError, match="Invalid skill filename"):
        await remember_module.remember(_upload("docs/review/SKILL.md"), content_type="skills")

    assert not list(outside.iterdir())


@pytest.mark.asyncio
async def test_skill_upload_preserves_nested_skill_names(upload_root):
    uploads = [_upload("tools/review/SKILL.md"), _upload(r"tools\lint\SKILL.md")]
    result = await remember_module.remember(uploads, content_type="skills")

    assert {item["name"] for item in result.items} == {"review", "lint"}
    assert not upload_root.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("filename", ["SKILL.md", None])
async def test_single_skill_upload_at_root(upload_root, filename):
    result = await remember_module.remember(_upload(filename), content_type="skills")

    assert [item["name"] for item in result.items] == [upload_root.name]
    assert not upload_root.exists()
