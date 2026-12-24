"""Fail-closed listing (E12), root guards, options and exclude validation."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from cognee.modules.integrations.local_folder.options import LocalFolderOptions
from cognee.modules.integrations.local_folder.service import (
    BlockedRunError,
    escape_exclude_path,
    list_source_files,
    roots_overlap,
    run_guards,
)
from cognee.tasks.ingestion.resolve_data_directories import FailClosedListingError


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / ".cognee").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("COGNEE_ALLOWED_LOCAL_FILE_ROOTS", raising=False)
    monkeypatch.delenv("COGNEE_SOURCE_1_HOST", raising=False)
    monkeypatch.delenv("COGNEE_SOURCE_2_HOST", raising=False)
    monkeypatch.delenv("COGNEE_SOURCE_3_HOST", raising=False)
    return home


def test_fail_closed_listing_raises_on_unreadable_subdirectory(tmp_path):
    root = tmp_path / "root"
    (root / "open").mkdir(parents=True)
    (root / "open" / "a.md").write_text("a")
    sealed = root / "sealed"
    sealed.mkdir()
    (sealed / "b.md").write_text("b")
    sealed.chmod(0o000)
    try:
        with pytest.raises(FailClosedListingError):
            list_source_files(root, LocalFolderOptions())
    finally:
        sealed.chmod(0o755)


def test_fail_closed_listing_raises_on_symlink(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    (root / "a.md").write_text("a")
    (root / "link.md").symlink_to(root / "a.md")
    with pytest.raises(FailClosedListingError):
        list_source_files(root, LocalFolderOptions())


def test_fail_closed_listing_raises_on_symlink_dir(tmp_path):
    root = tmp_path / "root"
    (root / "real").mkdir(parents=True)
    (root / "real" / "a.md").write_text("a")
    (root / "linked").symlink_to(root / "real", target_is_directory=True)
    with pytest.raises(FailClosedListingError):
        list_source_files(root, LocalFolderOptions())


def test_ignored_symlink_file_does_not_block_listing(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    (root / "a.md").write_text("a")
    (root / "link.md").symlink_to(root / "a.md")
    (root / ".cogneeignore").write_text("link.md\n")
    listing = list_source_files(root, LocalFolderOptions())
    assert set(listing.listed) == {"a.md"}


def test_ignored_symlink_dir_does_not_block_listing(tmp_path):
    root = tmp_path / "root"
    (root / "real").mkdir(parents=True)
    (root / "real" / "a.md").write_text("a")
    (root / "linked").symlink_to(root / "real", target_is_directory=True)
    (root / ".cogneeignore").write_text("linked/\n")
    listing = list_source_files(root, LocalFolderOptions())
    assert set(listing.listed) == {"real/a.md"}


def test_excluded_symlink_file_does_not_block_listing(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    (root / "a.md").write_text("a")
    (root / "link.md").symlink_to(root / "a.md")
    listing = list_source_files(root, LocalFolderOptions(exclude=["link.md"]))
    assert set(listing.listed) == {"a.md"}


def test_listing_hashes_and_skips_with_reasons(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    (root / "a.md").write_text("alpha")
    (root / "secret.pem").write_text("nope")
    listing = list_source_files(root, LocalFolderOptions())
    assert set(listing.listed) == {"a.md"}
    assert listing.has_entries is True
    assert ("secret.pem", "built-in") in listing.skipped


def test_documents_only_limits_the_set(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    (root / "a.md").write_text("a")
    (root / "b.txt").write_text("b")
    (root / "c.html").write_text("<p>c</p>")
    listing = list_source_files(root, LocalFolderOptions(documents_only=True))
    assert set(listing.listed) == {"a.md", "c.html"}


def test_documents_pin_limits_explicit_false_to_document_ceiling(tmp_path, monkeypatch):
    monkeypatch.setenv("COGNEE_DOCUMENTS_ONLY", "true")
    root = tmp_path / "root"
    root.mkdir()
    (root / "a.md").write_text("a")
    (root / "b.txt").write_text("b")
    (root / "c.py").write_text("print('c')")
    (root / "d.pdf").write_bytes(b"%PDF")
    listing = list_source_files(root, LocalFolderOptions(documents_only=False))
    assert set(listing.listed) == {"a.md", "b.txt", "d.pdf"}
    assert ("c.py", "non-document") in listing.skipped


def _extensionless_tree(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    (root / "a.md").write_text("a")
    (root / "Makefile").write_text("all:\n\techo x\n")
    (root / "LICENSE").write_text("MIT")
    return root


def test_documents_pin_source_listing_skips_extensionless_files(tmp_path, monkeypatch):
    # FR-0035 review N4: a walk needs a real document extension.
    monkeypatch.setenv("COGNEE_DOCUMENTS_ONLY", "true")
    root = _extensionless_tree(tmp_path)
    listing = list_source_files(root, LocalFolderOptions(documents_only=False))
    assert set(listing.listed) == {"a.md"}
    assert ("Makefile", "non-document") in listing.skipped
    assert ("LICENSE", "non-document") in listing.skipped


def test_documents_pin_directory_walk_skips_extensionless_files(tmp_path, monkeypatch):
    from cognee.tasks.ingestion.resolve_data_directories import list_local_directory_files

    monkeypatch.setenv("COGNEE_DOCUMENTS_ONLY", "true")
    root = _extensionless_tree(tmp_path)
    found = {Path(p).name for p in list_local_directory_files(root, ingesting=True)}
    assert found == {"a.md"}


def test_documents_pin_defaults_source_to_prose_and_reports_skip_reason(tmp_path, monkeypatch):
    monkeypatch.setenv("COGNEE_DOCUMENTS_ONLY", "true")
    root = tmp_path / "root"
    root.mkdir()
    (root / "a.md").write_text("a")
    (root / "b.py").write_text("print('b')")
    (root / "c.txt").write_text("c")
    listing = list_source_files(root, LocalFolderOptions(documents_only=None))
    assert set(listing.listed) == {"a.md"}
    assert ("b.py", "documents-only") in listing.skipped
    assert ("c.txt", "documents-only") in listing.skipped


def test_root_overlap_predicate():
    from pathlib import Path

    assert roots_overlap(Path("/r/docs"), Path("/r/docs"))
    assert roots_overlap(Path("/r"), Path("/r/docs"))
    assert roots_overlap(Path("/r/docs"), Path("/r"))
    assert not roots_overlap(Path("/r/docs"), Path("/r/docs-old"))
    assert not roots_overlap(Path("/sources/1/docs"), Path("/sources/1/docs-old"))


def _credential(metadata):
    return SimpleNamespace(provider_metadata=metadata, provider_account_id="x")


def test_guard_mount_changed(tmp_path, monkeypatch):
    root = tmp_path / "slot"
    root.mkdir()
    slots = tmp_path / "sources"
    (slots / "1").mkdir(parents=True)
    real_root = slots / "1" / "docs"
    real_root.mkdir()
    monkeypatch.setenv("COGNEE_SOURCE_1_HOST", "/host/new")
    monkeypatch.setenv("COGNEE_SOURCE_2_HOST", "")
    monkeypatch.setenv("COGNEE_SOURCE_3_HOST", "")
    monkeypatch.setattr(
        "cognee.modules.integrations.local_folder.service.team_slots",
        lambda: [(1, slots / "1", "/host/new"), (2, slots / "2", None), (3, slots / "3", None)],
    )
    credential = _credential(
        {"slot_host_path": "/host/old", "requires_preview": False, "preview_generation": 1}
    )
    with pytest.raises(BlockedRunError) as raised:
        run_guards(
            credential,
            real_root,
            mode="preview",
            trigger="ui",
            members_exist=True,
            listing=None,
            classified=None,
        )
    assert raised.value.reason == "mount_changed"


def test_guard_empty_root_with_members(tmp_path):
    root = tmp_path / "empty"
    root.mkdir()
    listing = list_source_files(root, LocalFolderOptions())
    assert listing.has_entries is False
    credential = _credential({"requires_preview": False})
    with pytest.raises(BlockedRunError) as raised:
        run_guards(
            credential,
            root,
            mode="apply",
            trigger="ui",
            members_exist=True,
            listing=listing,
            classified=[],
        )
    assert raised.value.reason == "root_empty_with_members"


def test_guard_scheduled_forget_all_but_manual_allowed(tmp_path):
    from cognee.modules.integrations.local_folder.classify import (
        CLASS_MISSING,
        ClassifiedFile,
    )

    root = tmp_path / "root"
    root.mkdir()
    (root / ".cogneeignore").write_text("", encoding="utf-8")  # FR-0033 gate
    (root / "keep.txt").write_text("x")
    rows = [ClassifiedFile("a.md", CLASS_MISSING, "forget", data_id="id-a")]
    credential = _credential({"requires_preview": False})
    listing = list_source_files(root, LocalFolderOptions())
    with pytest.raises(BlockedRunError) as raised:
        run_guards(
            credential,
            root,
            mode="apply",
            trigger="schedule",
            members_exist=True,
            listing=listing,
            classified=rows,
        )
    assert raised.value.reason == "would_forget_all"
    # Manual apply carries it out (after its preview).
    run_guards(
        credential,
        root,
        mode="apply",
        trigger="ui",
        members_exist=True,
        listing=listing,
        classified=rows,
    )


def test_guard_requires_preview():
    credential = _credential({"requires_preview": True})
    from pathlib import Path

    with pytest.raises(BlockedRunError) as raised:
        run_guards(
            credential,
            Path("/"),
            mode="apply",
            trigger="ui",
            members_exist=False,
            listing=None,
            classified=None,
        )
    # The missing-root guard fires first for "/"; use an existing dir instead.
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        with pytest.raises(BlockedRunError) as raised:
            run_guards(
                credential,
                Path(tmp),
                mode="apply",
                trigger="schedule",
                members_exist=False,
                listing=None,
                classified=None,
            )
        assert raised.value.reason == "requires_preview"


def test_options_validation():
    with pytest.raises(ValueError):
        LocalFolderOptions(processing_mode="sequential", data_per_batch=5).validate()
    LocalFolderOptions(processing_mode="sequential", data_per_batch=1).validate()
    LocalFolderOptions(processing_mode="sequential", chunks_per_batch=16).validate()
    with pytest.raises(ValueError):
        LocalFolderOptions(processing_mode="bogus").validate()
    with pytest.raises(ValueError):
        LocalFolderOptions(data_per_batch=0).validate()


def test_escape_exclude_path_escapes_glob_characters():
    assert escape_exclude_path("a*b?.md") == "a\\*b\\?.md"
    assert escape_exclude_path("!important.md").startswith("\\!")


def test_exclude_reinclude_clashing_with_global_is_rejected(isolated_home):
    (isolated_home / ".cognee" / ".cogneeignore").write_text("*.pem\n")
    from cognee.modules.integrations.local_folder.service import _validate_exclude_patterns

    with pytest.raises(ValueError):
        _validate_exclude_patterns(["!*.pem"])
    _validate_exclude_patterns(["!notes.md"])
    _validate_exclude_patterns(["*.log"])


def _slots_under(tmp_path, monkeypatch, hosts):
    """Point team_slots() at tmp_path/sources/<n> with the given host pins."""
    from pathlib import Path

    slots_root = tmp_path / "sources"
    slots = []
    for number in (1, 2, 3):
        (slots_root / str(number)).mkdir(parents=True, exist_ok=True)
        slots.append((number, slots_root / str(number), hosts.get(number)))
    monkeypatch.setattr(
        "cognee.modules.integrations.local_folder.service.team_slots", lambda: slots
    )
    return slots_root


def test_guard_missing_root_and_file_root(tmp_path):
    credential = _credential({"requires_preview": False})
    with pytest.raises(BlockedRunError) as missing:
        run_guards(
            credential,
            tmp_path / "nope",
            mode="preview",
            trigger="ui",
            members_exist=False,
            listing=None,
            classified=None,
        )
    assert missing.value.reason == "root_missing"

    file_root = tmp_path / "file.md"
    file_root.write_text("x")
    with pytest.raises(BlockedRunError) as not_dir:
        run_guards(
            credential,
            file_root,
            mode="preview",
            trigger="ui",
            members_exist=False,
            listing=None,
            classified=None,
        )
    assert not_dir.value.reason == "root_missing"


def test_guard_outside_slot(tmp_path, monkeypatch):
    _slots_under(tmp_path, monkeypatch, {1: "/host/1", 2: "/host/2", 3: "/host/3"})
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    credential = _credential({"slot_host_path": "/host/1", "requires_preview": False})
    with pytest.raises(BlockedRunError) as raised:
        run_guards(
            credential,
            outside,
            mode="preview",
            trigger="ui",
            members_exist=False,
            listing=None,
            classified=None,
        )
    assert raised.value.reason == "root_outside_slot"


def test_guard_slot_not_configured(tmp_path, monkeypatch):
    slots_root = _slots_under(tmp_path, monkeypatch, {1: "/host/1", 2: None, 3: "/host/3"})
    root = slots_root / "2" / "docs"
    root.mkdir()
    credential = _credential({"slot_host_path": "/host/2", "requires_preview": False})
    with pytest.raises(BlockedRunError) as raised:
        run_guards(
            credential,
            root,
            mode="preview",
            trigger="ui",
            members_exist=False,
            listing=None,
            classified=None,
        )
    assert raised.value.reason == "slot_not_configured"


def test_guard_missing_pin(tmp_path, monkeypatch):
    slots_root = _slots_under(tmp_path, monkeypatch, {1: "/host/1"})
    root = slots_root / "1" / "docs"
    root.mkdir()
    credential = _credential({"requires_preview": False})  # no slot_host_path recorded
    with pytest.raises(BlockedRunError) as raised:
        run_guards(
            credential,
            root,
            mode="preview",
            trigger="ui",
            members_exist=False,
            listing=None,
            classified=None,
        )
    assert raised.value.reason == "missing_pin"


def test_aggregate_sources_root_rejected(tmp_path, monkeypatch):
    from pathlib import Path

    from cognee.modules.integrations.local_folder.service import _validate_root_path

    _slots_under(tmp_path, monkeypatch, {1: "/host/1", 2: "/host/2", 3: "/host/3"})
    with pytest.raises(BlockedRunError) as raised:
        _validate_root_path(Path("/sources"), for_create=True)
    assert raised.value.reason == "aggregate_sources_root"
