from pathlib import Path

from cognee.tasks.ingestion.resolve_data_directories import (
    is_linked_git_worktree,
    list_repository_documents,
)


def test_documents_only_repository_allow_list_and_ignore_rules(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("# Repository", encoding="utf-8")
    (tmp_path / "guide.MDX").write_text("# Guide", encoding="utf-8")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "adr.html").write_text("<h1>ADR</h1>", encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("print('ignored')", encoding="utf-8")
    (tmp_path / "package-lock.json").write_text("{}", encoding="utf-8")
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets" / "diagram.png").write_bytes(b"png")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "README.md").write_text("# Dependency", encoding="utf-8")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "README.md").write_text("# Git internals", encoding="utf-8")
    (tmp_path / ".cogneeignore").write_text("docs/private.html\n", encoding="utf-8")
    (tmp_path / "docs" / "private.html").write_text("private", encoding="utf-8")

    kept = list_repository_documents(tmp_path)

    assert set(kept) == {
        str(tmp_path / "README.md"),
        str(tmp_path / "guide.MDX"),
        str(tmp_path / "docs" / "adr.html"),
    }


def test_documents_only_repository_honors_inline_exclude(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("# Repository", encoding="utf-8")
    (tmp_path / "draft.md").write_text("# Draft", encoding="utf-8")

    kept = list_repository_documents(tmp_path, exclude=["draft.md"])

    assert kept == [str(tmp_path / "README.md")]


def test_documents_only_repository_prunes_linked_git_worktrees(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("# Main repository", encoding="utf-8")

    worktree = tmp_path / "any-folder-name"
    worktree.mkdir()
    git_dir = tmp_path / ".git" / "worktrees" / "mutable-topic-name"
    git_dir.mkdir(parents=True)
    (worktree / ".git").write_text(
        f"gitdir: {git_dir}\n",
        encoding="utf-8",
    )
    (worktree / "DUPLICATE.md").write_text("# Duplicate", encoding="utf-8")

    assert is_linked_git_worktree(worktree)
    assert list_repository_documents(tmp_path) == [str(tmp_path / "README.md")]


def test_documents_only_repository_skips_linked_worktree_root(tmp_path: Path) -> None:
    worktree = tmp_path / "renamed-worktree"
    worktree.mkdir()
    git_dir = tmp_path / ".git" / "worktrees" / "topic"
    git_dir.mkdir(parents=True)
    (worktree / ".git").write_text(f"gitdir: {git_dir}\n", encoding="utf-8")
    (worktree / "README.md").write_text("# Duplicate", encoding="utf-8")

    assert is_linked_git_worktree(worktree)
    assert list_repository_documents(worktree) == []
