"""What the code graph did not see of the repositories a change touches.

An empty or small answer about a change is only as good as the graph it was
read from. enola says what it could not parse (the ``quality`` block of its
receipt) and each extractor what it could not resolve (``extraction`` facts);
cognee's own load counts the relations it could not tie to a fact
(``CodeRepository.last_relation_gaps``). ``blind_spots`` reads all of it off
the stored graph, for ``test_plan`` and ``review``'s ``where_to_look``:
nothing here runs enola or reads a file, and nothing is inferred.
"""

from __future__ import annotations

import posixpath
from collections.abc import Callable, Iterable, Mapping
from typing import Any


def _names_file(recorded: str, file_path: str) -> bool:
    """Whether a path enola recorded is the caller's path (which may be absolute)."""
    if recorded.endswith("/"):
        return file_path.startswith(recorded) or f"/{recorded}" in file_path
    return file_path == recorded or file_path.endswith("/" + recorded)


def _file_cause(quality: Mapping[str, Any], file_path: str) -> dict[str, str] | None:
    """Why enola did not parse a file, when its receipt says so; None otherwise."""
    census = quality.get("census") if isinstance(quality.get("census"), Mapping) else {}
    excluded_kinds = census.get("excluded_kinds")
    extension = posixpath.splitext(file_path)[1]
    if isinstance(excluded_kinds, Mapping) and extension and extension in excluded_kinds:
        return {
            "cause": "no_extractor",
            "detail": f"enola has no extractor for {extension} files "
            f"({excluded_kinds[extension]} in this repository)",
        }
    for record in quality.get("parse_error_sample") or []:
        if (
            isinstance(record, Mapping)
            and record.get("file")
            and _names_file(str(record["file"]), file_path)
        ):
            return {
                "cause": "parse_error",
                "detail": f"{record.get('extractor')}: {record.get('msg')}",
            }
    for entry in quality.get("skipped_sample") or []:
        path, _separator, why = str(entry).partition(" (")
        if path and _names_file(path, file_path):
            return {"cause": "ignored", "detail": why.removesuffix(")") or "ignored"}
    return None


def _positive(counts: Any) -> dict[str, int]:
    """A stored ``{name: count}`` mapping, without its zero entries."""
    if not isinstance(counts, Mapping):
        return {}
    return {
        str(name): count
        for name, count in sorted(counts.items())
        if isinstance(count, int) and not isinstance(count, bool) and count > 0
    }


def blind_spots(
    graph: Any,
    *,
    repos: Iterable[str],
    changed_files: Iterable[str],
    files_without_symbols: Iterable[Mapping[str, Any]],
    normalize: Callable[[Any], Any],
) -> dict[str, Any]:
    """What the graph does not hold of ``repos``, and of the change's files.

    ``repositories`` has one entry for each of ``repos`` that has something
    to report, and only the fields that do:

    - ``files``: ``{"seen", "parsed", "not_parsed"}`` when enola parsed fewer
      source files than it saw, with ``skip_causes`` (its top causes, each
      ``{"cause", "count"}``) and ``excluded_kinds`` (extension -> files of a
      kind no extractor claims).
    - ``parse_errors`` and ``parse_error_sample``.
    - ``cross_repo``: the receipt's multi-repository coverage summary, when
      it counts a gap or an unresolved edge.
    - ``relations``: the relations of the snapshot cognee's load could not
      tie to one fact, by cause and relation kind: ``unresolved`` (the target
      names no fact of the graph: a package outside the repository, or code
      that was not parsed), ``ambiguous`` (several facts carry the name and
      none could be chosen; left out), ``ambiguous_kept`` (the same, between
      facts of one repository: kept for each, marked ambiguous, see
      ``ambiguous_dependents``) and ``malformed``.
    - ``extraction``: each extractor's own account (``extraction`` facts)
      that counts something unresolved or lists files it read only in part.
    - ``not_recorded``: which of ``quality`` and ``relations`` the
      repository's node does not hold (it was loaded by an older cognee, or
      from a snapshot without a receipt): unknown, not zero.

    ``files`` lists the files of the change the graph has nothing of
    (``files_without_symbols`` with reason ``not_in_graph``) for which a
    receipt names the cause, each ``{"file", "repo", "cause", "detail",
    "statement"}``: ``no_extractor``, ``parse_error`` or ``ignored``; and the
    changed files an extractor lists as read only in part
    (``parsed_with_errors``). enola's samples are capped, so a file the
    receipt does not name is not listed: it stays in
    ``files_without_symbols``, its cause unknown.
    """
    repos = set(repos)
    repositories = []
    files = []
    unseen = [
        str(entry["file"])
        for entry in files_without_symbols
        if entry.get("reason") == "not_in_graph"
    ]
    changed_files = list(changed_files)
    accounts: dict[str, list[dict[str, Any]]] = {}
    for node_id in sorted(graph.by_type.get("CodeExtractionAccount", ()), key=graph.node_sort_key):
        node = graph.nodes[node_id]
        properties = graph.properties_of(node)
        unresolved = _positive(
            {key: value for key, value in properties.items() if key.startswith("unresolved_")}
        )
        partial = properties.get("parsed_with_errors")
        partial = [str(path) for path in partial] if isinstance(partial, list) else []
        if unresolved or partial:
            account = {"name": node.get("name"), **unresolved}
            if partial:
                account["parsed_with_errors"] = partial
            accounts.setdefault(str(node.get("repo") or ""), []).append(account)

    for node in sorted(graph.repositories.values(), key=lambda node: str(node.get("name") or "")):
        repo = str(node.get("name") or "")
        if repo not in repos:
            continue
        entry: dict[str, Any] = {"repo": repo}
        not_recorded = []
        receipt = normalize(node.get("last_receipt"))
        quality = receipt.get("quality") if isinstance(receipt, Mapping) else None
        if isinstance(quality, Mapping):
            seen, parsed = quality.get("files_seen"), quality.get("files_parsed")
            census = quality.get("census") if isinstance(quality.get("census"), Mapping) else {}
            if isinstance(seen, int) and isinstance(parsed, int) and parsed < seen:
                entry["files"] = {"seen": seen, "parsed": parsed, "not_parsed": seen - parsed}
                if census.get("top_skip_causes"):
                    entry["skip_causes"] = census["top_skip_causes"]
                if _positive(census.get("excluded_kinds")):
                    entry["excluded_kinds"] = _positive(census.get("excluded_kinds"))
            if isinstance(quality.get("parse_errors"), int) and quality["parse_errors"] > 0:
                entry["parse_errors"] = quality["parse_errors"]
                entry["parse_error_sample"] = quality.get("parse_error_sample") or []
            coverage = quality.get("coverage")
            if isinstance(coverage, Mapping) and (
                coverage.get("coverage_gaps") or coverage.get("unresolved_edges")
            ):
                entry["cross_repo"] = dict(coverage)
            for file_path in unseen:
                cause = _file_cause(quality, file_path)
                if cause is not None:
                    files.append(
                        {
                            "file": file_path,
                            "repo": repo,
                            **cause,
                            "statement": f"{file_path} has no symbols in the graph because "
                            f"enola did not parse it: {cause['detail']}.",
                        }
                    )
        else:
            not_recorded.append("quality")
        gaps = normalize(node.get("last_relation_gaps"))
        if isinstance(gaps, Mapping):
            relations = {
                cause: _positive(gaps.get(cause))
                for cause in ("unresolved", "ambiguous", "ambiguous_kept")
                if _positive(gaps.get(cause))
            }
            if isinstance(gaps.get("malformed"), int) and gaps["malformed"] > 0:
                relations["malformed"] = gaps["malformed"]
            if relations:
                entry["relations"] = relations
        else:
            not_recorded.append("relations")
        if accounts.get(repo):
            entry["extraction"] = accounts[repo]
            for account in accounts[repo]:
                for file_path in changed_files:
                    if any(
                        _names_file(partial, file_path)
                        for partial in account.get("parsed_with_errors", ())
                    ):
                        files.append(
                            {
                                "file": file_path,
                                "repo": repo,
                                "cause": "parsed_with_errors",
                                "detail": f"{account['name']} read it only in part",
                                "statement": f"{file_path} is only partly in the graph: "
                                f"{account['name']} read it with parse errors.",
                            }
                        )
        if not_recorded:
            entry["not_recorded"] = not_recorded
        if len(entry) > 1:
            repositories.append(entry)
    return {"repositories": repositories, "files": files}
