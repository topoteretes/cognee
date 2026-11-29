"""Read the stored revision records of a code graph (``CodeRevision`` nodes).

The records are written by a code graph load (``cognee/tasks/code_graph/
history.py``), one per index that changed a repository, and name every fact by
its enola id. The functions here answer ``SearchType.CODE``'s ``history``,
``revision``, two-revision ``delta`` and ``blame`` operations from them; none
reads anything else, so they work for any dataset on any server.

A baseline record holds no change list (a repository's first index, or the
first after a load that did not complete). What a baseline covers is reported
as present since it, never as introduced by it.
"""

from collections.abc import Iterable, Mapping
from typing import Any

_FACT_LISTS = ("facts_added", "facts_removed", "facts_changed", "facts_moved")
_RELATION_LISTS = ("relations_added", "relations_removed")
_FINDING_LISTS = ("findings_added", "findings_removed")
CHANGE_LISTS = (*_FACT_LISTS, *_RELATION_LISTS, *_FINDING_LISTS)


class RevisionLog:
    """A dataset's revision records, oldest first, with each one's place in its repository."""

    def __init__(self, records: Iterable[Mapping[str, Any]]):
        self.revisions = sorted(
            (dict(record) for record in records),
            key=lambda record: (str(record.get("indexed_at") or ""), str(record.get("id"))),
        )
        self.by_repo: dict[str, list[dict[str, Any]]] = {}
        for revision in self.revisions:
            self.by_repo.setdefault(str(revision.get("repo") or ""), []).append(revision)
        for revisions in self.by_repo.values():
            for index, revision in enumerate(revisions):
                previous = revisions[index - 1] if index else None
                # 0 is the repository's latest revision, 1 the one before it.
                revision["position"] = len(revisions) - 1 - index
                for key in ("enola_version", "mapping_version"):
                    revision[f"{key}_changed"] = previous is not None and previous.get(
                        key
                    ) != revision.get(key)

    def changes(self, revision: Mapping[str, Any]) -> dict[str, Any]:
        changes = revision.get("changes")
        return changes if isinstance(changes, dict) else {}

    def refs(self) -> dict[str, list]:
        """Every enola id a record names, with its ``[repo, kind, name, file]`` (the latest)."""
        refs: dict[str, list] = {}
        for revision in self.revisions:
            refs.update(self.changes(revision).get("facts") or {})
        return refs

    def lineages(self) -> dict[str, frozenset[str]]:
        """Each moved id to every id of the one symbol the moves connect it to."""
        groups: dict[str, set[str]] = {}
        for revision in self.revisions:
            for from_id, to_id in self.changes(revision).get("moved") or []:
                merged = groups.get(from_id, {from_id}) | groups.get(to_id, {to_id})
                for enola_id in merged:
                    groups[enola_id] = merged
        return {enola_id: frozenset(group) for enola_id, group in groups.items()}


def revision_header(revision: Mapping[str, Any], *, summary: bool = False) -> dict[str, Any]:
    """What identifies a revision in an answer; with ``summary`` its counts too."""
    header = {
        "repo": revision.get("repo"),
        "position": revision.get("position"),
        "snapshot_id": revision.get("snapshot_id"),
        "previous_snapshot_id": revision.get("previous_snapshot_id"),
        "commit": revision.get("git_commit"),
        "ref": revision.get("git_ref"),
        "dirty": revision.get("git_dirty"),
        "indexed_at": revision.get("indexed_at"),
        "enola_version": revision.get("enola_version"),
        "mapping_version": revision.get("mapping_version"),
        "baseline": bool(revision.get("baseline")),
        "enola_version_changed": bool(revision.get("enola_version_changed")),
        "mapping_version_changed": bool(revision.get("mapping_version_changed")),
    }
    if summary:
        header["summary"] = revision.get("summary") or {}
    return header


def fact_entry(enola_id: str, refs: Mapping[str, Any]) -> dict[str, Any]:
    repo, kind, name, file_path = refs[enola_id]
    return {"id": enola_id, "repo": repo, "kind": kind, "name": name, "file": file_path}


def expand_changes(changes: Mapping[str, Any], limit: int | None) -> dict[str, Any]:
    """A record's ``changes`` as lists of named facts and relations.

    Every list is whole unless ``limit`` is given; ``not_shown`` then counts,
    per list, the entries past it.
    """
    refs = changes.get("facts") or {}

    def relation(edge: list) -> dict[str, Any]:
        source, name, target = edge
        return {
            "source": fact_entry(source, refs),
            "relation": name,
            "target": fact_entry(target, refs),
        }

    lists = {
        "facts_added": [fact_entry(enola_id, refs) for enola_id in changes.get("added") or []],
        "facts_removed": [fact_entry(enola_id, refs) for enola_id in changes.get("removed") or []],
        "facts_changed": [
            {**fact_entry(enola_id, refs), "changed": aspects}
            for enola_id, aspects in (changes.get("changed") or {}).items()
        ],
        "facts_moved": [
            {"from": fact_entry(from_id, refs), "to": fact_entry(to_id, refs)}
            for from_id, to_id in changes.get("moved") or []
        ],
        "relations_added": [relation(edge) for edge in changes.get("edges_added") or []],
        "relations_removed": [relation(edge) for edge in changes.get("edges_removed") or []],
        "findings_added": list(changes.get("findings_added") or []),
        "findings_removed": list(changes.get("findings_removed") or []),
    }
    result: dict[str, Any] = {"counts": {name: len(items) for name, items in lists.items()}}
    for name, items in lists.items():
        result[name] = items if limit is None else items[:limit]
    result["not_shown"] = {
        name: 0 if limit is None else max(0, len(items) - limit) for name, items in lists.items()
    }
    return result


def compose_changes(revisions: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """The net change of consecutive itemized revisions, in a record's ``changes`` shape.

    What one revision added and a later one removed is no change, and the
    reverse; a fact removed and added again is ``changed`` as ``restored`` (the
    records do not say whether it came back the same). Moves chain: a symbol
    moved twice is moved once, from its first place to its last.
    """
    refs: dict[str, Any] = {}
    status: dict[str, Any] = {}  # id -> "added" | "removed" | set of changed aspects
    origin: dict[str, str] = {}  # id a move produced -> the id the symbol had at first
    edges: dict[tuple, str] = {}
    findings: dict[str, str] = {}

    def add(enola_id: str) -> None:
        if status.get(enola_id) == "removed":
            status[enola_id] = {"restored"}
        else:
            status[enola_id] = "added"

    def remove(enola_id: str) -> None:
        if status.get(enola_id) == "added":
            del status[enola_id]
        else:
            status[enola_id] = "removed"

    def toggle(state: dict, key: Any, change: str, opposite: str) -> None:
        if state.get(key) == opposite:
            del state[key]
        else:
            state[key] = change

    for revision in revisions:
        changes = revision.get("changes") or {}
        refs.update(changes.get("facts") or {})
        for from_id, to_id in changes.get("moved") or []:
            remove(from_id)
            add(to_id)
            origin[to_id] = origin.pop(from_id, from_id)
        for enola_id in changes.get("removed") or []:
            remove(enola_id)
        for enola_id in changes.get("added") or []:
            add(enola_id)
        for enola_id, aspects in (changes.get("changed") or {}).items():
            if status.get(enola_id) == "added":
                continue
            current = status.get(enola_id)
            status[enola_id] = (current if isinstance(current, set) else set()) | set(aspects)
        for name, state in (("edges", edges), ("findings", findings)):
            for item in changes.get(f"{name}_removed") or []:
                toggle(state, tuple(item) if name == "edges" else item, "removed", "added")
            for item in changes.get(f"{name}_added") or []:
                toggle(state, tuple(item) if name == "edges" else item, "added", "removed")

    moved = sorted(
        (from_id, to_id)
        for to_id, from_id in origin.items()
        if status.get(to_id) == "added" and status.get(from_id) == "removed"
    )
    for from_id, to_id in moved:
        del status[from_id], status[to_id]

    def having(state: dict, value: str) -> list:
        return sorted(key for key, current in state.items() if current == value)

    net = {
        "added": having(status, "added"),
        "removed": having(status, "removed"),
        "changed": {
            enola_id: sorted(current)
            for enola_id, current in sorted(status.items())
            if isinstance(current, set)
        },
        "moved": [list(pair) for pair in moved],
        "edges_added": [list(edge) for edge in having(edges, "added")],
        "edges_removed": [list(edge) for edge in having(edges, "removed")],
        "findings_added": having(findings, "added"),
        "findings_removed": having(findings, "removed"),
    }
    named = {*net["added"], *net["removed"], *net["changed"]}
    named.update(enola_id for pair in net["moved"] for enola_id in pair)
    named.update(
        enola_id
        for source, _relation, target in net["edges_added"] + net["edges_removed"]
        for enola_id in (source, target)
    )
    net["facts"] = {enola_id: refs[enola_id] for enola_id in sorted(named)}
    return net


def _known_since(
    log: RevisionLog, repo: str, first_event: Mapping[str, Any] | None
) -> dict[str, Any] | None:
    """The latest baseline of ``repo`` not after ``first_event`` (any, without one)."""
    baselines = [
        revision
        for revision in log.by_repo.get(repo, [])
        if revision.get("baseline")
        and (
            first_event is None
            or str(revision.get("indexed_at")) <= str(first_event.get("indexed_at"))
        )
    ]
    return baselines[-1] if baselines else None


def _origin(
    log: RevisionLog, repo: str, events: list[dict[str, Any]], present: bool
) -> dict[str, Any]:
    """``introduced``, ``known_since``, ``removed`` and ``message`` from a subject's events.

    Only a first event that adds the subject is an origin. Anything else was
    there before the records could say so: the answer is then the baseline it
    is known since, or that it predates the first record.
    """
    first = events[0] if events else None
    introduced = first["revision"] if first is not None and first["event"] == "added" else None
    baseline = None
    if introduced is None:
        baseline = _known_since(log, repo, first["_revision"] if first else None)
    known_since = revision_header(baseline) if baseline is not None else None
    removed = None
    if not present and events and events[-1]["event"] == "removed":
        removed = events[-1]["revision"]

    if introduced is not None:
        message = "introduced in a recorded revision"
    elif baseline is None:
        message = "present since before the first recorded revision"
    elif log.by_repo[repo][0].get("id") == baseline.get("id"):
        message = "present since the first recorded revision"
    else:
        message = (
            "present since a revision whose change list was not recorded "
            "(the first index after one that did not complete)"
        )
    if not present:
        message += (
            "; removed in a recorded revision"
            if removed is not None
            else "; no longer present, and no recorded revision removed it"
        )
    return {
        "introduced": introduced,
        "known_since": known_since,
        "removed": removed,
        "message": message,
    }


def _public(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{key: value for key, value in event.items() if key != "_revision"} for event in events]


def blame_fact(
    log: RevisionLog, lineage: Iterable[str], refs: Mapping[str, Any], present_id: str | None
) -> dict[str, Any]:
    """When the one symbol ``lineage`` names entered, last changed, moved and left.

    ``lineage`` are the enola ids of one fact (several when it moved),
    ``present_id`` the one the graph holds now, if any. A move is an event of
    its own: the symbol was neither removed nor added by it.
    """
    ids = set(lineage)
    events: list[dict[str, Any]] = []

    def event(revision: Mapping[str, Any], name: str, enola_id: str, **more: Any) -> None:
        events.append(
            {
                "event": name,
                "id": enola_id,
                "revision": revision_header(revision),
                **more,
                "_revision": revision,
            }
        )

    for revision in log.revisions:
        changes = log.changes(revision)
        for from_id, to_id in changes.get("moved") or []:
            if to_id in ids:
                event(
                    revision,
                    "moved",
                    to_id,
                    **{"from": fact_entry(from_id, refs), "to": fact_entry(to_id, refs)},
                )
        for enola_id in changes.get("removed") or []:
            if enola_id in ids:
                event(revision, "removed", enola_id)
        for enola_id in changes.get("added") or []:
            if enola_id in ids:
                event(revision, "added", enola_id)
        for enola_id, aspects in (changes.get("changed") or {}).items():
            if enola_id in ids:
                event(revision, "changed", enola_id, changed=aspects)

    last_known = present_id or (events[-1]["id"] if events else min(ids))
    subject = fact_entry(last_known, refs)
    changed = [event for event in events if event["event"] == "changed"]
    return {
        "subject": subject,
        "ids": sorted(ids),
        "present": present_id is not None,
        **_origin(log, subject["repo"], events, present_id is not None),
        "last_changed": (
            {**changed[-1]["revision"], "changed": changed[-1]["changed"]} if changed else None
        ),
        "moves": [
            {"revision": event["revision"], "from": event["from"], "to": event["to"]}
            for event in events
            if event["event"] == "moved"
        ],
        "events": _public(events),
    }


def recorded_relations(log: RevisionLog, sources: set[str], targets: set[str]) -> set[str]:
    """The relation names any record holds between a source id and a target id."""
    return {
        relation
        for revision in log.revisions
        for name in ("edges_added", "edges_removed")
        for source, relation, target in log.changes(revision).get(name) or []
        if source in sources and target in targets
    }


def blame_relation(
    log: RevisionLog,
    sources: set[str],
    relation: str,
    targets: set[str],
    refs: Mapping[str, Any],
    present: tuple[str, str] | None,
) -> dict[str, Any]:
    """When ``relation`` from the one symbol ``sources`` to the one ``targets`` entered and left.

    Each side is a symbol's lineage, ``present`` the (source id, target id) the
    graph holds the relation between now, if it does. A revision that removed
    the relation and added it again moved one of its ends: a ``moved`` event,
    neither a removal nor an origin.
    """
    events: list[dict[str, Any]] = []
    last_edge: tuple[str, str] | None = None
    for revision in log.revisions:
        added, removed = (
            [
                (source, target)
                for source, edge_relation, target in log.changes(revision).get(name) or []
                if edge_relation == relation and source in sources and target in targets
            ]
            for name in ("edges_added", "edges_removed")
        )
        if not (added or removed):
            continue
        last_edge = (added or removed)[-1]
        events.append(
            {
                "event": "moved" if added and removed else "added" if added else "removed",
                "revision": revision_header(revision),
                "_revision": revision,
            }
        )

    source_id, target_id = present or last_edge or (min(sources), min(targets))
    source = fact_entry(source_id, refs)
    return {
        "subject": {
            "source": source,
            "relation": relation,
            "target": fact_entry(target_id, refs),
        },
        "present": present is not None,
        **_origin(log, source["repo"], events, present is not None),
        "events": _public(events),
    }
