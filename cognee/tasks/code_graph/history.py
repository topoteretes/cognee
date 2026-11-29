"""Revision records: what each index changed in a repository's code graph.

Every load of a new snapshot that changes a repository's graph leaves one
``CodeRevision`` node (``models.py``), so the history of the architecture is
kept in the dataset's own graph and read without enola: ``SearchType.CODE``'s
``history``, ``revision``, ``delta`` and ``blame`` operations answer from the
records (``cognee/modules/retrieval/code_history.py``).

The change is taken from what the load itself did (the nodes it found new or
changed, the nodes and edges it swept, the edges it wrote), restated by enola's
own fact ids. A fact that left under one cognee node id and arrived under
another with the same enola id (a changed mapping) is therefore no change, and
whether a fact changed is read off its enola properties, not off cognee's
``fact_hash``.

When a record is written:

- a load whose snapshot id is the one the graph already held (a mapping
  version bump, a node_set re-tag) records nothing;
- a load that changed nothing a record holds (lines moved, nothing else)
  records nothing;
- the first load of a repository, and the first after a load that did not
  complete, records a baseline: its change list would be the whole graph, or
  unknown, so it holds the fact counts only.
"""

import hashlib
import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from cognee.tasks.code_graph.models import CodeRevision

REVISION_EDGE = "revision_of"

# [repo, kind, name, file] of a fact, as a record's ``facts`` map holds it.
FactRef = tuple[str, str, str, str]
# (enola body_hash or "", digest of the other enola properties).
FactSignature = tuple[str, str]
EdgeKey = tuple[str, str, str]

# enola's versions of a symbol's source text: ``body_hash`` decides ``body``,
# and none of the three counts as another property.
_HASH_PROPS = ("body_hash", "inner_hash", "decl_hash")


def fact_signature(props: Any) -> FactSignature:
    """What decides whether a fact changed: its body version and its other properties."""
    props = props if isinstance(props, dict) else {}
    body_hash = props.get("body_hash")
    rest = {key: value for key, value in props.items() if key not in _HASH_PROPS}
    canonical = json.dumps(rest, sort_keys=True, default=str)
    return (
        body_hash if isinstance(body_hash, str) else "",
        hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
    )


def changed_aspects(before: FactSignature, after: FactSignature) -> list[str]:
    """Which of ``body`` and ``props`` differ between two signatures of one fact."""
    return [
        aspect
        for aspect, old, new in zip(("body", "props"), before, after, strict=True)
        if old != new
    ]


def declared_name(name: str) -> str:
    """A symbol's name without its module, what it keeps when it moves (enola's rule).

    A module is a path, and the symbol starts after the first dot past its last
    slash: ``ElementStore.add`` for ``packages/element/src.ElementStore.add``.
    """
    name = name.rsplit("/", 1)[-1]
    return name.split(".", 1)[1] if "." in name else name


@dataclass
class RemovedFact:
    """A node the sweep removed, as much of it as a revision record needs."""

    node_id: str
    enola_id: str | None
    ref: FactRef
    signature: FactSignature


@dataclass
class LoadChanges:
    """What one load's node batches found, by enola id, for the repositories it tracks.

    ``previous`` maps each repository whose node the graph held to the snapshot
    id stamped on it (None when the last load of it did not complete); only a
    repository with a snapshot id is tracked. ``findings_added`` are
    ``(repo, title)`` of new insights, ``untracked_added`` counts the other new
    facts without an enola id, per repository.
    """

    previous: dict[str, str | None] = field(default_factory=dict)
    added: dict[str, FactSignature] = field(default_factory=dict)
    changed: dict[str, list[str]] = field(default_factory=dict)
    findings_added: set[tuple[str, str]] = field(default_factory=set)
    untracked_added: Counter = field(default_factory=Counter)

    def tracks(self, repo: Any) -> bool:
        return self.previous.get(repo) is not None

    def note_added(self, point: Any) -> None:
        if not self.tracks(getattr(point, "repo", None)):
            return
        if point.enola_id:
            self.added[point.enola_id] = fact_signature(point.fact_properties)
        elif point.kind == "insight":
            self.findings_added.add((point.repo, point.name))
        else:
            self.untracked_added[point.repo] += 1

    def note_updated(self, point: Any, stored_props: Any) -> None:
        if not self.tracks(getattr(point, "repo", None)) or not point.enola_id:
            return
        aspects = changed_aspects(
            fact_signature(stored_props), fact_signature(point.fact_properties)
        )
        if aspects:
            self.changed[point.enola_id] = aspects


@dataclass
class RevisionChanges:
    """One repository's change in one load, in enola ids, before it is written."""

    refs: dict[str, FactRef] = field(default_factory=dict)
    added: dict[str, FactSignature] = field(default_factory=dict)
    removed: dict[str, FactSignature] = field(default_factory=dict)
    changed: dict[str, list[str]] = field(default_factory=dict)
    moved: list[tuple[str, str]] = field(default_factory=list)
    edges_added: set[EdgeKey] = field(default_factory=set)
    edges_removed: set[EdgeKey] = field(default_factory=set)
    findings_added: set[str] = field(default_factory=set)
    findings_removed: set[str] = field(default_factory=set)
    untracked_added: int = 0
    untracked_removed: int = 0

    def settle(self) -> None:
        """Cancel what left and arrived unchanged, then pair the symbols that moved.

        An id both removed and added is one fact under two node ids: changed if
        its signature differs, else nothing. An edge both removed and added is
        nothing. A removed and an added symbol are one that moved when they
        share a body version and a declared name and no other removed or added
        symbol shares both (enola's own rule for ``moved``).
        """
        for enola_id in sorted(self.added.keys() & self.removed.keys()):
            aspects = changed_aspects(self.removed.pop(enola_id), self.added.pop(enola_id))
            if aspects:
                self.changed[enola_id] = aspects
        both = self.edges_added & self.edges_removed
        self.edges_added -= both
        self.edges_removed -= both
        both_findings = self.findings_added & self.findings_removed
        self.findings_added -= both_findings
        self.findings_removed -= both_findings

        def movable(facts: dict[str, FactSignature]) -> dict[tuple[str, str], list[str]]:
            by_body: dict[tuple[str, str], list[str]] = {}
            for enola_id, (body_hash, _props) in facts.items():
                _repo, kind, name, _file = self.refs[enola_id]
                if kind == "symbol" and body_hash:
                    by_body.setdefault((body_hash, declared_name(name)), []).append(enola_id)
            return by_body

        arrived = movable(self.added)
        for key, left in sorted(movable(self.removed).items()):
            if len(left) == 1 and len(arrived.get(key, ())) == 1:
                self.moved.append((left[0], arrived[key][0]))
        for from_id, to_id in self.moved:
            del self.removed[from_id]
            del self.added[to_id]

    def is_empty(self) -> bool:
        return not (
            self.added
            or self.removed
            or self.changed
            or self.moved
            or self.edges_added
            or self.edges_removed
            or self.findings_added
            or self.findings_removed
            or self.untracked_added
            or self.untracked_removed
        )

    def record(self) -> dict:
        """The ``changes`` of a CodeRevision: every list sorted, ``facts`` for the ids they name."""
        edges_added = sorted(self.edges_added)
        edges_removed = sorted(self.edges_removed)
        named = set(self.added) | set(self.removed) | set(self.changed)
        named.update(enola_id for pair in self.moved for enola_id in pair)
        named.update(
            enola_id
            for source, _rel, target in edges_added + edges_removed
            for enola_id in (source, target)
        )
        return {
            "facts": {enola_id: list(self.refs[enola_id]) for enola_id in sorted(named)},
            "added": sorted(self.added),
            "removed": sorted(self.removed),
            "changed": {enola_id: self.changed[enola_id] for enola_id in sorted(self.changed)},
            "moved": [list(pair) for pair in sorted(self.moved)],
            "edges_added": [list(edge) for edge in edges_added],
            "edges_removed": [list(edge) for edge in edges_removed],
            "findings_added": sorted(self.findings_added),
            "findings_removed": sorted(self.findings_removed),
        }

    def summary(self) -> dict:
        """Counts of the change: totals, per fact kind and per relation."""
        by_kind: dict[str, Counter] = {}
        for what, ids in (
            ("added", self.added),
            ("removed", self.removed),
            ("changed", self.changed),
            ("moved", [to_id for _from_id, to_id in self.moved]),
        ):
            for enola_id in ids:
                by_kind.setdefault(self.refs[enola_id][1], Counter())[what] += 1
        by_relation: dict[str, Counter] = {}
        for what, edges in (("added", self.edges_added), ("removed", self.edges_removed)):
            for _source, relation, _target in edges:
                by_relation.setdefault(relation, Counter())[what] += 1
        return {
            "facts_added": len(self.added),
            "facts_removed": len(self.removed),
            "facts_changed": len(self.changed),
            "facts_moved": len(self.moved),
            "edges_added": len(self.edges_added),
            "edges_removed": len(self.edges_removed),
            "findings_added": len(self.findings_added),
            "findings_removed": len(self.findings_removed),
            "untracked_added": self.untracked_added,
            "untracked_removed": self.untracked_removed,
            "by_kind": {kind: dict(sorted(by_kind[kind].items())) for kind in sorted(by_kind)},
            "edges_by_relation": {
                relation: dict(sorted(by_relation[relation].items()))
                for relation in sorted(by_relation)
            },
        }


def assemble_changes(
    tracked: Iterable[str],
    repo_scope: str | None,
    load: LoadChanges,
    current_ids: dict[str, str],
    current_refs: dict[str, FactRef],
    removed: Iterable[RemovedFact],
    edges_added: Iterable[EdgeKey],
    edges_removed: Iterable[EdgeKey],
) -> dict[str, RevisionChanges]:
    """Each tracked repository's settled change, from what one load did.

    ``current_ids`` maps the snapshot's node ids to enola ids and
    ``current_refs`` those enola ids to their facts; ``removed`` are the swept
    nodes; the edges are ``(source node id, target node id, relation)`` keys as
    the load wrote and swept them. A change belongs to its fact's repository
    (an edge to its source's), or to ``repo_scope`` when the load covers one
    member of a cluster: that load is the one that made it. An edge with an
    endpoint that has no enola id is left out.
    """
    changes = {repo: RevisionChanges() for repo in tracked}
    removed = list(removed)
    node_ids = dict(current_ids)
    refs = dict(current_refs)
    for fact in removed:
        if fact.enola_id:
            node_ids.setdefault(fact.node_id, fact.enola_id)
            refs.setdefault(fact.enola_id, fact.ref)

    def owner(repo: str) -> RevisionChanges | None:
        return changes.get(repo_scope or repo)

    for enola_id, signature in load.added.items():
        change = owner(refs[enola_id][0])
        if change is not None:
            change.added[enola_id] = signature
    for enola_id, aspects in load.changed.items():
        change = owner(refs[enola_id][0])
        if change is not None:
            change.changed[enola_id] = aspects
    for repo, title in load.findings_added:
        change = owner(repo)
        if change is not None:
            change.findings_added.add(title)
    for repo, count in load.untracked_added.items():
        change = owner(repo)
        if change is not None:
            change.untracked_added += count
    for fact in removed:
        change = owner(fact.ref[0])
        if change is None:
            continue
        if fact.enola_id:
            change.removed[fact.enola_id] = fact.signature
        elif fact.ref[1] == "insight":
            change.findings_removed.add(fact.ref[2])
        else:
            change.untracked_removed += 1
    for edges, attribute in ((edges_added, "edges_added"), (edges_removed, "edges_removed")):
        for source, target, relation in edges:
            source_id, target_id = node_ids.get(source), node_ids.get(target)
            if source_id is None or target_id is None:
                continue
            change = owner(refs[source_id][0])
            if change is not None:
                getattr(change, attribute).add((source_id, relation, target_id))

    for change in changes.values():
        change.refs = refs
        change.settle()
    return changes


def receipt_git(receipt: dict | None, repo: str) -> dict:
    """The git block of ``repo`` in a snapshot's receipt.

    A cluster's receipt lists each member with its own; a single repository's
    receipt has one at the top. ``{}`` when the tree is not in git.
    """
    if not isinstance(receipt, dict):
        return {}
    members = receipt.get("members")
    if isinstance(members, list):
        git = next(
            (
                member.get("git")
                for member in members
                if isinstance(member, dict) and member.get("repo") == repo
            ),
            None,
        )
    else:
        git = receipt.get("git")
    return git if isinstance(git, dict) else {}


def build_revision(
    record_id: Any,
    repo: str,
    snapshot_id: str,
    previous_snapshot_id: str | None,
    indexed_at: str,
    mapping_version: int,
    receipt: dict | None,
    changes: RevisionChanges | None,
    fact_counts: dict[str, int],
) -> CodeRevision:
    """The record of one revision; ``changes`` None makes it a baseline of ``fact_counts``."""
    git = receipt_git(receipt, repo)
    receipt = receipt if isinstance(receipt, dict) else {}

    def text(value: Any) -> str | None:
        return value if isinstance(value, str) and value else None

    if changes is None:
        summary: dict = {
            "facts": sum(fact_counts.values()),
            "by_kind": dict(sorted(fact_counts.items())),
        }
    else:
        summary = changes.summary()
    return CodeRevision(
        id=record_id,
        name=f"{repo}@{snapshot_id}",
        repo=repo,
        snapshot_id=snapshot_id,
        previous_snapshot_id=previous_snapshot_id,
        indexed_at=indexed_at,
        enola_version=text(receipt.get("enola_version")),
        extractor_version=text(receipt.get("extractor_version")),
        mapping_version=mapping_version,
        git_commit=text(git.get("commit")),
        git_ref=text(git.get("ref")),
        git_dirty=git.get("dirty") if isinstance(git.get("dirty"), bool) else None,
        baseline=changes is None,
        summary=summary,
        changes={} if changes is None else changes.record(),
    )
