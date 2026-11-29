"""Map enola snapshot facts to cognee DataPoints and typed graph edges."""

import asyncio
import hashlib
import json
import posixpath
from collections import Counter
from collections.abc import AsyncIterator, Callable, Generator, Iterable, Iterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional
from uuid import NAMESPACE_OID, UUID, uuid5

from pydantic import ValidationError

from cognee.infrastructure.engine.models.DataPoint import DataPoint
from cognee.modules.engine.models.node_set import NodeSet
from cognee.modules.pipelines.tasks.task import Task
from cognee.shared.logging_utils import get_logger
from cognee.tasks.code_graph.config import DEFAULT_CODE_GRAPH_BATCH_SIZE
from cognee.tasks.code_graph.enola import (
    EnolaSnapshot,
    ParsedSnapshot,
    is_enola_id,
    normalize_relation,
    parse_enola_snapshot,
    relation_target_id,
    run_enola_generate,
    snapshot_identity,
)
from cognee.tasks.code_graph.history import (
    REVISION_EDGE,
    LoadChanges,
    RemovedFact,
    assemble_changes,
    build_revision,
    fact_signature,
)
from cognee.tasks.code_graph.kept_snapshot import (
    keep_snapshot_facts,
    kept_snapshot_facts,
    kept_snapshot_location,
)
from cognee.tasks.code_graph.models import (
    ApiEndpoint,
    CodeAssociation,
    CodeExtractionAccount,
    CodeFileReference,
    CodeFlow,
    CodeInsight,
    CodeIntent,
    CodeLintFinding,
    CodeModule,
    CodeRepository,
    CodeService,
    CodeSymbol,
    CodeTestReference,
    ExternalDependency,
    StorageResource,
)

if TYPE_CHECKING:
    from cognee.modules.pipelines.models import PipelineContext

logger = get_logger("code_graph")

KIND_TO_MODEL = {
    "module": CodeModule,
    "symbol": CodeSymbol,
    "route": ApiEndpoint,
    "storage": StorageResource,
    "dependency": ExternalDependency,
    "service": CodeService,
    "test_ref": CodeTestReference,
    "file_ref": CodeFileReference,
    "insight": CodeInsight,
    "flow": CodeFlow,
    "intent": CodeIntent,
    "extraction": CodeExtractionAccount,
    "association": CodeAssociation,
    "lint": CodeLintFinding,
}

# The prop holding the prose a synthesized kind is described by: an insight's
# explainer text, a flow's summary.
_PROSE_PROPS = {"insight": "description", "flow": "summary"}

# receipt.json fields worth keeping on the repository node. repo_path,
# duration and generated_at-style run specifics that describe the machine
# rather than the snapshot are left out, except generated_at itself, which
# dates the stamped snapshot.
_RECEIPT_PROJECTION_KEYS = (
    "format_version",
    "enola_version",
    "extractor_version",
    "generated_at",
    "git",
    "extractors",
    "fact_count",
    "insight_count",
    "quality",
)

# Ids per delete statement when sweeping stale nodes/edges, mirroring the
# write-side _WRITE_CHUNK_SIZE convention so no single statement can run past
# the subprocess engine's per-call deadline.
_SWEEP_CHUNK_SIZE = 2000

# Version of how cognee maps an enola snapshot onto graph nodes and edges.
# Bump it whenever that mapping changes, so a repository whose snapshot did not
# change is still loaded again by the new mapping instead of being skipped.
# 1: doc fields, CodeFlow nodes and declaration-view resolution (SDK-1119).
# 2: CodeSymbol.body_hash.
# 3: node identity includes the file, as enola's fact id does; CodeSymbol.inner_hash,
#    decl_hash and declarations.
# 4: a relation whose target name several facts of its repository carry is an
#    ambiguous_<relation> edge to each of them, where it was skipped;
#    CodeRepository.snapshot_facts.
# 5: CodeRepository.last_relation_gaps.
CODE_GRAPH_MAPPING_VERSION = 5

# A relation enola could not tie to one fact (it withheld ``target_id``) and
# whose target name several facts of its repository carry is stored under this
# prefix (``ambiguous_calls``), once per fact of that name: the reference exists and
# its target is one of them, which one is not known. It is a relation name of
# its own so that nothing reads it as a ``calls`` edge: SearchType.CODE holds
# these edges aside and only its dependents walk follows them, flagged.
AMBIGUOUS_RELATION_PREFIX = "ambiguous_"


def _is_mappable_fact(kind: Any, name: Any) -> bool:
    """Whether a fact will become a graph node (known kind, non-empty name)."""
    return isinstance(kind, str) and kind in KIND_TO_MODEL and isinstance(name, str) and name != ""


def fact_node_id(repo: str, kind: str, name: str, file: str = "") -> UUID:
    """Deterministic node id so re-extraction of a repo updates the same nodes.

    Identity is (repo, kind, name, file), the four values enola's own fact id
    hashes, so one node stands for one enola id: two same-named symbols in
    different files are two nodes, and declarations sharing all four (overloads
    in one file) are one. ``file`` is relative to the repository (``_fact_file``)
    and empty for a node no file names (a repository, a review, a fact without
    one). Components are length-prefixed so distinct identities can never
    produce the same hash input.
    """
    parts = (repo, kind, name, file) if file else (repo, kind, name)
    key = "enola:" + ":".join(f"{len(part)}:{part}" for part in parts)
    return uuid5(NAMESPACE_OID, key)


# What makes a fact one node: (repo, kind, name, repository-relative file).
FactIdentity = tuple[str, str, str, str]


def _fact_file(fact: dict) -> str:
    """A fact's file relative to its repository, the form enola's fact id hashes.

    A multi-repository snapshot writes ``file`` with the repo label in front and
    says so with ``repo_prefixed``; the label is taken off, so a fact has one
    node id indexed alone and in a cluster.
    """
    file_path = fact.get("file")
    if not isinstance(file_path, str):
        return ""
    repo = fact.get("repo")
    if fact.get("repo_prefixed") is True and isinstance(repo, str):
        return file_path.removeprefix(repo + "/")
    return file_path


def _fact_repo(fact: dict, fallback_repo: str) -> str:
    repo = fact.get("repo")
    return repo if isinstance(repo, str) and repo else fallback_repo


def _resolve_fallback_repo(facts: Iterable[dict], repo_path: str | Path | None) -> str:
    """Fallback repo for facts without a 'repo' field.

    Must be identical for map_facts_to_data_points and build_code_graph_edges,
    otherwise edge endpoint ids would not match node ids.
    """
    default = Path(repo_path).name if repo_path else "unknown"
    return next(
        (fact["repo"] for fact in facts if isinstance(fact.get("repo"), str) and fact["repo"]),
        default,
    )


def _describe_fact(kind: str, props: dict) -> str | None:
    scalar_props = {
        key: value
        for key, value in (props or {}).items()
        if isinstance(value, (str, int, float, bool))
    }
    if not scalar_props:
        return None
    props_summary = ", ".join(f"{key}={value}" for key, value in sorted(scalar_props.items()))
    return f"{kind}: {props_summary}"


def map_facts_to_data_points(
    facts: list[dict],
    repo_path: str | Path | None = None,
    repo_scope: str | None = None,
    node_set: list[str] | None = None,
) -> list[DataPoint]:
    """Map parsed enola facts to DataPoints, one CodeRepository per repo first.

    The list form of ``iter_fact_data_points``, over facts already in memory.
    """
    points = list(
        iter_fact_data_points(
            facts,
            repo_path=repo_path,
            repo_scope=repo_scope,
            node_set=node_set,
            fallback_repo=_resolve_fallback_repo(facts, repo_path),
        )
    )
    return [point for point in points if isinstance(point, CodeRepository)] + [
        point for point in points if not isinstance(point, CodeRepository)
    ]


def iter_fact_data_points(
    facts: Iterable[dict],
    repo_path: str | Path | None,
    repo_scope: str | None,
    node_set: list[str] | None,
    fallback_repo: str,
) -> Iterator[DataPoint]:
    """Map enola facts to DataPoints one at a time, each CodeRepository before its facts.

    The primary repository's node comes first, even for an empty snapshot;
    another repository's node comes just before its first fact. A fact whose
    node id an earlier fact already took is dropped, so a node is yielded once.
    ``fallback_repo`` is ``_resolve_fallback_repo`` of the same facts.

    repo_scope narrows a multi-repo snapshot to one member: only that
    repository's facts are mapped, and repo_path is that member's directory.

    ``node_set`` (the caller's add()/remember() tag, read off the repo
    manifest's external_metadata by extract_code_repo_graph) tags every
    returned node -- CodeRepository included -- with the same
    belongs_to_set/source_node_set a document gets from classify_documents.
    An untagged call (node_set=None, the per-file CODE route and the legacy
    remember(content_type="code") path) produces byte-identical fact_hash
    values to before this parameter existed.
    """
    primary_repo = repo_scope or fallback_repo

    node_sets = [NodeSet(name=name) for name in node_set] if node_set else None
    source_node_set = ", ".join(node_set) if node_set else None
    # Sorted so re-tagging with the same names in a different order does not
    # spuriously flip every fact's hash.
    node_set_hash_value = sorted(node_set) if node_set else None

    repositories: dict[str, CodeRepository] = {}

    def _get_repository(repo: str) -> CodeRepository:
        if repo not in repositories:
            repositories[repo] = CodeRepository(
                id=fact_node_id(repo, "repository", repo),
                name=repo,
                path=str(repo_path) if repo_path and repo == primary_repo else repo,
                belongs_to_set=node_sets,
                source_node_set=source_node_set,
            )
        return repositories[repo]

    # Always create the primary repository node, even for an empty snapshot.
    yield _get_repository(primary_repo)

    def _build_point(model: type[DataPoint], fields: dict[str, Any], fact: dict):
        """The DataPoint of a fact's fields, hashed once the fields are complete."""
        # node_set only enters the hash input when the call is tagged, so an
        # untagged repo's fact_hash stays byte-identical to before node_set
        # existed; a tagged repo's hash changes when its tag changes.
        hash_fields = {**fields, "node_set": node_set_hash_value} if node_set_hash_value else fields
        fields["fact_hash"] = _fact_content_hash(hash_fields)

        if node_sets is not None:
            fields["belongs_to_set"] = node_sets
            fields["source_node_set"] = source_node_set

        try:
            return model(**fields)
        except ValidationError:
            logger.warning("Skipping fact with invalid field types: %s", fact)
            return None

    skipped_facts = 0
    duplicate_facts = 0
    unlisted_declarations = 0
    unmapped_kinds: Counter = Counter()
    seen_ids: set = set()
    # The node of the last new fact, held back until the next one: the facts
    # sharing its id (the ones that follow it) add their declarations first.
    pending: tuple[type[DataPoint], dict[str, Any], dict] | None = None

    for fact in facts:
        kind = fact.get("kind")
        name = fact.get("name")
        model = KIND_TO_MODEL.get(kind) if isinstance(kind, str) else None

        if model is None:
            # The contract says additive vocabulary never bumps the format
            # version, so unknown kinds are expected over time; report what
            # was intentionally dropped once, per kind, instead of per fact.
            unmapped_kinds[kind if isinstance(kind, str) else repr(kind)] += 1
            continue
        if not isinstance(name, str) or not name:
            skipped_facts += 1
            logger.warning("Skipping fact with missing name: %s", fact)
            continue

        repo = _fact_repo(fact, fallback_repo)
        if repo_scope is not None and repo != repo_scope:
            continue
        node_id = fact_node_id(repo, kind, name, _fact_file(fact))
        props = fact.get("props")
        if not isinstance(props, dict):
            props = {}
        line = fact.get("line")
        line = line if isinstance(line, int) and not isinstance(line, bool) else None
        end_line = fact.get("end_line")
        end_line = (
            end_line if isinstance(end_line, int) and not isinstance(end_line, bool) else None
        )
        if node_id in seen_ids:
            # Facts with one (repo, kind, name, file) share enola's id, hence the
            # node (see fact_node_id). The node keeps the FIRST one's content --
            # the same rule the storage-side deduplication applies -- so it (and
            # its fact_hash) is deterministic across ingestions. A symbol node
            # also lists every one of them under ``declarations``. enola sorts
            # its facts, so sharers follow one another and the node is still
            # held back when they arrive.
            duplicate_facts += 1
            if model is CodeSymbol:
                if pending is not None and pending[1]["id"] == node_id:
                    _add_declaration(pending[1], line, end_line, props)
                else:
                    unlisted_declarations += 1
            continue
        seen_ids.add(node_id)
        if pending is not None:
            point = _build_point(*pending)
            pending = None
            if point is None:
                skipped_facts += 1
            else:
                yield point
        file_path = fact.get("file")
        enola_id = fact.get("id")
        doc = props.get("doc")
        if kind == "insight" or not isinstance(doc, str) or not doc.strip():
            doc = None
        prose = props.get(_PROSE_PROPS[kind]) if kind in _PROSE_PROPS else doc

        fields: dict[str, Any] = {
            "id": node_id,
            "name": name,
            "kind": kind,
            "file_path": file_path if isinstance(file_path, str) else None,
            "line": line,
            "end_line": end_line,
            "repo": repo,
            "enola_id": enola_id if is_enola_id(enola_id) else None,
            # Insights carry prose from the explainer; use it verbatim instead
            # of the generic "kind: k=v, ..." property summary. So do flows
            # (their summary) and documented facts (the author's doc comment).
            "description": prose if isinstance(prose, str) else _describe_fact(kind, props),
            "fact_properties": props,
        }
        if repo not in repositories:
            yield _get_repository(repo)
        fields["part_of"] = _get_repository(repo)
        if model is CodeSymbol:
            fields["symbol_kind"] = props.get("symbol_kind")
            # Only a symbol with a hash gains its key, like doc below.
            fields.update(_symbol_hashes(props))
        if doc is not None:
            # Only a documented fact gains the key, so an undocumented fact's
            # fact_hash stays byte-identical to before docs were read.
            fields["doc"] = doc
        pending = (model, fields, fact)

    if pending is not None:
        point = _build_point(*pending)
        if point is None:
            skipped_facts += 1
        else:
            yield point

    if skipped_facts:
        logger.warning("Skipped %d fact(s) that could not be mapped to DataPoints.", skipped_facts)
    if unmapped_kinds:
        logger.warning(
            "Dropped %d fact(s) of kind(s) cognee has no graph model for: %s",
            sum(unmapped_kinds.values()),
            dict(sorted(unmapped_kinds.items())),
        )
    if duplicate_facts:
        logger.info("Collapsed %d duplicate fact(s) into existing node ids.", duplicate_facts)
    if unlisted_declarations:
        logger.warning(
            "%d symbol fact(s) shared an id with a fact that did not precede them; their "
            "declarations are not listed on the node.",
            unlisted_declarations,
        )


# enola's versions of a symbol's source text, as facts.jsonl names them.
_SYMBOL_HASHES = ("body_hash", "inner_hash", "decl_hash")


def _symbol_hashes(props: dict) -> dict[str, str]:
    """The version hashes a symbol fact carries, by name; one it lacks has no key."""
    return {
        key: props[key] for key in _SYMBOL_HASHES if isinstance(props.get(key), str) and props[key]
    }


def _declaration(line: int | None, end_line: int | None, symbol_kind: Any, hashes: dict) -> dict:
    return {
        "line": line,
        "end_line": end_line,
        "symbol_kind": symbol_kind if isinstance(symbol_kind, str) else None,
        **{key: hashes.get(key) for key in _SYMBOL_HASHES},
    }


def _add_declaration(fields: dict[str, Any], line: int | None, end_line: int | None, props: dict):
    """List one more declaration on the symbol node its fact shares (``CodeSymbol.declarations``).

    The first call also lists the node's own, the first fact's. A declaration
    without a line is left out: nothing can locate it.
    """
    if "declarations" not in fields:
        fields["declarations"] = {}
        if fields["line"] is not None:
            fields["declarations"][str(fields["line"])] = _declaration(
                fields["line"], fields["end_line"], fields["symbol_kind"], fields
            )
    if line is not None:
        fields["declarations"].setdefault(
            str(line), _declaration(line, end_line, props.get("symbol_kind"), _symbol_hashes(props))
        )


def _fact_content_hash(fields: dict[str, Any]) -> str:
    """Fingerprint of a fact's derived fields, for delta writes on re-ingestion.

    Covers exactly what map_facts_to_data_points derives from the fact; the id
    and the part_of reference are excluded (both are functions of repo/kind/
    name, which are covered).
    """
    hashed_fields = {
        key: value for key, value in fields.items() if key not in ("id", "part_of", "fact_hash")
    }
    canonical = json.dumps(hashed_fields, sort_keys=True, default=str)
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _short_target_names(name: str) -> set:
    """Unqualified forms of a fact name, e.g. 'app/db.Database' -> {'Database', 'db.Database'}.

    enola may reference a relation target by its bare name (e.g. an
    ``instantiates`` relation targeting ``Database`` while the symbol fact is
    named ``app/db.Database``), so edge resolution needs a suffix index.
    """
    forms = set()
    for form in (name.rsplit(".", 1)[-1], name.rsplit("/", 1)[-1]):
        if form and form != name:
            forms.add(form)
    return forms


def _add_client_route_edges(
    client_routes: list[tuple[FactIdentity, dict]],
    enola_id_index: dict[str, FactIdentity],
    named: dict[tuple[str, str, str], list[FactIdentity]],
    add_edge: Callable[..., None],
    count_gap: Callable[..., None],
) -> int:
    """Edges from a client route's caller and matched_routes props; returns skips.

    Each skip is also handed to ``count_gap`` (``_SnapshotScan.count_relation_gap``).

    A client route names the symbol that makes the call (caller) and, in a
    multi-repo snapshot, the server routes it reaches (matched_routes). Both
    are props rather than relations because a call and the route it reaches
    usually share a name; each carries the writer's fact id, which resolves
    first. The name fallback stays inside the repo the prop names, and binds
    only a name one fact of that repo and kind carries.
    """

    def _resolve_ref(fact_id: Any, repo: Any, kind: str, ref_name: Any):
        if is_enola_id(fact_id) and fact_id in enola_id_index:
            return enola_id_index[fact_id]
        if isinstance(repo, str) and isinstance(ref_name, str):
            carriers = named.get((repo, kind, ref_name), ())
            if len(carriers) == 1:
                return carriers[0]
        return None

    skipped = 0
    for route, props in client_routes:
        source_repo = route[0]

        caller = props.get("caller")
        if caller is not None or props.get("caller_id") is not None:
            resolved = _resolve_ref(props.get("caller_id"), source_repo, "symbol", caller)
            if resolved is None:
                skipped += 1
                count_gap(source_repo, "unresolved", "makes_request")
            else:
                add_edge(resolved, route, "makes_request")

        matches = props.get("matched_routes")
        for match in matches if isinstance(matches, list) else []:
            if not isinstance(match, dict):
                skipped += 1
                count_gap(source_repo, "malformed")
                continue
            resolved = _resolve_ref(match.get("id"), match.get("repo"), "route", match.get("name"))
            if resolved is None:
                skipped += 1
                count_gap(source_repo, "unresolved", "reaches_route")
                continue
            if resolved == route:
                # A call its own repo serves under the same path collapses
                # onto the served route's node; a self-loop says nothing.
                continue
            confidence = match.get("confidence")
            add_edge(
                route,
                resolved,
                "reaches_route",
                {"confidence": confidence} if isinstance(confidence, str) else None,
            )
    return skipped


# Fact kinds a framework extractor derives from a declaration and names after
# it: an ORM model's storage (Eloquent, JPA, ActiveRecord) and a relation
# method's association. code_retriever resolves names the same way.
_DECLARATION_VIEW_KINDS = frozenset({"storage", "association"})


def _without_declaration_views(candidates: set[FactIdentity]) -> set[FactIdentity]:
    """Name candidates minus the views of a symbol that is itself a candidate.

    A view is a storage or association fact carrying the symbol's own name,
    repo and file. Anything else sharing the name (a fact from another file or
    repo, a second same-named symbol) stays a rival candidate.
    """

    def _is_view(candidate: FactIdentity) -> bool:
        repo, kind, name, file_path = candidate
        return (
            kind in _DECLARATION_VIEW_KINDS
            and file_path != ""
            and (repo, "symbol", name, file_path) in candidates
        )

    return {candidate for candidate in candidates if not _is_view(candidate)}


@dataclass
class _SnapshotScan:
    """One pass over a snapshot's facts: what edge resolution and the sweep read.

    ``node_repos`` maps every node id the snapshot derives (each mappable fact
    and each repository node) to the id of the repository node its ``part_of``
    edge points at (None for a repository node itself): membership is the
    snapshot's current node ids, the values its structural edges. The rest is
    the resolver's index, with no fact dict kept: every entry names a fact by
    its ``FactIdentity``, ``named`` lists the identities carrying one
    (repo, kind, name) in snapshot order, and the three small passes the
    resolver makes after the relations read the compact lists.
    """

    fallback_repo: str
    repos: set[str] = field(default_factory=set)
    node_repos: dict[str, str | None] = field(default_factory=dict)
    name_index: dict[str, set[FactIdentity]] = field(default_factory=dict)
    short_name_index: dict[str, set[FactIdentity]] = field(default_factory=dict)
    enola_id_index: dict[str, FactIdentity] = field(default_factory=dict)
    # Node id to the enola id its node carries (the first fact's), for the
    # revision record, which names facts by enola id.
    node_enola_ids: dict[str, str] = field(default_factory=dict)
    named: dict[tuple[str, str, str], list[FactIdentity]] = field(default_factory=dict)
    # symbol_kind of each symbol, the first fact's when several share the identity.
    symbol_kinds: dict[FactIdentity, Any] = field(default_factory=dict)
    # (repo, module name) to the first module fact of that name.
    module_index: dict[tuple[str, str], FactIdentity] = field(default_factory=dict)
    module_path_repos: dict[str, set[str]] = field(default_factory=dict)
    # (identity, props) of each client route, in snapshot order.
    client_routes: list[tuple[FactIdentity, dict]] = field(default_factory=list)
    # (repo, file, import targets) of each dependency fact with a file.
    dependencies: list[tuple[str, str, list[str]]] = field(default_factory=list)
    # Each method or function symbol with a qualified name.
    method_symbols: list[FactIdentity] = field(default_factory=list)
    # Source repository to the relations edge resolution could not tie to one
    # fact (see ``count_relation_gap``), filled as ``iter_code_graph_edges`` runs.
    relation_gaps: dict[str, dict[str, Any]] = field(default_factory=dict)

    def count_relation_gap(self, repo: str, cause: str, relation: str | None = None) -> None:
        """Count one relation of ``repo`` that resolved to no single fact.

        ``cause`` is ``unresolved`` (the target names no fact), ``ambiguous``
        (several facts carry the name and none could be chosen: left out),
        ``ambiguous_kept`` (several facts of the repository carry exactly the
        name: kept for each as an ``ambiguous_<relation>`` edge) or
        ``malformed`` (no relation kind could be read). The first three are
        counted by relation kind.
        """
        gaps = self.relation_gaps.setdefault(repo, empty_relation_gaps())
        if relation is None:
            gaps[cause] += 1
        else:
            gaps[cause][relation] = gaps[cause].get(relation, 0) + 1

    def scoped_node_ids(self, repo_scope: str) -> set[str]:
        """The node ids of one repository of the snapshot, its repository node included."""
        repo_node_id = str(fact_node_id(repo_scope, "repository", repo_scope))
        return {
            node_id for node_id, repo_id in self.node_repos.items() if repo_id == repo_node_id
        } | {repo_node_id}


def empty_relation_gaps() -> dict[str, Any]:
    """The ``CodeRepository.last_relation_gaps`` of a load that tied every relation."""
    return {"unresolved": {}, "ambiguous": {}, "ambiguous_kept": {}, "malformed": 0}


def _scan_snapshot(facts: Iterable[dict], fallback_repo: str) -> _SnapshotScan:
    """Index a snapshot's facts for edge resolution and the sweep, in one pass."""
    scan = _SnapshotScan(fallback_repo=fallback_repo, repos={fallback_repo})
    for fact in facts:
        kind = fact.get("kind")
        name = fact.get("name")
        if not _is_mappable_fact(kind, name):
            continue
        repo = _fact_repo(fact, fallback_repo)
        if repo not in scan.repos:
            scan.repos.add(repo)
        identity = (repo, kind, name, _fact_file(fact))
        node_id = str(fact_node_id(*identity))
        scan.node_repos[node_id] = str(fact_node_id(repo, "repository", repo))
        if kind != "flow":
            # No relation targets a flow, and a flow is named after its entry
            # symbol or route: indexing its name would make those names
            # ambiguous for every relation that resolves by name.
            scan.name_index.setdefault(name, set()).add(identity)
            for short_form in _short_target_names(name):
                scan.short_name_index.setdefault(short_form, set()).add(identity)
        fact_id = fact.get("id")
        if is_enola_id(fact_id):
            # Records sharing an id share (repo, kind, name, file), hence the node.
            scan.enola_id_index.setdefault(fact_id, identity)
            scan.node_enola_ids.setdefault(node_id, fact_id)
        props = fact.get("props")
        if not isinstance(props, dict):
            props = None
        carriers = scan.named.setdefault((repo, kind, name), [])
        if identity not in carriers:
            carriers.append(identity)
        if kind == "symbol":
            scan.symbol_kinds.setdefault(identity, props.get("symbol_kind") if props else None)
        if kind == "module":
            scan.module_index.setdefault((repo, name), identity)
            module_path = props.get("modulePath") if props else None
            if isinstance(module_path, str) and module_path:
                scan.module_path_repos.setdefault(module_path, set()).add(repo)
        elif kind == "route" and props is not None and props.get("role") == "client":
            scan.client_routes.append((identity, props))
        elif kind == "dependency" and isinstance(fact.get("file"), str):
            imports = []
            for relation in fact.get("relations") or []:
                normalized = normalize_relation(relation)
                if normalized is not None and normalized[0] == "imports":
                    imports.append(normalized[1])
            scan.dependencies.append((repo, fact["file"], imports))
        elif (
            kind == "symbol"
            and "." in name
            and props is not None
            and props.get("symbol_kind") in {"method", "function"}
        ):
            scan.method_symbols.append(identity)
    for repo in scan.repos:
        scan.node_repos[str(fact_node_id(repo, "repository", repo))] = None
    return scan


def build_code_graph_edges(
    facts: list[dict],
    repo_path: str | Path | None = None,
) -> tuple[list[tuple], int]:
    """Every edge ``iter_code_graph_edges`` resolves from ``facts``, as one list.

    Returns (edges, skipped_count). repo_path must be the same value given to
    map_facts_to_data_points so that edge endpoint ids match the node ids.
    """
    edges, skipped, _relation_gaps = resolve_code_graph_edges(facts, repo_path)
    return edges, skipped


def resolve_code_graph_edges(
    facts: list[dict],
    repo_path: str | Path | None = None,
) -> tuple[list[tuple], int, dict[str, dict[str, Any]]]:
    """``build_code_graph_edges`` with what it could not resolve.

    Returns (edges, skipped_count, relation_gaps): the third is
    ``_SnapshotScan.relation_gaps``, by source repository.
    """
    scan = _scan_snapshot(facts, _resolve_fallback_repo(facts, repo_path))
    edges: list[tuple] = []
    skipped = _drain(iter_code_graph_edges(scan, facts, set()), edges.append)
    return edges, skipped, scan.relation_gaps


def _drain(edges: Generator[tuple, None, int], consume: Callable[[tuple], None]) -> int:
    """Hand every edge of a resolver generator to ``consume``; return its skipped count."""
    while True:
        try:
            consume(next(edges))
        except StopIteration as stop:
            return stop.value


def _resolved(edges: list[tuple]) -> Generator[tuple, None, int]:
    """Edges already resolved (a cluster's shared list), in the resolver's shape."""
    yield from edges
    return 0


def iter_code_graph_edges(
    scan: _SnapshotScan,
    facts: Iterable[dict],
    edge_keys: set[tuple[str, str, str]],
) -> Generator[tuple, None, int]:
    """Resolve typed relations between facts into graph edge tuples, one at a time.

    ``scan`` is ``_scan_snapshot`` of the same facts, and ``facts`` a fresh
    pass over them, read for their relations. Each edge is yielded once: its
    ``(source_id, target_id, relationship_name)`` key, as strings, goes into
    ``edge_keys`` as it resolves and a repeat is dropped, so the caller's
    sweep reads the same set. Returns the number of relations skipped; each
    relation not tied to one fact is also counted on ``scan``, by its source's
    repository, cause and kind (``_SnapshotScan.count_relation_gap``).

    A relation carrying the writer's ``target_id`` (enola >= 0.4.10) resolves
    to that fact directly — it is enola's own unambiguous answer. Otherwise
    the target is matched by fact name within the same snapshot; on ambiguity
    same-repo targets are preferred, and a relation still not tied to one fact
    is never bound to an arbitrary one. Two facts of one name in different
    files are two candidates: enola withheld ``target_id`` because it could
    not tell them apart either. Such a relation is yielded as an
    ``ambiguous_<relation>`` edge to each fact of the source's repository
    carrying exactly that name (``AMBIGUOUS_RELATION_PREFIX``): the reference
    is real and means one of them. A target that matches no fact, several only
    by the end of their names, or only same-named facts of other repositories
    is skipped and counted. A storage or association fact sharing a
    symbol's name, repo and file is a view of that symbol, not a rival: the
    name means the symbol.
    """
    fallback_repo = scan.fallback_repo
    name_index = scan.name_index
    short_name_index = scan.short_name_index
    enola_id_index = scan.enola_id_index
    named = scan.named
    module_index = scan.module_index
    module_path_repos = scan.module_path_repos

    resolved: list[tuple] = []
    skipped = 0

    def _resolve_target(
        target_name: str,
        source_repo: str,
        allowed_repos: set[str] | None = None,
    ) -> FactIdentity | None:
        candidates = set(name_index.get(target_name, ()))
        if not candidates:
            # No fact carries this exact name; fall back to unambiguous
            # suffix matches so bare-name targets (e.g. 'Database' for
            # 'app/db.Database') still resolve.
            candidates = set(short_name_index.get(target_name, ()))
        if allowed_repos is not None:
            candidates = {candidate for candidate in candidates if candidate[0] in allowed_repos}
        # A framework extractor may describe one declaration twice under one
        # name: the class or method as a ``symbol`` and what it stands for (an
        # ORM model as ``storage``, a relation method as ``association``). The
        # writer then withholds ``target_id`` (two identities), but the two are
        # not rival targets: a reference to the name means the declaration.
        candidates = _without_declaration_views(candidates)
        same_repo = {candidate for candidate in candidates if candidate[0] == source_repo}
        if len(same_repo) == 1:
            return next(iter(same_repo))
        if len(candidates) == 1:
            return next(iter(candidates))
        return None

    def _same_named_targets(target_name: str, source_repo: str) -> list[FactIdentity]:
        """The facts a relation ``_resolve_target`` could not tie to one may mean.

        Those of the source's own repository carrying exactly the target's
        name, in a stable order: two functions of one qualified name in two
        files. Empty otherwise. A bare name that only ends several facts'
        names, and a name only other repositories have facts of, are no more
        than a coincidence of names, and guessing at them would not be a
        reference.
        """
        candidates = _without_declaration_views(set(name_index.get(target_name, ())))
        return sorted(candidate for candidate in candidates if candidate[0] == source_repo)

    def _add_edge(
        source: FactIdentity,
        target: FactIdentity,
        relationship_name: str,
        properties: dict[str, Any] | None = None,
    ) -> None:
        source_id = fact_node_id(*source)
        target_id = fact_node_id(*target)
        edge_key = (str(source_id), str(target_id), relationship_name)
        if edge_key in edge_keys:
            return
        edge_keys.add(edge_key)
        resolved.append(
            (
                source_id,
                target_id,
                relationship_name,
                {
                    **(properties or {}),
                    "source_node_id": source_id,
                    "target_node_id": target_id,
                    "relationship_name": relationship_name,
                    "edge_text": relationship_name.replace("_", " "),
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                },
            )
        )

    # Persist every explicit relation. For unresolved Go calls, mirror Enola's
    # module-path normalization before giving up on the target.
    for fact in facts:
        kind = fact.get("kind")
        name = fact.get("name")
        if not _is_mappable_fact(kind, name):
            continue
        source_repo = _fact_repo(fact, fallback_repo)

        for relation in fact.get("relations") or []:
            normalized = normalize_relation(relation)
            if normalized is None:
                skipped += 1
                scan.count_relation_gap(source_repo, "malformed")
                logger.warning("Skipping relation that could not be normalized: %s", relation)
                continue

            relationship_name, target_name = normalized
            target_id = relation_target_id(relation)
            target = enola_id_index.get(target_id) if target_id else None
            if target is None:
                target = _resolve_target(target_name, source_repo)
            if target is None and relationship_name == "calls" and not name_index.get(target_name):
                for module_path in sorted(
                    module_path_repos, key=lambda value: (-len(value), value)
                ):
                    if not target_name.startswith(module_path):
                        continue
                    provider_repos = module_path_repos[module_path]
                    if len(provider_repos) != 1:
                        continue
                    suffix = target_name[len(module_path) :]
                    if suffix.startswith("/"):
                        normalized_target = suffix[1:]
                    elif suffix.startswith("."):
                        normalized_target = "." + suffix
                    else:
                        continue
                    if normalized_target:
                        target = _resolve_target(
                            normalized_target,
                            source_repo,
                            allowed_repos=provider_repos,
                        )
                    if target is not None:
                        break

            source = (source_repo, kind, name, _fact_file(fact))
            if target is None:
                same_named = _same_named_targets(target_name, source_repo)
                for candidate in same_named:
                    _add_edge(source, candidate, AMBIGUOUS_RELATION_PREFIX + relationship_name)
                if same_named:
                    scan.count_relation_gap(source_repo, "ambiguous_kept", relationship_name)
                else:
                    skipped += 1
                    cause = (
                        "ambiguous"
                        if name_index.get(target_name) or short_name_index.get(target_name)
                        else "unresolved"
                    )
                    scan.count_relation_gap(source_repo, cause, relationship_name)
                    logger.warning(
                        "Skipping relation '%s' from '%s': target '%s' is %s.",
                        relationship_name,
                        name,
                        target_name,
                        cause,
                    )
            else:
                _add_edge(source, target, relationship_name)
            yield from resolved
            resolved.clear()

    skipped += _add_client_route_edges(
        scan.client_routes, enola_id_index, named, _add_edge, scan.count_relation_gap
    )
    yield from resolved
    resolved.clear()

    # Enola's query graph connects a dependency import to the modules which
    # contain each side. Materialize the same bridge so Cognee traversals can
    # move between modules without re-reading the snapshot.
    modules_by_name: dict[str, list[FactIdentity]] = {}
    for (_repo, module_name), module in module_index.items():
        modules_by_name.setdefault(module_name, []).append(module)

    for source_repo, file_path, import_targets in scan.dependencies:
        source_directories = [posixpath.dirname(file_path) or "."]
        repo_prefix = source_repo.rstrip("/") + "/"
        if file_path.startswith(repo_prefix):
            source_directories.append(posixpath.dirname(file_path[len(repo_prefix) :]) or ".")
        source_module = next(
            (
                module_index[(source_repo, directory)]
                for directory in source_directories
                if (source_repo, directory) in module_index
            ),
            None,
        )
        if source_module is None:
            continue

        for target_name in import_targets:
            target_module: FactIdentity | None = None
            candidate_name = target_name
            while candidate_name:
                local = module_index.get((source_repo, candidate_name))
                if local is not None:
                    target_module = local
                    break
                global_matches = modules_by_name.get(candidate_name, [])
                if len(global_matches) == 1:
                    target_module = global_matches[0]
                    break
                parent = posixpath.dirname(candidate_name)
                if parent in (candidate_name, "."):
                    break
                candidate_name = parent

            if target_module is None or target_module == source_module:
                continue
            _add_edge(source_module, target_module, "imports")
            yield from resolved
            resolved.clear()

    # Enola derives type membership from qualified symbol names. Persisting the
    # edge makes type-level impact analysis include method/function callers.
    # The owner is the type of that name in the method's own file, else the
    # only one the repository declares (a Go method may sit in another file of
    # its package); among several in other files none is picked.
    owner_symbol_kinds = {"struct", "interface", "class", "type"}
    for method in scan.method_symbols:
        source_repo, _kind, symbol_name, file_path = method
        owner_name = symbol_name.rsplit(".", 1)[0]
        owners = [
            owner
            for owner in named.get((source_repo, "symbol", owner_name), ())
            if scan.symbol_kinds.get(owner) in owner_symbol_kinds
        ]
        same_file = [owner for owner in owners if owner[3] == file_path]
        if len(same_file) == 1:
            owners = same_file
        if len(owners) != 1:
            continue
        _add_edge(owners[0], method, "has_method")
        yield from resolved
        resolved.clear()

    return skipped


@dataclass(frozen=True)
class _SnapshotEnd:
    """What ``extract_code_graph`` yields after its last batch of DataPoints.

    The end of the stream, made explicit: the edge step runs once, on this,
    with what it needs of the whole snapshot. ``source`` reads the facts again
    (``EnolaSnapshot`` streams facts.jsonl; a cluster's ``ParsedSnapshot`` holds
    them), ``fallback_repo`` is the one the mapping used.
    """

    source: Any
    repo_path: str | Path | None
    repo_scope: str | None
    fallback_repo: str
    snapshot_id: str | None


async def extract_code_graph(
    data: Any = None,
    repo_path: str | Path | None = None,
    snapshot_dir: str | Path | None = None,
    timeout: float = 600.0,
    repo_scope: str | None = None,
    node_set: list[str] | None = None,
    snapshot: ParsedSnapshot | None = None,
    batch_size: int = DEFAULT_CODE_GRAPH_BATCH_SIZE,
    dataset_id: UUID | None = None,
) -> AsyncIterator[list[DataPoint] | _SnapshotEnd]:
    """Run enola on repo_path (or reuse an existing snapshot) and stream its DataPoints.

    Yields lists of at most ``batch_size`` DataPoints, then one ``_SnapshotEnd``.
    facts.jsonl is read line by line and never held whole (a cluster's
    ``snapshot`` is already in memory). ``node_set`` tags every node (see
    ``iter_fact_data_points``). An unchanged snapshot yields nothing at all,
    but only for an untagged repo: a tagged one always reloads, so a tag change
    (or a run that crashed mid-retag) is never skipped. Nor is a load of a
    dataset (``dataset_id``) whose kept copy of the snapshot's facts is missing
    or another snapshot's (``kept_snapshot``): loading again is what keeps one.

    repo_scope loads one member of a multi-repo snapshot (snapshot_dir is then
    the cluster's snapshot and repo_path the member's directory): the skip
    check reads that member's repository node and only its facts are mapped.
    ``snapshot`` is that snapshot already parsed (a cluster load parses it
    once for all its members); it stands in for snapshot_dir. ``batch_size``
    is validated by ``load_code_graph``.
    """
    # When used as the first pipeline task, the pipeline payload arrives as the
    # first positional argument; accept a repo path there, ignore anything else.
    if repo_path is None and isinstance(data, (str, Path)):
        repo_path = data

    if snapshot is not None:
        source = snapshot
    else:
        if snapshot_dir is None:
            if repo_path is None:
                raise ValueError("extract_code_graph requires repo_path or snapshot_dir.")
            snapshot_dir = await run_enola_generate(repo_path, timeout=timeout)
        source = EnolaSnapshot(snapshot_dir)
    receipt = source.receipt

    if receipt:
        logger.info(
            "enola snapshot provenance: version=%s format_version=%s snapshot_id=%s facts=%s",
            receipt.get("enola_version"),
            receipt.get("format_version"),
            receipt.get("snapshot_id"),
            receipt.get("fact_count"),
        )

    fallback_repo = _resolve_fallback_repo(source.iter_facts(), repo_path)
    snapshot_id = snapshot_identity(source.snapshot_dir, receipt)
    if snapshot_id is not None:
        skip_repo = repo_scope or fallback_repo
        try:
            stored_id, stored_version, stored_tagged, stored_facts = await _stored_repository_state(
                skip_repo
            )
        except Exception as error:
            # The skip check is an optimization; never let it break ingestion.
            logger.warning(
                "Could not read the stored snapshot id (%s); loading fully.", error, exc_info=True
            )
            stored_id, stored_version, stored_tagged, stored_facts = None, None, False, None
        if (
            stored_id == snapshot_id
            and stored_version == CODE_GRAPH_MAPPING_VERSION
            and not node_set
            and not stored_tagged
            and (dataset_id is None or kept_snapshot_facts(stored_facts, snapshot_id) is not None)
        ):
            logger.info(
                "Code graph for '%s' already matches snapshot %s; skipping load.",
                skip_repo,
                snapshot_id,
            )
            return

    batch: list[DataPoint] = []
    mapped = 0
    for point in iter_fact_data_points(
        source.iter_facts(),
        repo_path=repo_path,
        repo_scope=repo_scope,
        node_set=node_set,
        fallback_repo=fallback_repo,
    ):
        batch.append(point)
        mapped += 1
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch
    logger.info("Mapped %d enola fact(s) to %d data point(s).", source.fact_count, mapped)

    yield _SnapshotEnd(
        source=source,
        repo_path=repo_path,
        repo_scope=repo_scope,
        fallback_repo=fallback_repo,
        snapshot_id=snapshot_id,
    )


def _read_repo_node_property(node: Any, key: str) -> Any:
    """One property off a ``get_node()`` result.

    ``get_node`` returns either the properties flattened at the top level,
    nested inside a ``properties`` key that may itself be JSON text, or (on
    Neptune) an openCypher node map with ``~id`` and ``~properties`` -- every
    shape is covered so a caller reads a property without caring which
    adapter answered. Also used for ``get_nodes`` results, which have the
    same shapes.
    """
    if not isinstance(node, dict):
        return None
    value = node.get(key)
    if value is not None:
        return value
    if key == "id" and node.get("~id") is not None:
        return node["~id"]
    properties = node.get("properties", node.get("~properties"))
    if isinstance(properties, str):
        try:
            properties = json.loads(properties)
        except json.JSONDecodeError:
            return None
    if isinstance(properties, dict):
        return properties.get(key)
    return None


async def _stored_repository_state(repo: str) -> tuple[str | None, int | None, bool, Any]:
    """(last_snapshot_id, last_mapping_version, whether it carries a node_set, snapshot_facts).

    Read off the repository node. A node stamped before the mapping version
    existed has none, so its unchanged snapshot is loaded once more.

    The snapshot id lives on the CodeRepository node in the graph itself, not
    in the relational metastore: this pipeline persists no Data row to key it
    on, and a marker stored with the graph can never outlive it.
    """
    from cognee.infrastructure.databases.graph.get_graph_engine import get_graph_engine

    graph_engine = await get_graph_engine()
    node = await graph_engine.get_node(str(fact_node_id(repo, "repository", repo)))
    stored_id = _read_repo_node_property(node, "last_snapshot_id")
    stored_version = _read_repo_node_property(node, "last_mapping_version")
    tags = _read_repo_node_property(node, "belongs_to_set")
    if isinstance(tags, str):
        tags = json.loads(tags)
    return (
        stored_id if isinstance(stored_id, str) and stored_id else None,
        _as_mapping_version(stored_version),
        bool(tags),
        _read_repo_node_property(node, "snapshot_facts"),
    )


def _as_mapping_version(value: Any) -> int | None:
    """The stored mapping version as an int, whatever scalar type the adapter returned."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def _pipeline_data_id(ctx: Optional["PipelineContext"] = None) -> Any:
    """Return a stable id for a persisted pipeline item, if it has one."""
    data_item = getattr(ctx, "data_item", None)
    data_id = getattr(data_item, "id", None)
    return data_id if data_id is not None else getattr(data_item, "data_id", None)


def _invalidate_code_graph_snapshot(ctx: Optional["PipelineContext"] = None) -> None:
    """Invalidate the exact dataset cache even if a caller omitted DB context."""
    from cognee.modules.retrieval.code_retriever import invalidate_code_graph_snapshot_cache

    dataset = getattr(ctx, "dataset", None)
    dataset_id = getattr(dataset, "id", None)
    if dataset_id is None:
        invalidate_code_graph_snapshot_cache()
    else:
        invalidate_code_graph_snapshot_cache(dataset_id=dataset_id)


# Source ids per get_outgoing_edge_keys call when the sweep reads a whole
# repository's edges: one call reads the edge index once however many ids it
# gets, and this caps the reply (the Ladybug adapter's own lookup cap).
_EDGE_LOOKUP_CHUNK_SIZE = 20000


_DELTA_SAMPLE_LIMIT = 20


def _delta_samples(names: list[str]) -> list[str]:
    return sorted(names)[:_DELTA_SAMPLE_LIMIT]


@dataclass
class _CodeGraphLoad:
    """One load's state across its batches.

    Each node batch looks its own ids up just before it is written, so these
    are its nodes as they were before this load touched them, for the detag:
    - ``existing_ids``: the ids of this load's nodes that the graph held.
    - ``existing_tags``: the ``belongs_to_set`` names those nodes carried.
    The rest is the node delta the batches add up to, and ``changes`` the same
    delta by enola id, for the revision record (``history.py``).
    """

    existing_ids: set[str] = field(default_factory=set)
    existing_tags: set[str] = field(default_factory=set)
    nodes_added: int = 0
    nodes_updated: int = 0
    nodes_unchanged: int = 0
    samples_added: list[str] = field(default_factory=list)
    samples_updated: list[str] = field(default_factory=list)
    changes: LoadChanges = field(default_factory=LoadChanges)


async def load_code_graph(
    data: Any = None,
    repo_path: str | Path | None = None,
    ctx: Optional["PipelineContext"] = None,
    snapshot_dir: str | Path | None = None,
    timeout: float = 600.0,
    repo_scope: str | None = None,
    node_set: list[str] | None = None,
    snapshot: ParsedSnapshot | None = None,
    graph_only: bool = True,
    batch_size: int = DEFAULT_CODE_GRAPH_BATCH_SIZE,
) -> Any:
    """Load one repository's code graph: the one driver of the code graph steps.

    ``extract_code_graph`` streams the snapshot's DataPoints ``batch_size`` at
    a time; each batch is stored by ``add_code_graph_data_points``, and the
    ``_SnapshotEnd`` after the last one runs ``add_code_graph_edges`` once.
    The graph is never read whole: each step looks up only the ids it handles
    (see ``_CodeGraphLoad``). An unchanged snapshot yields nothing, so nothing
    is read or written. A larger ``batch_size`` holds more of the snapshot at
    once and makes fewer writes and lookups.

    Returns ``data`` unchanged, so it can stand as a pipeline task.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    # Before this load's enola run (a cluster checks before its own) and the
    # first write: an adapter without the lookups would otherwise fail only
    # at the edge step, its nodes already written.
    await _require_code_graph_lookups()

    load: _CodeGraphLoad | None = None
    async for item in extract_code_graph(
        data,
        repo_path=repo_path,
        snapshot_dir=snapshot_dir,
        timeout=timeout,
        repo_scope=repo_scope,
        node_set=node_set,
        snapshot=snapshot,
        batch_size=batch_size,
        dataset_id=getattr(getattr(ctx, "dataset", None), "id", None),
    ):
        if load is None:
            load = _CodeGraphLoad()
        if isinstance(item, _SnapshotEnd):
            await add_code_graph_edges(
                item, load, ctx=ctx, node_set=node_set, batch_size=batch_size
            )
        else:
            await add_code_graph_data_points(item, load, ctx=ctx, graph_only=graph_only)
    return data


_CODE_GRAPH_LOOKUPS = ("get_node_ids_by_property", "get_outgoing_edge_keys")


async def _require_code_graph_lookups() -> None:
    """Raise unless the graph adapter implements the lookups the load relies on."""
    from cognee.infrastructure.databases.graph.get_graph_engine import get_graph_engine
    from cognee.infrastructure.databases.graph.graph_db_interface import GraphDBInterface

    # __class__, not type(): get_graph_engine returns a handle that forwards
    # __class__ to the real adapter, while type() would name the handle.
    adapter_type = (await get_graph_engine()).__class__
    missing = [
        name
        for name in _CODE_GRAPH_LOOKUPS
        if getattr(adapter_type, name, None) is getattr(GraphDBInterface, name)
    ]
    if missing:
        raise NotImplementedError(
            f"{adapter_type.__name__} has no {' or '.join(missing)}, which a code graph load needs."
        )


async def _stored_nodes(node_ids: list[str]) -> dict[str, Any]:
    """``{id: node}`` of those of ``node_ids`` the graph holds, by one lookup on the id index."""
    from cognee.infrastructure.databases.graph.get_graph_engine import get_graph_engine

    graph_engine = await get_graph_engine()
    nodes = await graph_engine.get_nodes(node_ids)
    found = ((_read_repo_node_property(node, "id"), node) for node in nodes)
    return {str(node_id): node for node_id, node in found if node_id is not None}


def _stored_fact_properties(node: Any) -> dict:
    """A stored fact's enola properties, whichever shape the adapter returned them in."""
    props = _read_repo_node_property(node, "fact_properties")
    if isinstance(props, str):
        props = json.loads(props)
    return props if isinstance(props, dict) else {}


def _remember_existing(load: "_CodeGraphLoad", stored: dict[str, Any]) -> None:
    """Keep the ids of a batch's stored nodes and the tag names they carry, for the detag."""
    load.existing_ids.update(stored)
    for node in stored.values():
        tags = _read_repo_node_property(node, "belongs_to_set")
        if isinstance(tags, str):
            tags = json.loads(tags)
        if isinstance(tags, list):
            load.existing_tags.update(tag for tag in tags if isinstance(tag, str))


async def add_code_graph_data_points(
    data_points: list[DataPoint],
    load: "_CodeGraphLoad",
    ctx: Optional["PipelineContext"] = None,
    graph_only: bool = True,
) -> None:
    """Store one batch of code graph nodes: only the new and the changed ones.

    Delta writes against the batch's own ids, looked up just before it is
    written (no earlier batch writes them: a load yields each node id once):
    a fact whose fact_hash is new or changed is stored, an unchanged one is not
    touched. Repository nodes are always rewritten (they carry the snapshot
    stamp) and are not counted as content changes. The counts and samples add
    up in ``load`` for the stamp the edge step writes, and the nodes found
    there for the detag (see ``_CodeGraphLoad``).

    The storage rollback ledger requires a persisted data item id: the full
    context is passed when one is available, otherwise the nodes are stored
    without ledger provenance. graph_only keeps the deterministic default free
    of embedding calls; set it to False to also build vector indexes for
    completion-based search types.
    """
    from cognee.tasks.storage.add_data_points import add_data_points

    stored = await _stored_nodes([str(getattr(point, "id", point)) for point in data_points])
    _remember_existing(load, stored)
    to_write: list[DataPoint] = []
    added: list[str] = []
    updated: list[str] = []
    for point in data_points:
        if isinstance(point, CodeRepository):
            to_write.append(point)
            # The stamp as the graph held it before this batch is written (the
            # write clears it until the load completes): the snapshot the
            # revision record is a change from.
            previous = _read_repo_node_property(stored.get(str(point.id)), "last_snapshot_id")
            load.changes.previous[point.name] = (
                previous if isinstance(previous, str) and previous else None
            )
            continue
        point_id = str(getattr(point, "id", point))
        fact_hash = getattr(point, "fact_hash", None)
        if point_id not in stored:
            to_write.append(point)
            added.append(str(getattr(point, "name", point_id)))
            load.changes.note_added(point)
        elif (
            fact_hash is None
            or _read_repo_node_property(stored[point_id], "fact_hash") != fact_hash
        ):
            to_write.append(point)
            updated.append(str(getattr(point, "name", point_id)))
            load.changes.note_updated(point, _stored_fact_properties(stored[point_id]))
        else:
            load.nodes_unchanged += 1
    load.nodes_added += len(added)
    load.nodes_updated += len(updated)
    load.samples_added = _delta_samples(load.samples_added + added)
    load.samples_updated = _delta_samples(load.samples_updated + updated)

    storage_ctx = ctx if _pipeline_data_id(ctx) is not None else None
    try:
        if to_write:
            await add_data_points(to_write, ctx=storage_ctx, graph_only=graph_only)
    finally:
        # Storage can fail after a partial graph write. Invalidate even on an
        # exception so no pre-write snapshot survives that ambiguous outcome.
        _invalidate_code_graph_snapshot(ctx)


async def add_code_graph_edges(
    end: _SnapshotEnd,
    load: "_CodeGraphLoad",
    ctx: Optional["PipelineContext"] = None,
    node_set: list[str] | None = None,
    batch_size: int = DEFAULT_CODE_GRAPH_BATCH_SIZE,
) -> None:
    """Insert typed relation edges (calls/imports/...) once every node batch is stored.

    Relation names are dynamic, so they cannot be expressed as DataPoint field
    references; instead they are written directly through the graph engine,
    following the extract_dlt_fk_edges precedent. Afterwards, stale nodes and
    edges from earlier ingestions of the same repos are swept, a node_set
    re-tag (if any) is detagged off the nodes that no longer carry it, the
    revision record of what this load changed is stored (``history.py``), and
    the snapshot identity is stamped on the repository node so the next
    unchanged ingestion can skip entirely.

    With repo_scope (one member of a multi-repo snapshot) only edges touching
    that repository are written, and only when the other endpoint is already
    in the graph: an edge into a member loaded later is written by that
    member's load, so the members can load in any order, one at a time.

    The facts are read again for this (``end.source``): once into a compact
    index (``_scan_snapshot``), once more for their relations. The edges are
    resolved and written ``batch_size`` new edges at a time; their keys are
    the one set the resolver deduplicates on and the sweep reads. A cluster's
    edges were resolved once for all members and are only batched.
    """
    from cognee.infrastructure.databases.graph.get_graph_engine import get_graph_engine

    repo_scope = end.repo_scope
    logger.info(
        "Code graph node delta: %d added, %d updated, %d unchanged.",
        load.nodes_added,
        load.nodes_updated,
        load.nodes_unchanged,
    )

    try:
        graph_engine = await get_graph_engine()

        scan = _scan_snapshot(end.source.iter_facts(), end.fallback_repo)
        edge_keys: set[tuple[str, str, str]] = set()
        precomputed = getattr(end.source, "edges", None)
        if precomputed is not None:
            edges = _resolved(precomputed)
        else:
            edges = iter_code_graph_edges(scan, end.source.iter_facts(), edge_keys)

        scope_ids: set[str] | None = None
        if repo_scope is not None:
            scope_ids = scan.scoped_node_ids(repo_scope)

        # Register the edges added by this run in the relational rollback
        # ledger (when a pipeline context with a persisted data item is
        # available) so pipeline rollback can clean them up. Custom pipelines
        # may use arbitrary payloads, such as the repository path used by the
        # code graph example.
        data_id = _pipeline_data_id(ctx)
        ledger_ctx = (
            ctx
            if ctx is not None
            and getattr(ctx, "user", None) is not None
            and getattr(ctx, "dataset", None) is not None
            and data_id is not None
            and getattr(ctx, "pipeline_run_id", None) is not None
            else None
        )

        async def write(batch: list[tuple]) -> None:
            await graph_engine.add_edges(batch)
            if ledger_ctx is not None:
                from cognee.modules.graph.methods import upsert_edges

                # Per batch, right after its write: a failure later in the
                # run leaves every batch already written in the ledger.
                await upsert_edges(
                    batch,
                    tenant_id=ledger_ctx.user.tenant_id,
                    user_id=ledger_ctx.user.id,
                    dataset_id=ledger_ctx.dataset.id,
                    data_id=data_id,
                    pipeline_run_id=ledger_ctx.pipeline_run_id,
                )

        # The edges this load writes, kept for the revision record when a
        # repository of the load has one to change from.
        tracking = any(previous is not None for previous in load.changes.previous.values())
        written_keys: list[tuple[str, str, str]] = []

        async def write_new(candidates: list[tuple]) -> int:
            new = await _new_edges(graph_engine, candidates, scope_ids)
            if new:
                await write(new)
                if tracking:
                    written_keys.extend((str(edge[0]), str(edge[1]), edge[2]) for edge in new)
            return len(new)

        # Delta writes: of each batch_size edges as they resolve, only those
        # the graph does not already have.
        batch: list[tuple] = []
        new_count = 0
        checked = 0
        while True:
            try:
                edge = next(edges)
            except StopIteration as stop:
                skipped = stop.value
                break
            key = (str(edge[0]), str(edge[1]), edge[2])
            edge_keys.add(key)
            if scope_ids is not None and key[0] not in scope_ids and key[1] not in scope_ids:
                continue
            batch.append(edge)
            if len(batch) == batch_size:
                checked += len(batch)
                new_count += await write_new(batch)
                batch = []
        if batch:
            checked += len(batch)
            new_count += await write_new(batch)
        logger.info("Resolved %d code graph edge(s), skipped %d.", len(edge_keys), skipped)
        # A cluster's edges were resolved once for all members, and so were its gaps.
        relation_gaps = (
            scan.relation_gaps if precomputed is None else end.source.relation_gaps or {}
        )
        logger.info(
            "Code graph edge delta: %d new, %d already present%s.",
            new_count,
            checked - new_count,
            "" if scope_ids is None else " or awaiting another member's load",
        )

        # Insert-then-sweep: with the current snapshot fully merged, remove
        # what previous ingestions derived that this snapshot no longer does.
        # Runs even with zero edges — a shrunken repo still needs its sweep.
        stale_edges, tag_targets, dangling = await _read_current_edges(
            graph_engine, scan, edge_keys, load.existing_ids, scope_ids
        )
        removed, removed_with_nodes = await _sweep_stale_code_graph(
            graph_engine, scan, stale_edges, repo_scope, tracking
        )
        nodes_removed, edges_removed = len(removed), len(stale_edges)
        samples_removed = _delta_samples([fact.ref[2] or fact.node_id for fact in removed])

        # Retag: strip node_set names this repo carried before but not anymore.
        # No graph call when node_set is unchanged, including the untagged
        # case, so the per-file CODE route and an untagged repository
        # (node_set=None) never pay for this.
        detagged = await _detag_stale_code_graph(graph_engine, load, tag_targets, node_set)

        delta = {
            "nodes_added": load.nodes_added,
            "nodes_updated": load.nodes_updated,
            "nodes_unchanged": load.nodes_unchanged,
            "samples_added": load.samples_added,
            "samples_updated": load.samples_updated,
            "edges_added": new_count,
            "edges_removed": edges_removed,
            "nodes_removed": nodes_removed,
            "samples_removed": samples_removed,
            "node_set_detagged": detagged,
            "snapshot_id": end.snapshot_id,
            "loaded_at": datetime.now(timezone.utc).isoformat(),
        }

        removed_ids = {fact.node_id for fact in removed}
        await _record_revisions(
            end,
            scan,
            load,
            removed,
            written_keys,
            stale_edges | removed_with_nodes | {key for key in dangling if key[1] in removed_ids},
            ctx,
        )

        # Stamp last: only a load that added, swept, detagged, and got here may
        # record its snapshot id, so a crashed run can never be skipped-past later.
        await _stamp_snapshot_identity(
            graph_engine,
            scan,
            end.repo_path,
            end.snapshot_id,
            delta,
            receipt=end.source.receipt,
            repo_scope=repo_scope,
            node_set=node_set,
            snapshot_facts=await _keep_snapshot_facts(end, scan, ctx),
            relation_gaps=relation_gaps,
        )
    finally:
        # Direct edge writes, sweeps, and ledger writes may partially succeed.
        _invalidate_code_graph_snapshot(ctx)


async def _new_edges(
    graph_engine, candidates: list[tuple], scope_ids: set[str] | None
) -> list[tuple]:
    """The candidate edges to write: those the graph does not have yet.

    Looked up by the candidates' source ids, after the node writes: those add
    only part_of and belongs_to_set edges, a name no enola relation has, so the
    answer is the one the graph gave before them. A cluster member
    (``scope_ids``) also leaves an edge whose other endpoint is not in the
    graph to the member that holds that endpoint; this load writes no node
    outside ``scope_ids``.
    """
    keys = [(str(edge[0]), str(edge[1]), edge[2]) for edge in candidates]
    known: set[str] = set()
    if scope_ids is not None:
        outside = {endpoint for key in keys for endpoint in key[:2] if endpoint not in scope_ids}
        known = scope_ids | set(await _stored_nodes(sorted(outside)) if outside else ())
    present = set(await graph_engine.get_outgoing_edge_keys(sorted({key[0] for key in keys})))
    return [
        edge
        for edge, key in zip(candidates, keys)
        if key not in present and (scope_ids is None or (key[0] in known and key[1] in known))
    ]


async def _read_current_edges(
    graph_engine,
    scan: _SnapshotScan,
    current_edge_keys: set[tuple[str, str, str]],
    existing_ids: set[str],
    scope_ids: set[str] | None,
) -> tuple[set[tuple[str, str, str]], set[str], set[tuple[str, str, str]]]:
    """The edges leaving the snapshot's nodes, read once after the writes.

    Returns the stale edges for the sweep: between two current code nodes,
    not derived by this snapshot, and not a node's part_of edge to its
    repository (add_data_points writes that one from the part_of field). One
    member of a cluster (``scope_ids``) sweeps the stale edges that leave its
    own nodes, and each other member's load those that leave its own, so a
    removed edge is in the revision record of the repository it left. And
    the targets of the belongs_to_set edges of ``existing_ids``, for the detag.
    Every edge this load wrote is current or a current tag's, so reading after
    the writes finds what reading before them would.

    Last, the edges into a node the snapshot does not hold: those among them
    that end at a node the sweep removes go with it, and the revision record
    lists them.
    """
    current_ids = scan.node_repos
    source_ids = sorted(current_ids)
    stale: set[tuple[str, str, str]] = set()
    tag_targets: set[str] = set()
    dangling: set[tuple[str, str, str]] = set()
    for start in range(0, len(source_ids), _EDGE_LOOKUP_CHUNK_SIZE):
        chunk = source_ids[start : start + _EDGE_LOOKUP_CHUNK_SIZE]
        for key in await graph_engine.get_outgoing_edge_keys(chunk):
            source, target, relationship = key
            if relationship == "belongs_to_set" and source in existing_ids:
                tag_targets.add(target)
            if target not in current_ids:
                if relationship != "belongs_to_set":
                    dangling.add(key)
            elif (
                key not in current_edge_keys
                and not (relationship == "part_of" and current_ids[source] == target)
                and (scope_ids is None or source in scope_ids)
            ):
                stale.add(key)
    return stale, tag_targets, dangling


def _code_graph_node_types() -> set:
    """Every graph node type this pipeline produces, CodeRepository included."""
    return {model.__name__ for model in KIND_TO_MODEL.values()} | {CodeRepository.__name__}


def _repository_file(node_id: str, repo: str, kind: str, name: str, file_path: str) -> str:
    """A stored fact's file relative to its repository, the form its node id hashes.

    A cluster load stores ``file_path`` with the repo label in front (see
    ``_fact_file``); the node id tells which form the stored one is. A node
    written before the id covered the file keeps the stored path.
    """
    relative = file_path.removeprefix(repo + "/")
    if relative != file_path and str(fact_node_id(repo, kind, name, relative)) == node_id:
        return relative
    return file_path


async def _removed_facts(node_ids: list[str]) -> list[RemovedFact]:
    """What a revision record needs of each node the sweep is about to remove."""
    removed = []
    for start in range(0, len(node_ids), _SWEEP_CHUNK_SIZE):
        chunk = node_ids[start : start + _SWEEP_CHUNK_SIZE]
        stored = await _stored_nodes(chunk)
        for node_id in chunk:
            node = stored.get(node_id)
            enola_id = _read_repo_node_property(node, "enola_id")
            repo, kind, name, file_path = (
                str(_read_repo_node_property(node, key) or "")
                for key in ("repo", "kind", "name", "file_path")
            )
            removed.append(
                RemovedFact(
                    node_id=node_id,
                    enola_id=enola_id if is_enola_id(enola_id) else None,
                    ref=(repo, kind, name, _repository_file(node_id, repo, kind, name, file_path)),
                    signature=fact_signature(_stored_fact_properties(node)),
                )
            )
    return removed


async def _sweep_stale_code_graph(
    graph_engine,
    scan: _SnapshotScan,
    stale_edges: set[tuple[str, str, str]],
    repo_scope: str | None,
    tracking: bool,
) -> tuple[list[RemovedFact], set[tuple[str, str, str]]]:
    """Remove code graph nodes/edges no longer derivable from the snapshot.

    The stale nodes are the code-graph nodes of the repos covered by this
    snapshot (found in the database: a repository node by name, any other by
    its repo field) that the snapshot no longer derives; other datasets'
    content and other repos in the same graph are untouched. One member of a
    cluster (``repo_scope``) sweeps its own nodes only: each member's load
    sweeps its own, so a removed fact is in its own repository's revision
    record. ``stale_edges`` come from ``_read_current_edges``.

    Returns the removed nodes and, when ``tracking`` (a revision record will
    be written), the edges that left those nodes and went with them.
    """
    from cognee.infrastructure.databases.provenance.delete_data import EdgeIdentity

    repos = [repo_scope] if repo_scope is not None else sorted(scan.repos)
    fact_types = sorted(_code_graph_node_types() - {CodeRepository.__name__})
    stored_ids = await graph_engine.get_node_ids_by_property(fact_types, "repo", repos)
    stored_ids += await graph_engine.get_node_ids_by_property(
        [CodeRepository.__name__], "name", repos
    )
    stale_node_ids = sorted({node_id for node_id in stored_ids if node_id not in scan.node_repos})
    removed = await _removed_facts(stale_node_ids)

    removed_with_nodes: set[tuple[str, str, str]] = set()
    if stale_node_ids:
        for start in range(0, len(stale_node_ids), _SWEEP_CHUNK_SIZE):
            chunk = stale_node_ids[start : start + _SWEEP_CHUNK_SIZE]
            if tracking:
                removed_with_nodes.update(await graph_engine.get_outgoing_edge_keys(chunk))
            await graph_engine.delete_nodes(chunk)
        logger.info("Swept %d stale code graph node(s).", len(stale_node_ids))

    edges = [
        EdgeIdentity(source_id=source, target_id=target, relationship_name=relationship)
        for source, target, relationship in sorted(stale_edges)
    ]
    if edges:
        for start in range(0, len(edges), _SWEEP_CHUNK_SIZE):
            await graph_engine.delete_edge_triples(edges[start : start + _SWEEP_CHUNK_SIZE])
        logger.info("Swept %d stale code graph edge(s).", len(edges))

    return removed, removed_with_nodes


async def _record_revisions(
    end: _SnapshotEnd,
    scan: _SnapshotScan,
    load: _CodeGraphLoad,
    removed: list[RemovedFact],
    edges_added: list[tuple[str, str, str]],
    edges_removed: set[tuple[str, str, str]],
    ctx: Optional["PipelineContext"],
) -> None:
    """Store the revision record of each repository this load changed (see ``history.py``).

    A repository whose graph already held this snapshot gets none, nor one
    whose change is empty. One the graph held no stamped snapshot of gets a
    baseline. Each record is a new node owned by the repository's Data row
    (when the pipeline has one) and linked to the repository node.
    """
    from cognee.tasks.storage.add_data_points import add_data_points

    snapshot_id = end.snapshot_id
    if snapshot_id is None:
        return
    repos = [end.repo_scope] if end.repo_scope is not None else sorted(scan.repos)
    previous = {repo: load.changes.previous.get(repo) for repo in repos}
    changes = assemble_changes(
        [repo for repo in repos if previous[repo] not in (None, snapshot_id)],
        end.repo_scope,
        load.changes,
        scan.node_enola_ids,
        scan.enola_id_index,
        removed,
        edges_added,
        edges_removed,
    )
    indexed_at = datetime.now(timezone.utc).isoformat()
    records = []
    for repo in repos:
        change = changes.get(repo)
        if previous[repo] == snapshot_id or (change is not None and change.is_empty()):
            continue
        fact_counts: Counter = Counter()
        if change is None:
            for (fact_repo, kind, _name), carriers in scan.named.items():
                if fact_repo == repo:
                    fact_counts[kind] += len(carriers)
        records.append(
            build_revision(
                # The time is part of the identity: a tree indexed again later
                # has the snapshot id it had before, and is a new revision.
                fact_node_id(repo, "revision", f"{indexed_at} {snapshot_id}"),
                repo,
                snapshot_id,
                previous[repo],
                indexed_at,
                CODE_GRAPH_MAPPING_VERSION,
                end.source.receipt,
                change,
                fact_counts,
            )
        )
    if records:
        await add_data_points(
            records,
            custom_edges=[
                (
                    str(record.id),
                    str(fact_node_id(record.repo, "repository", record.repo)),
                    REVISION_EDGE,
                    {},
                )
                for record in records
            ],
            ctx=ctx if _pipeline_data_id(ctx) is not None else None,
            graph_only=True,
            index_edges=False,
        )
        logger.info("Recorded %d code graph revision(s).", len(records))


async def _detag_stale_code_graph(
    graph_engine,
    load: _CodeGraphLoad,
    tag_targets: set[str],
    node_set: list[str] | None,
) -> list[str]:
    """Strip node_set tags this repo's surviving code nodes carry but should not.

    Stale tags are read off the nodes themselves (their ``belongs_to_set``
    edges and property), so a tag left behind by a crashed run is found too.
    A node rewrite never removes edges, so stale edges are deleted on every
    backend; the property is only stale on Neo4j, whose rewrite unions it.

    The nodes are this load's nodes the graph held before it wrote them, with
    the tags they carried then (``load``), and ``tag_targets`` the targets of
    their belongs_to_set edges. For one member of a multi-repo snapshot those
    are that member's nodes only: the other members carry their own rows'
    tags, which are not stale just because they differ from this row's.

    Edges are stale by NodeSet id, the property by exact name: a respelling
    ("Team-A" -> "team-a") keeps the shared edge but drops the old spelling.
    """
    from cognee.infrastructure.databases.provenance.delete_data import EdgeIdentity

    code_node_ids = sorted(load.existing_ids)
    if not code_node_ids:
        return []

    property_names = load.existing_tags
    current = set(node_set or [])
    current_ids_by_name = {NodeSet.id_for(name) for name in current}
    # Only a target that is not a current tag can be stale: name those alone.
    current_targets = {str(tag_id) for tag_id in current_ids_by_name}
    stale_targets = sorted(tag_targets - current_targets)
    targets = await _stored_nodes(stale_targets) if stale_targets else {}
    edge_names = {
        _read_repo_node_property(node, "name")
        for node in targets.values()
        if _read_repo_node_property(node, "type") == NodeSet.__name__
        and isinstance(_read_repo_node_property(node, "name"), str)
    }
    stale_edge_names = sorted(
        name
        for name in edge_names | property_names
        if NodeSet.id_for(name) not in current_ids_by_name
    )
    stale_property_names = sorted(property_names - current)
    if not stale_edge_names and not stale_property_names:
        return []

    stale_edges = [
        EdgeIdentity(
            source_id=node_id,
            target_id=str(NodeSet.id_for(name)),
            relationship_name="belongs_to_set",
        )
        for node_id in code_node_ids
        for name in stale_edge_names
    ]
    for start in range(0, len(stale_edges), _SWEEP_CHUNK_SIZE):
        await graph_engine.delete_edge_triples(stale_edges[start : start + _SWEEP_CHUNK_SIZE])
    if stale_property_names:
        for start in range(0, len(code_node_ids), _SWEEP_CHUNK_SIZE):
            await graph_engine.remove_belongs_to_set_tags(
                stale_property_names, node_ids=code_node_ids[start : start + _SWEEP_CHUNK_SIZE]
            )

    removed = sorted(set(stale_edge_names) | set(stale_property_names))
    logger.info(
        "Removed stale node_set tag(s) %s from %d code graph node(s).",
        removed,
        len(code_node_ids),
    )
    return removed


def receipt_projection(receipt: dict | None) -> dict | None:
    """The receipt.json fields kept on the repository node (see _RECEIPT_PROJECTION_KEYS)."""
    if not isinstance(receipt, dict):
        return None
    projection = {key: receipt[key] for key in _RECEIPT_PROJECTION_KEYS if key in receipt}
    return projection or None


async def _keep_snapshot_facts(
    end: _SnapshotEnd, scan: _SnapshotScan, ctx: Optional["PipelineContext"]
) -> dict[str, str]:
    """Keep the loaded snapshot's facts for each repository this load stamps.

    Returns repository name -> where its copy is (``CodeRepository.snapshot_facts``).
    Empty outside a dataset and for a snapshot without an identity, which is
    never stamped. A repository whose facts.jsonl was rewritten since the load
    read it has no entry (see ``keep_snapshot_facts``).
    """
    dataset_id = getattr(getattr(ctx, "dataset", None), "id", None)
    if dataset_id is None or end.snapshot_id is None:
        return {}
    kept = {}
    for repo in [end.repo_scope] if end.repo_scope is not None else sorted(scan.repos):
        location = kept_snapshot_location(dataset_id, fact_node_id(repo, "repository", repo))
        if await asyncio.to_thread(
            keep_snapshot_facts,
            location,
            end.source.snapshot_dir,
            end.snapshot_id,
            end.source.receipt,
        ):
            kept[repo] = location
        else:
            logger.warning(
                "facts.jsonl in '%s' changed after the code graph of '%s' was read from it; "
                "no copy of the snapshot is kept, and stamp checks on this repository are "
                "unavailable until it is indexed again.",
                end.source.snapshot_dir,
                repo,
            )
    return kept


async def _stamp_snapshot_identity(
    graph_engine,
    scan: _SnapshotScan,
    repo_path: str | Path | None,
    snapshot_id: str | None,
    delta: dict | None = None,
    receipt: dict | None = None,
    repo_scope: str | None = None,
    node_set: list[str] | None = None,
    snapshot_facts: dict[str, str] | None = None,
    relation_gaps: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Record the loaded snapshot's identity, delta, receipt and tag on the repository nodes.

    ``relation_gaps`` are the relations of the snapshot this load could not
    tie to one fact, by source repository (``_SnapshotScan.relation_gaps``): a
    repository it does not name tied all of its own.

    With repo_scope only that member is stamped: the other members of the
    snapshot have not loaded yet, and a stamp would make their load skip.

    This rewrites the CodeRepository node through ``add_nodes``, so it carries
    the tag itself, as names (the stored shape): omitting it would erase the
    tag on adapters that overwrite node properties wholesale.
    """
    if snapshot_id is None:
        return
    fallback_repo = repo_scope or scan.fallback_repo
    repos = {repo_scope} if repo_scope else scan.repos
    last_receipt = receipt_projection(receipt)
    source_node_set = ", ".join(node_set) if node_set else None
    repositories = [
        CodeRepository(
            id=fact_node_id(repo, "repository", repo),
            name=repo,
            path=str(repo_path) if repo_path and repo == fallback_repo else repo,
            last_snapshot_id=snapshot_id,
            last_mapping_version=CODE_GRAPH_MAPPING_VERSION,
            last_delta=delta,
            last_receipt=last_receipt,
            last_relation_gaps=(relation_gaps or {}).get(repo) or empty_relation_gaps(),
            snapshot_facts=(snapshot_facts or {}).get(repo),
            belongs_to_set=list(node_set) if node_set else None,
            source_node_set=source_node_set,
        )
        for repo in sorted(repos)
    ]
    await graph_engine.add_nodes(repositories)


def get_code_graph_tasks(
    repo_path: str | Path,
    snapshot_dir: str | Path | None = None,
    timeout: float = 600.0,
    index_vectors: bool = False,
    repo_scope: str | None = None,
    snapshot: ParsedSnapshot | None = None,
) -> list[Task]:
    """The enola code graph pipeline as a task list: one task, ``load_code_graph``.

    index_vectors is opt-in because SearchType.CODE uses graph indexes only.
    Enable it when the same code facts must also feed semantic/completion
    retrievers, which may require an embedding provider API key. repo_scope
    loads one member of the multi-repo snapshot in snapshot_dir; ``snapshot``
    is that snapshot already parsed, shared by the members' task lists.
    """
    return [
        Task(
            load_code_graph,
            repo_path=repo_path,
            snapshot_dir=snapshot_dir,
            timeout=timeout,
            repo_scope=repo_scope,
            snapshot=snapshot,
            graph_only=not index_vectors,
        ),
    ]
