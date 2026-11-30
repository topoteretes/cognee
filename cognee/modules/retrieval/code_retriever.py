"""Deterministic queries over an Enola-derived Cognee code graph.

The retriever intentionally uses only the graph adapter.  It does not invoke an
LLM, an embedding engine, or vector search.  ``query`` is the human-readable
seed while ``config`` selects one exact graph operation and its arguments.
The text-driven operations (``search``, ``ask``) rank facts with an in-memory
BM25 index over names, docstrings and paths (code_search_index.py), built on
first use and kept with the cached snapshot.

For backend portability, the retriever loads the dataset-scoped code subgraph
through the graph adapter. Parsed graph indexes are cached by dataset and graph
database identity, with bounded LRU/TTL retention and explicit invalidation by
the code-graph write pipeline. Callers should select the narrowest dataset that
contains the repositories they want to traverse.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import heapq
import inspect
import json
import math
import os
import re
import time
from collections import OrderedDict, defaultdict, deque
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from threading import Lock, RLock
from types import SimpleNamespace
from typing import Any
from uuid import UUID

from cognee.context_global_variables import current_dataset_id
from cognee.exceptions import CogneeValidationError
from cognee.infrastructure.databases.graph import get_graph_engine
from cognee.infrastructure.databases.graph.config import get_graph_context_config
from cognee.modules.retrieval.base_retriever import BaseRetriever
from cognee.modules.retrieval.code_blind_spots import blind_spots
from cognee.modules.retrieval.code_change_diagram import (
    DIAGRAM_BOUNDS,
    DIAGRAM_VIEWS,
    change_view,
    render_view,
    rules_view,
)
from cognee.modules.retrieval.code_diff import parse_unified_diff
from cognee.modules.retrieval.code_graph_diagram import DIAGRAM_FORMATS, render_result_diagram
from cognee.modules.retrieval.code_history import (
    RevisionLog,
    blame_fact,
    blame_relation,
    compose_changes,
    expand_changes,
    recorded_relations,
    revision_header,
)
from cognee.modules.retrieval.code_search_index import CodeSearchIndex, query_terms

CODE_NODE_TYPES = (
    "ApiEndpoint",
    "CodeAssociation",
    "CodeExtractionAccount",
    "CodeInsight",
    "CodeIntent",
    "CodeLintFinding",
    "CodeModule",
    "CodeService",
    "CodeSymbol",
    "CodeTestReference",
    "CodeFileReference",
    # Enola flows (flows.json) load with the code graph but are held aside
    # from the fact indexes; see _CodeGraphSnapshot.flows.
    "CodeFlow",
    "ExternalDependency",
    "StorageResource",
)

_KIND_BY_TYPE = {
    "ApiEndpoint": "route",
    "CodeAssociation": "association",
    "CodeExtractionAccount": "extraction",
    "CodeInsight": "insight",
    "CodeIntent": "intent",
    "CodeLintFinding": "lint",
    "CodeModule": "module",
    "CodeService": "service",
    "CodeSymbol": "symbol",
    "CodeTestReference": "test_ref",
    "CodeFileReference": "file_ref",
    "CodeFlow": "flow",
    "ExternalDependency": "dependency",
    "StorageResource": "storage",
}
_TYPE_BY_KIND = {kind: node_type for node_type, kind in _KIND_BY_TYPE.items()}
_FLOW_TYPE = "CodeFlow"
# Answers of enola analyses kept on the graph (tasks/code_graph/review.py and
# rules.py), one node per repository: no facts, each read by one operation.
_REVIEW_TYPE = "CodeReview"
_RULE_PROPOSALS_TYPE = "CodeRuleProposals"
_RULE_PLAN_TYPE = "CodeRulePlan"
_STORED_ANSWER_TYPES = (_REVIEW_TYPE, _RULE_PROPOSALS_TYPE, _RULE_PLAN_TYPE)
# The record of each index that changed a repository (tasks/code_graph/history.py).
# The records grow with every index, so they are not part of the graph every
# operation loads: the operations that read them load them (see _reads_history).
_REVISION_TYPE = "CodeRevision"
# The kinds node_types/kinds filters accept: flows are not facts, so no
# fact-shaped operation can select them.
_FACT_TYPE_BY_KIND = {
    kind: node_type for kind, node_type in _TYPE_BY_KIND.items() if node_type != _FLOW_TYPE
}
# The facts a framework extractor derives from a declaration and names after it
# (an ORM model's storage, a relation method's association), as node types;
# extract_code_graph._DECLARATION_VIEW_KINDS holds the same kinds.
_DECLARATION_VIEW_TYPES = frozenset({_TYPE_BY_KIND["storage"], _TYPE_BY_KIND["association"]})
_OPERATIONS = {
    "query_facts",
    "explore",
    "traverse",
    "find_path",
    "impact_analysis",
    "insights",
    "architecture",
    "delta",
    "history",
    "revision",
    "blame",
    "review",
    "locate",
    "test_plan",
    "rules_for_file",
    "rule_proposals",
    "capabilities",
    "search",
    "neighbors",
    "subgraph",
    "flows",
    "hubs",
    "ask",
}
# Results with no node/edge graph to draw: asking them for a diagram is an error.
_UNDRAWABLE_OPERATIONS = {
    "capabilities",
    "search",
    "flows",
    "hubs",
    "ask",
    "locate",
    "rules_for_file",
    "rule_proposals",
    "history",
    "revision",
    "blame",
}
# The diagrams of the operations that draw a view of their answer rather than
# its facts (code_change_diagram), the first being the one drawn unasked.
_DIAGRAM_VIEWS = {"test_plan": ("change",), "review": ("change", "rules")}
# How many hops of dependents the operations that take a change follow by
# default: test_plan as far as the plugin's test plan asked enola's impact
# (6), review's "where to look" as far as enola's impact goes unasked (3).
_TEST_PLAN_DEPTH = 6
_WHERE_TO_LOOK_DEPTH = 3
_CHANGE_MAX_DEPTH = 10
# enola's rule for the endpoints a change reaches: a handler reaches the
# change through these relations, at most twenty of them deep.
_ENDPOINT_RELATIONS = frozenset({"calls", "instantiates", "injects"})
_ENDPOINT_WALK_MAX_DEPTH = 20
# Where a client writes an accepted rule proposal.
_RULES_DIRECTORY = "enola/constraints"
# Edges that say where a fact lives rather than what it does. hubs and ask's
# neighbourhood skip them unless relation_types names them (has_method stays:
# a type's methods are its behaviour).
_CONTAINMENT_EDGE_TYPES = {"part_of", "declares", "evidences"}
_ROUTE_EDGE_TYPES = {"handled_by", "makes_request", "reaches_route"}
_SEARCH_DEFAULT_KINDS = ("symbol", "route", "flow", "module", "storage", "service")
# _match_tier of a fact's name against the whole query: an exact name (tier
# 3) or a short name / qualified suffix (tier 2) lifts the hit.
_EXACT_NAME_BONUS = {3: 5.0, 2: 2.5}
_TEST_PATH_SEGMENTS = {"test", "tests", "__tests__", "spec", "testdata"}
_TEST_FILE_NAME = re.compile(
    r"test_.*\.py|.*_test\.(?:py|go)|.*\.(?:test|spec)\.(?:js|jsx|ts|tsx)"
    r"|.*Test\.java|.*Tests\.cs|.*_spec\.rb"
)
# Enola walks a flow at most eight calls deep and stops at 5000 symbols; the
# reverse walk that finds the flows through a symbol keeps the same bounds.
# A POSIX root or a Windows drive, with forward slashes (locate normalizes them).
_ABSOLUTE_PATH = re.compile(r"/|[A-Za-z]:/")
_FLOW_WALK_MAX_DEPTH = 8
_FLOW_WALK_MAX_VISITED = 5000
_ASK_MAX_FLOWS = 3
_CAPABILITIES_VERSION = 1
# Defaults and caps of the navigation operations, reported verbatim by
# capabilities so a client can size its requests.
_LIMITS: dict[str, dict[str, Any]] = {
    "search": {"limit": {"default": 10, "max": 50}},
    "neighbors": {"limit": {"default": 50, "max": 200}},
    "subgraph": {
        "seeds": 20,
        "depth": {"default": 1, "max": 3},
        "max_nodes": {"default": 100, "max": 500},
        "max_edges": {"default": 300, "max": 1000},
    },
    "flows": {"limit": {"default": 20, "max": 50}},
    "hubs": {"limit": {"default": 20, "max": 100}},
    "ask": {
        "max_seeds": {"default": 5, "max": 10},
        "max_nodes": {"default": 60, "max": 200},
        "max_citations": {"default": 25, "max": 60},
    },
}
_NO_CODE_GRAPH_MESSAGE = (
    "CODE found no code graph in this dataset. Index a repository into it first (add or "
    "remember the repository, then cognify), or search the dataset that holds it."
)
_NO_FLOWS_MESSAGE = (
    "CODE flows are not available: this dataset's code graph has no flows. Flows come from "
    "Enola's flows.json, which an Enola release with flows support writes; re-index the "
    "repository with such a release to add them."
)
# The node kinds an architecture overview shows by default: the module
# structure plus what it exposes (routes), persists to (storage) and deploys
# as (services). Symbols, import edges and declared packages are rolled up
# into module-to-module edges rather than drawn.
_ARCHITECTURE_DEFAULT_TYPES = {"CodeModule", "ApiEndpoint", "StorageResource", "CodeService"}
# Edges that describe containment or synthesis rather than a dependency.
_ARCHITECTURE_SKIPPED_EDGE_TYPES = {"part_of", "has_method", "evidences"}
_TYPE_SYMBOL_KINDS = {"struct", "class", "interface", "type"}
_CODE_EXTENSIONS = {
    "c",
    "cc",
    "cpp",
    "cs",
    "go",
    "h",
    "hpp",
    "java",
    "js",
    "jsx",
    "kt",
    "kts",
    "m",
    "mjs",
    "mm",
    "php",
    "py",
    "rb",
    "rs",
    "scala",
    "swift",
    "ts",
    "tsx",
}
_MISSING = object()
_CODE_GRAPH_SNAPSHOT_FORMAT_VERSION = 2
_DEFAULT_CODE_GRAPH_CACHE_MAX_ENTRIES = 16
_DEFAULT_CODE_GRAPH_CACHE_TTL_SECONDS = 60.0
_GRAPH_IDENTITY_FIELDS = (
    "graph_database_provider",
    "graph_database_url",
    "graph_database_name",
    "graph_database_username",
    "graph_database_host",
    "graph_database_port",
    "graph_database_key",
    "graph_file_path",
    "graph_dataset_database_handler",
)
_INTERNAL_EDGE_PROPERTIES = {
    "source_node_id",
    "target_node_id",
    "relationship_name",
    "relationship_type",
    "edge_text",
    "created_at",
    "updated_at",
}


class CodeSearchValidationError(CogneeValidationError):
    """Invalid deterministic CODE operation or graph-node resolution.

    ``error_code`` is a stable, machine-readable reason (``unknown_operation``,
    ``invalid_argument``, ``not_found``, ``ambiguous``, ``no_code_graph``,
    ``feature_unavailable``, ``snapshot_unavailable``) and ``error_param`` names
    the offending argument when there is one; the REST error handler returns
    both beside ``detail``.
    """

    def __init__(
        self,
        message: str,
        *,
        code: str = "invalid_argument",
        param: str | None = None,
    ):
        super().__init__(message=message, name="CodeSearchValidationError", log=False)
        self.error_code = code
        self.error_param = param


class CodeSeedNotFoundError(CodeSearchValidationError):
    """A seed name/id did not resolve (or was ambiguous) in this dataset's graph.

    Distinct from argument-validation errors: in a multi-dataset search, a seed
    that one dataset cannot resolve is a per-dataset miss, not a bad request,
    so the search layer reports it per dataset instead of failing the call.
    An ambiguous name carries ``error_code="ambiguous"``.
    """

    def __init__(self, message: str, *, code: str = "not_found", param: str | None = None):
        super().__init__(message, code=code, param=param)


class CodeGraphUnavailableError(CodeSeedNotFoundError):
    """The dataset has no code graph (``no_code_graph``), or its graph lacks the
    data an operation needs (``feature_unavailable``: flows without flows.json;
    ``snapshot_unavailable``: a stamp check without the kept facts of the
    snapshot the graph was loaded from).

    It derives from the seed miss on purpose: both say "this dataset cannot
    answer", not "the request is wrong". A multi-dataset search reports either
    one per dataset (search.py ``_report_code_seed_miss``) instead of failing
    the call, and recall's code lane turns either into "no code facts".
    """

    def __init__(self, message: str, *, code: str = "no_code_graph", param: str | None = None):
        super().__init__(message, code=code, param=param)


def _json_key(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _normalize_value(value: Any) -> Any:
    """Convert backend-specific UUID/JSON containers into plain JSON values."""
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _normalize_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        items = [_normalize_value(item) for item in value]
        return sorted(items, key=_json_key) if isinstance(value, set) else items
    if hasattr(value, "model_dump"):
        return _normalize_value(value.model_dump())
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith(("{", "[")):
            try:
                return _normalize_value(json.loads(stripped))
            except (TypeError, ValueError):
                pass
    return value


def _normalize_properties(value: Any) -> dict[str, Any]:
    """Flatten adapters which return user properties under ``properties``."""
    normalized = _normalize_value(value)
    if not isinstance(normalized, dict):
        return {}
    nested = normalized.get("properties")
    if isinstance(nested, dict):
        normalized = {
            **nested,
            **{key: val for key, val in normalized.items() if key != "properties"},
        }
    return normalized


def _as_strings(value: Any, field: str) -> list[str]:
    if value in (None, ""):
        return []
    if isinstance(value, str):
        return [value]
    if not isinstance(value, (list, tuple, set)):
        raise CodeSearchValidationError(
            f"CODE {field} must be a string or a list of strings.", param=field
        )
    if not all(isinstance(item, str) and item for item in value):
        raise CodeSearchValidationError(
            f"CODE {field} must contain only non-empty strings.", param=field
        )
    return sorted(set(value)) if isinstance(value, set) else list(dict.fromkeys(value))


def _bounded_int(value: Any, *, field: str, default: int, maximum: int) -> int:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int):
        raise CodeSearchValidationError(f"CODE {field} must be an integer.", param=field)
    if value <= 0:
        return default
    return min(value, maximum)


def _count(value: Any, *, field: str, default: int, maximum: int) -> int:
    """A limit of the navigation operations: like _bounded_int, but negative is an error.

    None and 0 mean the default; values above the maximum are capped.
    """
    if isinstance(value, int) and not isinstance(value, bool) and value < 0:
        raise CodeSearchValidationError(
            f"CODE {field} must be a non-negative integer.", param=field
        )
    return _bounded_int(value, field=field, default=default, maximum=maximum)


def _offset(value: Any) -> int:
    if value is None:
        return 0
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise CodeSearchValidationError(
            "CODE offset must be a non-negative integer.", param="offset"
        )
    return value


def _confidence(value: Any, *, field: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise CodeSearchValidationError(
            f"CODE {field} must be a number between 0 and 1.", param=field
        )
    return float(value)


def _optional_bool(value: Any, *, field: str) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in {"true", "false"}:
        return value.strip().lower() == "true"
    raise CodeSearchValidationError(f"CODE {field} must be a boolean.", param=field)


def _direction(value: Any, *, default: str) -> str:
    direction = str(value or default).lower()
    if direction not in {"forward", "reverse", "both"}:
        raise CodeSearchValidationError(
            "CODE direction must be 'forward', 'reverse', or 'both'.", param="direction"
        )
    return direction


def _node_type(value: str, field: str = "node_types") -> str:
    if value in _FACT_TYPE_BY_KIND.values():
        return value
    normalized = value.strip().lower()
    if normalized in _FACT_TYPE_BY_KIND:
        return _FACT_TYPE_BY_KIND[normalized]
    for candidate in _FACT_TYPE_BY_KIND.values():
        if candidate.lower() == normalized:
            return candidate
    raise CodeSearchValidationError(
        f"Unsupported CODE node kind/type {value!r}; expected one of "
        f"{', '.join(sorted(_FACT_TYPE_BY_KIND))}.",
        param=field,
    )


def _node_types(value: Any, field: str = "node_types") -> set[str] | None:
    values = _as_strings(value, field)
    return {_node_type(item, field) for item in values} if values else None


def _is_test_path(file_path: str) -> bool:
    """Whether a path looks like test code: a test directory or a test file name."""
    parts = [part for part in file_path.replace("\\", "/").split("/") if part]
    if not parts:
        return False
    if any(part.lower() in _TEST_PATH_SEGMENTS for part in parts):
        return True
    return _TEST_FILE_NAME.fullmatch(parts[-1]) is not None


def _mappings(value: Any) -> list[Mapping[str, Any]]:
    """The mapping items of a list prop (Enola refs, stages); anything else is empty."""
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, Mapping)]


def _int_or_none(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _scalar_text(value: Any) -> str:
    if value is True:
        return "true"
    if value is False:
        return "false"
    if value is None:
        return "null"
    if isinstance(value, (dict, list)):
        return _json_key(value)
    return str(value)


@dataclass(frozen=True)
class _CodeTextIndex:
    """The text-search structures, built on first use: BM25 plus a name lookup."""

    bm25: CodeSearchIndex
    # Casefolded full names and _short_names forms -> node/flow ids, so an
    # exact or short-name match is found even when every query token is a
    # stopword.
    name_forms: dict[str, tuple[str, ...]]


class _CodeGraphSnapshot:
    """Stable in-memory indexes and adjacency over one dataset-scoped graph."""

    def __init__(self, raw_nodes: Iterable[Any], raw_edges: Iterable[Any]):
        self.nodes: dict[str, dict[str, Any]] = {}
        # Repository nodes are deliberately NOT facts (kept out of every fact
        # index and traversal); they are held aside only for the delta
        # operation, which reports the last ingestion's changes.
        self.repositories: dict[str, dict[str, Any]] = {}
        # Flow nodes (Enola's flows.json) are held aside the same way, so no
        # fact operation sees them; flows, search, ask and capabilities read
        # them through the flow indexes built below.
        self.flows: dict[str, dict[str, Any]] = {}
        # The stored `enola check` verdicts (CodeReview nodes), one per
        # repository: no fact either, read only by the review operation.
        self.reviews: dict[str, dict[str, Any]] = {}
        # The stored `constraints mine` candidates and `plan` answers, held
        # aside the same way for rule_proposals and rules_for_file.
        self.rule_proposals: dict[str, dict[str, Any]] = {}
        self.rule_plans: dict[str, dict[str, Any]] = {}
        held_aside = {
            "CodeRepository": self.repositories,
            _FLOW_TYPE: self.flows,
            _REVIEW_TYPE: self.reviews,
            _RULE_PROPOSALS_TYPE: self.rule_proposals,
            _RULE_PLAN_TYPE: self.rule_plans,
        }
        for item in raw_nodes or []:
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                continue
            raw_id, raw_properties = item
            node_id = str(raw_id)
            properties = _normalize_properties(raw_properties)
            # Every node written since docs were read has a doc field, null
            # when undocumented. Ladybug keeps the null; Neo4j and older nodes
            # have no key. Drop it so ``doc`` is present exactly on documented
            # facts and the property filters match on documented facts only.
            doc = properties.get("doc", _MISSING)
            if doc is not _MISSING and not (isinstance(doc, str) and doc.strip()):
                del properties["doc"]
            node_type = properties.get("type")
            if node_type in held_aside:
                properties["id"] = node_id
                held_aside[node_type][node_id] = properties
                continue
            if node_type not in CODE_NODE_TYPES:
                continue
            properties["id"] = node_id
            self.nodes[node_id] = properties

        from cognee.tasks.code_graph.extract_code_graph import AMBIGUOUS_RELATION_PREFIX

        normalized_edges = []
        flow_edges: set[tuple[str, str, str]] = set()
        # References enola could not tie to one of several same-named facts
        # (``ambiguous_<relation>`` edges, one per fact of the name), held
        # aside as target -> {(source, relation)}: no operation reads one as a
        # relation; the dependents walk of test_plan and review follows them
        # and says so.
        ambiguous: dict[str, set[tuple[str, str]]] = defaultdict(set)
        for item in raw_edges or []:
            if not isinstance(item, (tuple, list)) or len(item) < 3:
                continue
            source_id, target_id, relationship = map(str, item[:3])
            if source_id in self.flows and target_id in self.nodes:
                flow_edges.add((source_id, relationship, target_id))
                continue
            if source_id not in self.nodes or target_id not in self.nodes:
                continue
            if relationship.startswith(AMBIGUOUS_RELATION_PREFIX):
                ambiguous[target_id].add(
                    (source_id, relationship.removeprefix(AMBIGUOUS_RELATION_PREFIX))
                )
                continue
            properties = _normalize_properties(item[3] if len(item) > 3 else {})
            normalized_edges.append(
                {
                    "source_id": source_id,
                    "target_id": target_id,
                    "type": relationship,
                    "properties": properties,
                }
            )

        normalized_edges.sort(
            key=lambda edge: (
                edge["source_id"],
                edge["target_id"],
                edge["type"],
                _json_key(edge["properties"]),
            )
        )
        self.edges = []
        seen_edges: set[tuple[str, str, str]] = set()
        for edge in normalized_edges:
            identity = (edge["source_id"], edge["target_id"], edge["type"])
            if identity in seen_edges:
                continue
            seen_edges.add(identity)
            self.edges.append(edge)

        self.ambiguous_reverse: dict[str, list[tuple[str, str]]] = {
            target_id: sorted(references) for target_id, references in ambiguous.items()
        }
        self.forward: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.reverse: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for edge in self.edges:
            self.forward[edge["source_id"]].append(edge)
            self.reverse[edge["target_id"]].append(edge)
        for adjacency in (self.forward, self.reverse):
            for node_id in adjacency:
                adjacency[node_id].sort(key=self.edge_sort_key)

        self.by_type: dict[str, set[str]] = defaultdict(set)
        self.by_name: dict[str, set[str]] = defaultdict(set)
        self.by_file: dict[str, set[str]] = defaultdict(set)
        self.by_repo: dict[str, set[str]] = defaultdict(set)
        # enola's own fact id (32 hex chars) -> cognee node id, so callers can
        # seed operations with ids copied from facts.jsonl or from enola's MCP
        # tools. Several enola ids may collapse onto one node; the node keeps
        # the first, so only that one is addressable here.
        self.by_enola_id: dict[str, str] = {}
        self.by_property: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
        for node_id, node in sorted(
            self.nodes.items(), key=lambda item: self.node_sort_key(item[0])
        ):
            self.by_type[str(node.get("type", ""))].add(node_id)
            self.by_name[str(node.get("name", ""))].add(node_id)
            self.by_file[self.file_of(node)].add(node_id)
            self.by_repo[str(node.get("repo", ""))].add(node_id)
            enola_id = node.get("enola_id")
            if isinstance(enola_id, str) and enola_id:
                self.by_enola_id.setdefault(enola_id, node_id)
            for key, value in node.items():
                if key != "fact_properties":
                    self._index_property(node_id, key, value)
            for key, value in self.properties_of(node).items():
                self._index_property(node_id, key, value)

        self.declaration_of = self._index_declarations()
        self.documented = {node_id for node_id, node in self.nodes.items() if self.doc_of(node)}
        # Test code (see _is_test_path), judged once per file: search, ask and
        # hubs leave it out unless include_tests is set.
        self.test_nodes = set(self.by_type.get("CodeTestReference", ()))
        for file_path, node_ids in self.by_file.items():
            if _is_test_path(file_path):
                self.test_nodes |= node_ids
        self._index_flows(flow_edges)
        # The revision records, set by the first operation that reads them
        # (CodeRetriever._history_log) and kept for the snapshot's lifetime.
        self.history = RevisionLog(())
        self.history_loaded = False
        self._fact_refs: dict[str, list[str]] | None = None
        self._text_index: _CodeTextIndex | None = None
        self._text_index_lock = Lock()

    def repo_matcher(self, repo_filter: str | None) -> Callable[[str], bool]:
        """Whether a repository is one a ``repo`` argument names; every one without it.

        A repository of exactly that name (case aside) is the answer alone;
        only when there is none do the names containing the text match, so
        ``shop`` does not also mean ``shop-origin``.
        """
        lowered = (repo_filter or "").strip().casefold()
        if not lowered:
            return lambda repo: True
        names = {str(node.get("name") or "") for node in self.repositories.values()}
        names.update(self.by_repo)
        names.update(self.history.by_repo)
        if any(name.casefold() == lowered for name in names):
            return lambda repo: repo.casefold() == lowered
        return lambda repo: lowered in repo.casefold()

    def snapshot_ids(self) -> dict[str, Any]:
        """Each repository's name -> the id of the enola snapshot its graph was loaded
        from (``CodeRepository.last_snapshot_id``; None while a load has not completed)."""
        return {
            str(node.get("name") or ""): node.get("last_snapshot_id")
            for node in sorted(
                self.repositories.values(), key=lambda node: str(node.get("name") or "")
            )
        }

    def fact_refs(self) -> dict[str, list[str]]:
        """Every enola id the graph or a revision record names -> ``[repo, kind, name, file]``.

        The file is relative to the repository, as the records hold it. Built
        on first use and kept for the snapshot's lifetime.
        """
        refs = self._fact_refs
        if refs is None:
            from cognee.tasks.code_graph.extract_code_graph import _repository_file

            refs = {}
            for enola_id, node_id in self.by_enola_id.items():
                node = self.nodes[node_id]
                repo, name = str(node.get("repo") or ""), str(node.get("name") or "")
                kind = str(node.get("kind") or _KIND_BY_TYPE[node["type"]])
                refs[enola_id] = [
                    repo,
                    kind,
                    name,
                    _repository_file(node_id, repo, kind, name, self.file_of(node)),
                ]
            refs.update(self.history.refs())
            self._fact_refs = refs
        return refs

    def _index_declarations(self) -> dict[str, str]:
        """Storage and association node ids -> the CodeSymbol each was derived from.

        A framework extractor names such a view after its declaration (an ORM
        model, a relation method) and places it in the same file. A view whose
        name, repo and file match no single symbol maps to nothing.
        """
        declarations = {}
        for node_type in _DECLARATION_VIEW_TYPES:
            for view_id in self.by_type.get(node_type, ()):
                view = self.nodes[view_id]
                file_path = self.file_of(view)
                symbols = [
                    node_id
                    for node_id in self.by_name.get(str(view.get("name", "")), ())
                    if self.nodes[node_id].get("type") == "CodeSymbol"
                    and self.nodes[node_id].get("repo") == view.get("repo")
                    and self.file_of(self.nodes[node_id]) == file_path
                ]
                if file_path and len(symbols) == 1:
                    declarations[view_id] = symbols[0]
        return declarations

    def _index_property(self, node_id: str, name: str, value: Any) -> None:
        self.by_property[name][_scalar_text(value)].add(node_id)
        if isinstance(value, Mapping):
            for child_name, child_value in value.items():
                self._index_property(node_id, f"{name}.{child_name}", child_value)

    def _index_flows(self, flow_edges: set[tuple[str, str, str]]) -> None:
        """Resolve each flow's entry, stages and routes to fact nodes, both ways.

        ``flow_members`` maps a flow to the node ids of its entry, stages and
        routes (None where a ref names no node), aligned with the refs in its
        properties; ``flows_by_node`` maps a node to the (flow id, role) pairs
        it takes part in.
        """
        edge_targets: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
        for source_id, relationship, target_id in sorted(flow_edges):
            edge_targets[source_id][relationship].append(target_id)
        self.flow_by_enola_id: dict[str, str] = {}
        self.flow_members: dict[str, dict[str, Any]] = {}
        self.flows_by_node: dict[str, list[tuple[str, str]]] = defaultdict(list)
        self.flow_order = sorted(self.flows, key=self.flow_rank_key)
        for flow_id in self.flow_order:
            flow = self.flows[flow_id]
            enola_id = flow.get("enola_id")
            if isinstance(enola_id, str) and enola_id:
                self.flow_by_enola_id.setdefault(enola_id, flow_id)
            properties = self.properties_of(flow)
            targets = edge_targets.get(flow_id, {})
            entry = self._flow_ref_node(properties.get("entry"), targets.get("flow_entry", ()))
            stages = [
                self._flow_ref_node(stage, targets.get("flow_stage", ()))
                for stage in _mappings(properties.get("stages"))
            ]
            routes = [
                self._flow_ref_node(route, targets.get("flow_route", ()))
                for route in _mappings(properties.get("routes"))
            ]
            self.flow_members[flow_id] = {"entry": entry, "stages": stages, "routes": routes}
            for role, node_ids in (("entry", [entry]), ("stage", stages), ("route", routes)):
                for node_id in dict.fromkeys(node_ids):
                    if node_id is not None:
                        self.flows_by_node[node_id].append((flow_id, role))

    def _flow_ref_node(self, ref: Any, edge_targets: Iterable[str]) -> str | None:
        """The fact node an Enola ref names: by its fact id, else by the flow's edge."""
        if not isinstance(ref, Mapping):
            return None
        enola_id = ref.get("id")
        if isinstance(enola_id, str) and enola_id in self.by_enola_id:
            return self.by_enola_id[enola_id]
        # A node keeps only the first of the enola ids that collapse onto it;
        # the flow's own edges were resolved through every id at ingestion.
        for node_id in edge_targets:
            if self.nodes[node_id].get("name") == ref.get("name"):
                return node_id
        return None

    @staticmethod
    def file_of(node: Mapping[str, Any]) -> str:
        return str(node.get("file_path") or node.get("file") or "")

    @staticmethod
    def properties_of(node: Mapping[str, Any]) -> dict[str, Any]:
        properties = node.get("fact_properties")
        return properties if isinstance(properties, dict) else {}

    @classmethod
    def doc_of(cls, node: Mapping[str, Any]) -> str | None:
        """A fact's docstring: its ``doc`` field, else the ``doc`` prop older loads kept.

        Read by ingestion's rule: an insight has none (its explainer prose is
        its description), and blank text is no doc.
        """
        if node.get("type") == "CodeInsight":
            return None
        for value in (node.get("doc"), cls.properties_of(node).get("doc")):
            if isinstance(value, str) and value.strip():
                return value
        return None

    def entity(self, key: str) -> dict[str, Any]:
        """A fact node or a flow node, by cognee id."""
        return self.nodes[key] if key in self.nodes else self.flows[key]

    def is_test(self, key: str) -> bool:
        if key in self.nodes:
            return key in self.test_nodes
        return _is_test_path(self.file_of(self.flows[key]))

    def node_sort_key(self, node_id: str) -> tuple[str, ...]:
        node = self.nodes[node_id]
        return (
            str(node.get("repo", "")),
            str(node.get("type", "")),
            str(node.get("name", "")).casefold(),
            self.file_of(node),
            str(node.get("line", "")),
            node_id,
        )

    def entity_sort_key(self, key: str) -> tuple[str, ...]:
        """node_sort_key for facts and flows alike."""
        if key in self.nodes:
            return self.node_sort_key(key)
        flow = self.flows[key]
        return (
            str(flow.get("repo", "")),
            _FLOW_TYPE,
            str(flow.get("name", "")).casefold(),
            self.file_of(flow),
            str(flow.get("line", "")),
            key,
        )

    def flow_rank_key(self, flow_id: str) -> tuple[Any, ...]:
        """Enola's ranking: rank, then name (repo and id keep ties stable)."""
        flow = self.flows[flow_id]
        rank = _int_or_none(self.properties_of(flow).get("rank"))
        return (
            math.inf if rank is None else rank,
            str(flow.get("name") or "").casefold(),
            str(flow.get("repo") or ""),
            flow_id,
        )

    def edge_sort_key(self, edge: Mapping[str, Any]) -> tuple[str, ...]:
        return (
            str(edge["type"]),
            self.node_sort_key(str(edge["source_id"])),
            self.node_sort_key(str(edge["target_id"])),
        )

    def edge_payload(self, edge: Mapping[str, Any]) -> dict[str, Any]:
        source = self.nodes[str(edge["source_id"])]
        target = self.nodes[str(edge["target_id"])]
        result = {
            "source_id": str(edge["source_id"]),
            "source": source.get("name"),
            "target_id": str(edge["target_id"]),
            "target": target.get("name"),
            "type": edge["type"],
        }
        public_properties = {
            key: value
            for key, value in (edge.get("properties") or {}).items()
            if key not in _INTERNAL_EDGE_PROPERTIES
        }
        if public_properties:
            result["properties"] = _normalize_value(public_properties)
        return result

    def fact(
        self,
        node_id: str,
        *,
        depth: int | None = None,
        include_relations: bool = True,
    ) -> dict[str, Any]:
        node = self.nodes[node_id]
        result = {
            "id": node_id,
            "kind": _KIND_BY_TYPE[str(node["type"])],
            "type": node["type"],
            "name": node.get("name"),
        }
        aliases = {
            "file": self.file_of(node),
            "line": node.get("line"),
            "end_line": node.get("end_line"),
            "repo": node.get("repo"),
            "path": node.get("path"),
            "description": node.get("description"),
            "symbol_kind": node.get("symbol_kind"),
            "enola_id": node.get("enola_id"),
        }
        result.update({key: value for key, value in aliases.items() if value not in (None, "")})
        doc = self.doc_of(node)
        if doc:
            result["doc"] = doc
        properties = self.properties_of(node)
        if properties:
            # Results are caller-owned. Returning a nested mapping from the
            # cached snapshot would let one response corrupt later queries.
            result["properties"] = _normalize_value(properties)
        if include_relations:
            relations = []
            for edge in self.forward.get(node_id, []):
                target_id = edge["target_id"]
                relations.append(
                    {
                        "type": edge["type"],
                        "target_id": target_id,
                        "target": self.nodes[target_id].get("name"),
                    }
                )
            if relations:
                result["relations"] = relations
        if depth is not None:
            result["depth"] = depth
        return result

    def adjacent(
        self, node_id: str, direction: str, relation_types: set[str] | None
    ) -> list[tuple[str, dict[str, Any]]]:
        adjacent = []
        if direction in {"forward", "both"}:
            adjacent.extend((edge["target_id"], edge) for edge in self.forward.get(node_id, []))
        if direction in {"reverse", "both"}:
            adjacent.extend((edge["source_id"], edge) for edge in self.reverse.get(node_id, []))
        if relation_types is not None:
            adjacent = [item for item in adjacent if item[1]["type"] in relation_types]
        adjacent.sort(key=lambda item: (self.node_sort_key(item[0]), self.edge_sort_key(item[1])))
        return adjacent

    def resolve(
        self,
        *,
        name: str | None = None,
        node_id: str | None = None,
        repo: str | None = None,
        role: str = "node",
    ) -> str:
        if node_id:
            normalized_id = str(node_id)
            if normalized_id not in self.nodes and normalized_id in self.by_enola_id:
                # An enola fact id (from facts.jsonl or enola's own tools).
                normalized_id = self.by_enola_id[normalized_id]
            if normalized_id not in self.nodes:
                raise CodeSeedNotFoundError(
                    f"CODE could not resolve {role} id {normalized_id!r}.", param="id"
                )
            if repo and self.nodes[normalized_id].get("repo") != repo:
                raise CodeSeedNotFoundError(
                    f"CODE {role} id {normalized_id!r} is not in repo {repo!r}.", param="id"
                )
            return normalized_id

        term = str(name or "").strip()
        if not term:
            raise CodeSearchValidationError(
                f"CODE {role} requires a non-empty name or id.", param="name"
            )
        best = self.name_matches(term, repo=repo)
        if not best:
            raise CodeSeedNotFoundError(
                f"CODE could not resolve {role} name {term!r}.", param="name"
            )
        if len(best) > 1:
            # One declaration seen twice (a class or method symbol plus the
            # storage or association view a framework extractor names after
            # it) is one candidate: the symbol.
            matched = set(best)
            rivals = [item for item in best if self.declaration_of.get(item) not in matched]
            if len(rivals) == 1:
                return rivals[0]
            choices = ", ".join(
                f"{self.nodes[item].get('name')} [{self.nodes[item].get('type')}, "
                f"repo={self.nodes[item].get('repo') or '-'}, id={item}]"
                for item in best[:10]
            )
            raise CodeSeedNotFoundError(
                f"CODE {role} name {term!r} is ambiguous; use an exact id or repo. "
                f"Candidates: {choices}",
                code="ambiguous",
                param="name",
            )
        return best[0]

    def name_matches(self, term: str, *, repo: str | None = None) -> list[str]:
        """The nodes whose name matches term best: exact, else short name, else substring."""
        lowered = term.strip().casefold()
        ranked: list[tuple[int, str]] = []
        for candidate_id, node in self.nodes.items():
            candidate_name = str(node.get("name") or "")
            if repo and node.get("repo") != repo:
                continue
            tier = _match_tier(candidate_name, lowered)
            if tier >= 0:
                ranked.append((tier, candidate_id))
        if not ranked:
            return []
        best_tier = max(tier for tier, _ in ranked)
        return sorted(
            (candidate_id for tier, candidate_id in ranked if tier == best_tier),
            key=self.node_sort_key,
        )

    def text_index(self) -> _CodeTextIndex:
        """The search index, built on first use and kept for the snapshot's lifetime."""
        index = self._text_index
        if index is None:
            with self._text_index_lock:
                index = self._text_index
                if index is None:
                    index = self._text_index = self._build_text_index()
        return index

    def _build_text_index(self) -> _CodeTextIndex:
        keys = sorted(self.nodes, key=self.node_sort_key)
        keys.extend(sorted(self.flows, key=self.entity_sort_key))
        documents = []
        name_forms: dict[str, set[str]] = defaultdict(set)
        for key in keys:
            entity = self.entity(key)
            name = str(entity.get("name") or "")
            fields = {"name": name, "doc": self.doc_of(entity), "file": self.file_of(entity)}
            if key in self.flows:
                fields["summary"] = self.flow_summary_text(key)
            documents.append((key, fields))
            if name:
                name_forms[name.casefold()].add(key)
                for form in _short_names(name):
                    name_forms[form].add(key)
        return _CodeTextIndex(
            bm25=CodeSearchIndex(documents),
            name_forms={form: tuple(sorted(found)) for form, found in name_forms.items()},
        )

    def calls_reach(self, node_id: str) -> tuple[dict[str, int], bool]:
        """Callers of node_id, transitively: node id -> calls hops, and whether the cap cut it.

        A reverse walk over ``calls`` edges, bounded like Enola's own flow walk
        (eight hops, 5000 symbols). It reads the adjacency lists directly.
        """
        distances = {node_id: 0}
        queue = deque([node_id])
        while queue:
            current = queue.popleft()
            depth = distances[current]
            if depth >= _FLOW_WALK_MAX_DEPTH:
                continue
            for edge in self.reverse.get(current, ()):
                if edge["type"] != "calls" or edge["source_id"] in distances:
                    continue
                if len(distances) >= _FLOW_WALK_MAX_VISITED:
                    return distances, True
                distances[edge["source_id"]] = depth + 1
                queue.append(edge["source_id"])
        return distances, False

    def flow_summary_text(self, flow_id: str) -> str | None:
        flow = self.flows[flow_id]
        summary = self.properties_of(flow).get("summary") or flow.get("description")
        return summary if isinstance(summary, str) else None

    def flow_ref(self, ref: Any, node_id: str | None) -> dict[str, Any]:
        """An Enola ref (entry, stage, route) with the cognee node it resolves to.

        ``node_id`` is None when no fact node carries the ref's id or name. The
        ref's own file, line and doc come first; the node fills what it lacks.
        """
        ref = ref if isinstance(ref, Mapping) else {}
        node = self.nodes.get(node_id) if node_id else None
        result: dict[str, Any] = {
            "name": ref.get("name") or (node.get("name") if node else None),
            "enola_id": ref.get("id"),
            "node_id": node_id,
        }
        optional = {
            "file": ref.get("file") or (self.file_of(node) if node else None),
            "line": ref.get("line") if ref.get("line") is not None else (node or {}).get("line"),
            "doc": ref.get("doc") or (self.doc_of(node) if node else None),
            "method": ref.get("method"),
        }
        result.update({key: value for key, value in optional.items() if value not in (None, "")})
        return result

    def flow_summary(self, flow_id: str) -> dict[str, Any]:
        """One flow as a list item: identity, ranking, entry, routes, summary, metrics."""
        flow = self.flows[flow_id]
        properties = self.properties_of(flow)
        members = self.flow_members[flow_id]
        result: dict[str, Any] = {
            "id": flow_id,
            "enola_id": flow.get("enola_id"),
            "name": flow.get("name"),
            "rank": properties.get("rank"),
            "repo": flow.get("repo"),
            "mechanism": properties.get("mechanism"),
        }
        if properties.get("side") is True:
            result["side"] = True
        result["entry"] = self.flow_ref(properties.get("entry"), members["entry"])
        routes = [
            self.flow_ref(route, node_id)
            for route, node_id in zip(_mappings(properties.get("routes")), members["routes"])
        ]
        if routes:
            result["routes"] = routes
        result["summary"] = self.flow_summary_text(flow_id)
        metrics = properties.get("metrics")
        result["metrics"] = _normalize_value(metrics) if isinstance(metrics, Mapping) else {}
        return result

    def flow_detail(self, flow_id: str) -> dict[str, Any]:
        """flow_summary plus the stages, modules and the flows it overlaps."""
        result = self.flow_summary(flow_id)
        properties = self.properties_of(self.flows[flow_id])
        stages = []
        for stage, node_id in zip(
            _mappings(properties.get("stages")), self.flow_members[flow_id]["stages"]
        ):
            item = self.flow_ref(stage, node_id)
            for key in ("order", "depth", "parent", "reach"):
                if stage.get(key) is not None:
                    item[key] = stage[key]
            stages.append(item)
        result["stages"] = stages
        result["modules"] = _normalize_value(_mappings(properties.get("modules")))
        for key in ("same_reach_as", "nested_in"):
            if properties.get(key):
                result[key] = _normalize_value(properties[key])
        return result

    def flows_reaching(
        self, node_id: str, reached: Mapping[str, int]
    ) -> dict[str, tuple[str, int]]:
        """Flow id -> (via, distance) for every flow that goes through node_id.

        ``reached`` is calls_reach(node_id). A flow goes through the node when
        its entry is the node or calls down to it (via "entry", "stage" when
        Enola listed the node as a stage, else "reach"; distance in calls
        hops); a stage or route the walk missed still counts, at the stage's
        depth or 0.
        """
        found: dict[str, tuple[str, int]] = {}
        for flow_id in self.flow_order:
            members = self.flow_members[flow_id]
            entry = members["entry"]
            if entry is not None and entry in reached:
                if entry == node_id:
                    via = "entry"
                elif node_id in members["stages"]:
                    via = "stage"
                else:
                    via = "reach"
                found[flow_id] = (via, reached[entry])
            elif node_id in members["stages"]:
                stages = _mappings(self.properties_of(self.flows[flow_id]).get("stages"))
                position = members["stages"].index(node_id)
                depth = (
                    _int_or_none(stages[position].get("depth")) if position < len(stages) else None
                )
                found[flow_id] = ("stage", depth or 1)
            elif node_id in members["routes"]:
                found[flow_id] = ("route", 0)
        return found


@dataclass(frozen=True)
class _CodeGraphSnapshotCacheKey:
    """Non-secret identity for one dataset-scoped graph snapshot."""

    format_version: int
    dataset_id: str
    database_fingerprint: str


@dataclass
class _CodeGraphSnapshotCacheEntry:
    snapshot: _CodeGraphSnapshot
    expires_at: float


class _CodeGraphSnapshotCache:
    """Bounded, concurrency-safe cache of parsed code-graph indexes.

    Loads are single-flight per key and generation. Invalidation advances the
    generation before dropping an entry, so a graph read which overlaps a write
    cannot republish (or return) its stale snapshot after that write completes.
    """

    def __init__(
        self,
        *,
        max_entries: int,
        ttl_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_entries < 1:
            raise ValueError("CODE graph cache max_entries must be at least 1.")
        if ttl_seconds <= 0:
            raise ValueError("CODE graph cache ttl_seconds must be positive.")
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self._clock = clock
        self._entries: OrderedDict[_CodeGraphSnapshotCacheKey, _CodeGraphSnapshotCacheEntry] = (
            OrderedDict()
        )
        self._epochs: dict[_CodeGraphSnapshotCacheKey, int] = {}
        self._inflight: dict[
            tuple[_CodeGraphSnapshotCacheKey, int],
            asyncio.Task[tuple[_CodeGraphSnapshot, int]],
        ] = {}
        self._waiters: dict[tuple[_CodeGraphSnapshotCacheKey, int], int] = defaultdict(int)
        self._lock = RLock()

    async def get_or_load(
        self,
        key: _CodeGraphSnapshotCacheKey,
        loader: Callable[[], Awaitable[_CodeGraphSnapshot]],
    ) -> _CodeGraphSnapshot:
        while True:
            with self._lock:
                entry = self._entries.get(key)
                if entry is not None and entry.expires_at > self._clock():
                    self._entries.move_to_end(key)
                    return entry.snapshot
                if entry is not None:
                    self._entries.pop(key, None)

                epoch = self._epochs.setdefault(key, 0)
                flight_key = (key, epoch)
                task = self._inflight.get(flight_key)
                if task is None:
                    task = asyncio.create_task(self._load_and_store(key, epoch, loader))
                    self._inflight[flight_key] = task
                self._waiters[flight_key] += 1

            try:
                snapshot, loaded_epoch = await asyncio.shield(task)
            except asyncio.CancelledError:
                self._remove_waiter(flight_key)
                raise
            except BaseException:
                with self._lock:
                    still_current = self._epochs.get(key, 0) == epoch
                self._remove_waiter(flight_key)
                if not still_current:
                    continue
                raise

            with self._lock:
                still_current = self._epochs.get(key, 0) == loaded_epoch
            self._remove_waiter(flight_key)
            if still_current:
                return snapshot

    async def _load_and_store(
        self,
        key: _CodeGraphSnapshotCacheKey,
        epoch: int,
        loader: Callable[[], Awaitable[_CodeGraphSnapshot]],
    ) -> tuple[_CodeGraphSnapshot, int]:
        flight_key = (key, epoch)
        try:
            snapshot = await loader()
        except BaseException:
            with self._lock:
                self._inflight.pop(flight_key, None)
                self._prune_epoch_if_idle(key)
            raise

        with self._lock:
            self._inflight.pop(flight_key, None)
            if self._epochs.get(key, 0) == epoch:
                self._entries[key] = _CodeGraphSnapshotCacheEntry(
                    snapshot=snapshot,
                    expires_at=self._clock() + self.ttl_seconds,
                )
                self._entries.move_to_end(key)
                self._evict_lru_entries()
            self._prune_epoch_if_idle(key)
        return snapshot, epoch

    def invalidate(self, key: _CodeGraphSnapshotCacheKey) -> None:
        with self._lock:
            self._entries.pop(key, None)
            self._epochs[key] = self._epochs.get(key, 0) + 1
            self._prune_epoch_if_idle(key)

    def clear(self) -> None:
        """Invalidate all entries without cancelling in-progress graph reads."""
        with self._lock:
            keys = set(self._entries) | set(self._epochs)
            keys.update(key for key, _epoch in self._inflight)
            keys.update(key for key, _epoch in self._waiters)
            self._entries.clear()
            for key in keys:
                self._epochs[key] = self._epochs.get(key, 0) + 1
            for key in keys:
                self._prune_epoch_if_idle(key)

    def contains(self, key: _CodeGraphSnapshotCacheKey) -> bool:
        with self._lock:
            entry = self._entries.get(key)
            return entry is not None and entry.expires_at > self._clock()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def _remove_waiter(self, flight_key: tuple[_CodeGraphSnapshotCacheKey, int]) -> None:
        key, _epoch = flight_key
        with self._lock:
            remaining = self._waiters.get(flight_key, 0) - 1
            if remaining > 0:
                self._waiters[flight_key] = remaining
            else:
                self._waiters.pop(flight_key, None)
            self._prune_epoch_if_idle(key)

    def _evict_lru_entries(self) -> None:
        while len(self._entries) > self.max_entries:
            evicted_key, _entry = self._entries.popitem(last=False)
            self._prune_epoch_if_idle(evicted_key)

    def _prune_epoch_if_idle(self, key: _CodeGraphSnapshotCacheKey) -> None:
        if key in self._entries:
            return
        if any(inflight_key == key for inflight_key, _epoch in self._inflight):
            return
        if any(waiter_key == key for waiter_key, _epoch in self._waiters):
            return
        self._epochs.pop(key, None)


def _positive_float_env(name: str, default: float) -> float:
    try:
        value = float(os.getenv(name, str(default)))
    except ValueError:
        return default
    return value if math.isfinite(value) and value > 0 else default


def _positive_int_env(name: str, default: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError:
        return default
    return value if value > 0 else default


def _code_graph_snapshot_cache_key(
    *,
    dataset_id: Any = _MISSING,
    graph_config: Mapping[str, Any] | None = None,
) -> _CodeGraphSnapshotCacheKey:
    """Build a stable key without retaining database credentials in memory."""
    if dataset_id is _MISSING:
        dataset_id = current_dataset_id.get()
    config = dict(get_graph_context_config() if graph_config is None else graph_config)
    database_identity = {
        field: _normalize_value(config.get(field)) for field in _GRAPH_IDENTITY_FIELDS
    }
    fingerprint = hashlib.sha256(_json_key(database_identity).encode("utf-8")).hexdigest()
    return _CodeGraphSnapshotCacheKey(
        format_version=_CODE_GRAPH_SNAPSHOT_FORMAT_VERSION,
        dataset_id=str(dataset_id or ""),
        database_fingerprint=fingerprint,
    )


_CODE_GRAPH_SNAPSHOT_CACHE = _CodeGraphSnapshotCache(
    max_entries=_positive_int_env(
        "CODE_GRAPH_CACHE_MAX_ENTRIES", _DEFAULT_CODE_GRAPH_CACHE_MAX_ENTRIES
    ),
    ttl_seconds=_positive_float_env(
        "CODE_GRAPH_CACHE_TTL_SECONDS", _DEFAULT_CODE_GRAPH_CACHE_TTL_SECONDS
    ),
)


def invalidate_code_graph_snapshot_cache(
    *,
    all_entries: bool = False,
    dataset_id: Any = _MISSING,
    graph_config: Mapping[str, Any] | None = None,
) -> None:
    """Invalidate parsed CODE indexes after graph mutations.

    The default invalidates only the current dataset/database identity. Use
    ``all_entries=True`` for administrative teardown and tests.
    """
    if all_entries:
        _CODE_GRAPH_SNAPSHOT_CACHE.clear()
        return
    _CODE_GRAPH_SNAPSHOT_CACHE.invalidate(
        _code_graph_snapshot_cache_key(dataset_id=dataset_id, graph_config=graph_config)
    )


def _short_names(name: str) -> set[str]:
    lowered = name.casefold()
    forms = set()
    if "." in lowered:
        forms.add(lowered.rsplit(".", 1)[1])
    basename = lowered.rsplit("/", 1)[-1]
    if basename != lowered:
        forms.add(basename)
    if "." in basename:
        stem, extension = basename.rsplit(".", 1)
        if extension in _CODE_EXTENSIONS:
            forms.add(stem)
    return forms


def _match_tier(name: str, lowered_term: str) -> int:
    lowered_name = name.casefold()
    # Every tier below needs the term inside the name (each short-name form
    # is a part of it); most names fail here, before _short_names runs.
    if lowered_term not in lowered_name:
        return -1
    if lowered_name == lowered_term:
        return 3
    if lowered_term in _short_names(name):
        return 2
    if lowered_name.endswith(lowered_term) and len(lowered_name) > len(lowered_term):
        boundary = lowered_name[-len(lowered_term) - 1]
        if boundary in {".", "/"}:
            return 2
    if lowered_term in lowered_name:
        return 1
    return -1


# The fields of a stamp that the locate operation reads, all optional text.
_STAMP_TEXT_FIELDS = (
    "body_hash",
    "decl_hash",
    "inner_hash",
    "name",
    "symbol_kind",
    "kind",
    "repo",
    "file",
)


def _symbol_order(symbol: Mapping[str, Any]) -> tuple:
    return (symbol["repo"], symbol["file"], symbol["line"], symbol["name"], symbol["kind"])


def _symbol_declarations(graph: _CodeGraphSnapshot, node_id: str) -> list[dict[str, Any]]:
    """The declarations a CodeSymbol node stands for, each as the stamp locate returns.

    One, the node's own, unless several facts shared its enola id
    (``CodeSymbol.declarations``). A declaration without a file, a
    ``symbol_kind`` or a line is left out: nothing locates it.
    """
    node = graph.nodes[node_id]
    file_path = graph.file_of(node)
    enola_id = node.get("enola_id")
    listed = _normalize_value(node.get("declarations"))
    records = list(listed.values()) if isinstance(listed, dict) and listed else [node]
    symbols = []
    for record in records:
        kind = record.get("symbol_kind")
        line = _int_or_none(record.get("line"))
        if not file_path or not isinstance(kind, str) or not kind or line is None or line < 1:
            continue
        hashes = {
            key: record.get(key) if isinstance(record.get(key), str) and record.get(key) else None
            for key in ("body_hash", "inner_hash", "decl_hash")
        }
        symbols.append(
            {
                "id": enola_id if isinstance(enola_id, str) and enola_id else None,
                "repo": str(node.get("repo") or ""),
                "file": file_path,
                "name": str(node.get("name") or ""),
                "kind": kind,
                "symbol_kind": kind,
                "line": line,
                "end_line": _int_or_none(record.get("end_line")),
                **hashes,
            }
        )
    return symbols


def _stored_paths(stored: Iterable[str], file_path: str) -> list[str]:
    """The stored paths a caller's path names.

    The path itself, or, for an absolute path, the stored paths it ends with:
    among several, the longest.
    """
    matches = [
        one
        for one in stored
        if file_path == one or (_ABSOLUTE_PATH.match(file_path) and file_path.endswith("/" + one))
    ]
    longest = max(map(len, matches), default=0)
    return [one for one in matches if len(one) == longest]


def _line_runs(lines: Iterable[int]) -> list[tuple[int, int]]:
    """Ascending line numbers as ``(start, end)`` runs of consecutive lines."""
    runs: list[tuple[int, int]] = []
    for line in lines:
        if runs and line == runs[-1][1] + 1:
            runs[-1] = (runs[-1][0], line)
        else:
            runs.append((line, line))
    return runs


def _innermost_at(spans: list[tuple], line: int) -> list[tuple]:
    """The spans holding a line that hold no other span holding it (locate's rule)."""
    holding = [span for span in spans if span[0] <= line <= span[1]]
    return [
        span
        for span in holding
        if not any(
            span[0] <= other[0] and other[1] <= span[1] and other[:2] != span[:2]
            for other in holding
        )
    ]


def _reverse_depths(
    graph: _CodeGraphSnapshot,
    seeds: Iterable[str],
    *,
    max_depth: int,
    relation_types: frozenset[str] | None = None,
    ambiguous: bool = False,
) -> dict[str, int]:
    """Every node that reaches the seeds, with its hop count; the seeds are at 0.

    ``relation_types`` None follows every relation except ``evidences``: an
    insight citing a symbol is a finding about it, not code that depends on it
    (enola's own impact walk has no insight nodes). ``ambiguous`` also follows
    the references enola could not tie to one of several same-named facts
    (``_CodeGraphSnapshot.ambiguous_reverse``), of the same relations.
    """

    def followed(relation: str) -> bool:
        if relation_types is None:
            return relation != "evidences"
        return relation in relation_types

    depths = {node_id: 0 for node_id in seeds}
    queue = deque(depths)
    while queue:
        node_id = queue.popleft()
        depth = depths[node_id]
        if depth >= max_depth:
            continue
        sources = [
            edge["source_id"] for edge in graph.reverse.get(node_id, ()) if followed(edge["type"])
        ]
        if ambiguous:
            sources.extend(
                source_id
                for source_id, relation in graph.ambiguous_reverse.get(node_id, ())
                if followed(relation)
            )
        for source_id in sources:
            if source_id not in depths:
                depths[source_id] = depth + 1
                queue.append(source_id)
    return depths


def _dependent_depths(
    graph: _CodeGraphSnapshot,
    seeds: Iterable[str],
    *,
    max_depth: int,
    relation_types: frozenset[str] | None = None,
) -> tuple[dict[str, int], set[str]]:
    """What reaches the seeds, and which of it only through an ambiguous reference.

    A reference whose target name several facts carry is stored for each of
    them: it is a real dependent of one, and which one is not known. Hiding it
    would lose a dependent and counting it unmarked would state a guess, so it
    is counted and named: the second value holds the nodes no path of resolved
    relations reaches. A node both walks reach keeps the depth of the resolved
    path.
    """
    seeds = list(seeds)
    certain = _reverse_depths(graph, seeds, max_depth=max_depth, relation_types=relation_types)
    if not graph.ambiguous_reverse:
        return certain, set()
    every = _reverse_depths(
        graph, seeds, max_depth=max_depth, relation_types=relation_types, ambiguous=True
    )
    return {**every, **certain}, set(every) - set(certain)


def _proposal_id(candidate: Mapping[str, Any]) -> str:
    """A short stable id of a mined candidate: enola's ``identity``, hashed."""
    identity = str(candidate.get("identity") or candidate.get("yaml") or "")
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()[:10]


def _proposal_rule_name(candidate: Mapping[str, Any]) -> str:
    """The file name of a candidate's rule: its first rule id, made path-safe."""
    fallback = "mined-" + _proposal_id(candidate)
    found = re.search(
        r'^\s*-\s*id:\s*"?([^"\n]+)"?\s*$', str(candidate.get("yaml") or ""), re.MULTILINE
    )
    name = found.group(1) if found else fallback
    return re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-.") or fallback


def _short_symbol_name(name: Any) -> str:
    return str(name or "").rsplit("/", 1)[-1].rsplit(".", 1)[-1].casefold()


def _related_lessons(
    candidate: Mapping[str, Any], lessons: list[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """The lessons that mention a file or a symbol of the candidate's evidence.

    A candidate is about its ``exceptions`` and ``witnesses``: their files,
    and their symbols' short names of four characters or more. A lesson
    relates when one of its ``files`` is one of those files (or one path ends
    with the other), or when one of its ``symbols`` has one of those short
    names, or its ``body`` holds one as a whole word.
    """
    files, names = set(), set()
    for field in ("exceptions", "witnesses"):
        for item in _mappings(candidate.get(field)):
            if item.get("file"):
                files.add(str(item["file"]).casefold())
            short = _short_symbol_name(item.get("name"))
            if len(short) >= 4:
                names.add(short)
    related = []
    for lesson in lessons:
        lesson_files = {str(path).casefold() for path in lesson.get("files") or []}
        lesson_names = {
            _short_symbol_name(symbol.get("name")) for symbol in _mappings(lesson.get("symbols"))
        }
        body = str(lesson.get("body") or "").casefold()
        same_file = any(
            one == other or one.endswith("/" + other) or other.endswith("/" + one)
            for one in files
            for other in lesson_files
        )
        same_name = bool(names & lesson_names) or any(
            re.search(r"(?<![a-z0-9_])" + re.escape(name) + r"(?![a-z0-9_])", body)
            for name in names
        )
        if same_file or same_name:
            related.append(_normalize_value(dict(lesson)))
    return related


# The id a stamp without one is sent to enola with when the graph holds no
# symbol at its repo, file and name: an id no fact has, so enola looks for the
# symbol by its name and body alone.
_NO_ENOLA_ID = "0" * 32

# The fields of a caller's stamp that enola's stamp has.
_ENOLA_STAMP_FIELDS = (
    "body_hash",
    "decl_hash",
    "inner_hash",
    "name",
    "repo",
    "cited_hash",
    "cited_lines",
)


def _enola_stamp(stamp: Mapping[str, Any], enola_id: str):
    """A caller's stamp as enola is given it: enola's own fields, under ``enola_id``."""
    from pydantic import ValidationError

    from cognee.tasks.code_graph.analysis import LocateStamp

    fields = {field: stamp[field] for field in _ENOLA_STAMP_FIELDS if stamp.get(field)}
    symbol_kind = stamp.get("symbol_kind") or stamp.get("kind")
    if symbol_kind:
        fields["symbol_kind"] = symbol_kind
    try:
        return LocateStamp(id=enola_id, **fields)
    except ValidationError as error:
        issue = error.errors()[0]
        raise CodeSearchValidationError(
            f"A CODE symbol's {'.'.join(map(str, issue['loc']))} {issue['msg'].lower()}.",
            param="symbols",
        ) from error


def _located_symbol(symbol: Mapping[str, Any]) -> dict[str, Any]:
    """A symbol of enola's ``locate`` answer as the stamp cognee's ``locate`` returns.

    The same fields in cognee's order, ``kind`` beside ``symbol_kind`` and a
    hash enola gives none of as None. ``file`` is the fact's, which is what the
    graph stores (a cluster's snapshot writes it under the repository's label).
    """
    kind = symbol.get("symbol_kind")
    return {
        "id": symbol.get("id"),
        "repo": str(symbol.get("repo") or ""),
        "file": str(symbol.get("file") or ""),
        "name": str(symbol.get("name") or ""),
        "kind": kind,
        "symbol_kind": kind,
        "line": symbol.get("line"),
        "end_line": symbol.get("end_line"),
        "body_hash": symbol.get("body_hash"),
        "inner_hash": symbol.get("inner_hash"),
        "decl_hash": symbol.get("decl_hash"),
    }


class CodeRetriever(BaseRetriever):
    """Run one exact code-graph operation without model inference."""

    supports_session_turn_preparation = False

    def __init__(
        self,
        config: Mapping[str, Any] | None = None,
        retriever_specific_config: Mapping[str, Any] | None = None,
        **operation_config: Any,
    ):
        combined = dict(retriever_specific_config or {})
        combined.update(dict(config or {}))
        combined.update(operation_config)
        operation = str(combined.get("operation") or "explore").lower()
        if operation not in _OPERATIONS:
            raise CodeSearchValidationError(
                f"Unsupported CODE operation {operation!r}; expected one of "
                f"{', '.join(sorted(_OPERATIONS))}.",
                code="unknown_operation",
                param="operation",
            )
        self.operation = operation
        self.config = combined
        self.diagram_format = self._diagram_format(combined.get("diagram"), operation)
        self.diagram_view = self._diagram_view(combined.get("view"))

    @staticmethod
    def _diagram_format(value: Any, operation: str) -> str | None:
        """Which diagram to attach to the result, if any.

        ``diagram`` may be a format name ("mermaid", "dot"), True (Mermaid) or
        False/None (none). The architecture overview draws itself by default,
        since a picture is the point of it; every other operation is opt-in.
        Operations whose result has no graph (search, ask, flows, hubs,
        capabilities) reject a diagram request. ``test_plan`` and ``review``
        draw a view of their answer (see ``_diagram_view``).
        """
        if value is None:
            return "mermaid" if operation == "architecture" else None
        if value is False:
            return None
        if value is True:
            diagram_format = "mermaid"
        elif isinstance(value, str) and value.strip().lower() in DIAGRAM_FORMATS:
            diagram_format = value.strip().lower()
        else:
            raise CodeSearchValidationError(
                f"Unsupported CODE diagram {value!r}; expected one of "
                f"{', '.join(DIAGRAM_FORMATS)}, or a boolean.",
                param="diagram",
            )
        if operation in _UNDRAWABLE_OPERATIONS:
            raise CodeSearchValidationError(
                f"CODE {operation} results carry no graph to draw; drop diagram, or use "
                "subgraph or neighbors for a picture.",
                param="diagram",
            )
        return diagram_format

    def _diagram_view(self, value: Any) -> str | None:
        """Which of an operation's diagrams ``view`` asks for; None is its default.

        ``test_plan`` draws the ``change``; ``review`` the ``change`` when one
        is passed and the declared ``rules`` otherwise, or whichever ``view``
        names. ``view`` chooses a diagram, so it needs ``diagram``, and an
        operation that draws its facts has no views.
        """
        if value is None:
            return None
        views = _DIAGRAM_VIEWS.get(self.operation, ())
        if not isinstance(value, str) or value.strip().lower() not in views:
            raise CodeSearchValidationError(
                f"Unsupported CODE view {value!r} for {self.operation}; "
                + (
                    f"expected one of {', '.join(views)}."
                    if views
                    else f"only {', '.join(sorted(_DIAGRAM_VIEWS))} have diagram views "
                    f"({', '.join(DIAGRAM_VIEWS)})."
                ),
                param="view",
            )
        if self.diagram_format is None:
            raise CodeSearchValidationError(
                "CODE view chooses a diagram; pass diagram ('mermaid' or 'dot') with it.",
                param="view",
            )
        return value.strip().lower()

    def _diagram_bounds(self) -> dict[str, int]:
        """How much a change or rules diagram draws: ``DIAGRAM_BOUNDS``, as the caller set them."""
        return {
            field: _count(
                self.config.get(field), field=field, default=bound["default"], maximum=bound["max"]
            )
            for field, bound in DIAGRAM_BOUNDS.items()
        }

    async def prepare_session_turn_for_retrieval(self, query: str):
        """Bypass session interpretation, which may use LLMs or vector search."""
        return SimpleNamespace(
            should_answer=True,
            response_to_user=None,
            effective_query=query or "",
            analysis=None,
            accepted_context_ids=[],
            previous_qa_id=None,
        )

    async def _snapshot(self) -> _CodeGraphSnapshot:
        key = _code_graph_snapshot_cache_key()

        async def load() -> _CodeGraphSnapshot:
            graph_engine = await get_graph_engine()
            nodes, edges = await graph_engine.get_filtered_graph_data(
                [{"type": [*CODE_NODE_TYPES, "CodeRepository", *_STORED_ANSWER_TYPES]}]
            )
            return _CodeGraphSnapshot(nodes, edges)

        return await _CODE_GRAPH_SNAPSHOT_CACHE.get_or_load(key, load)

    def _reads_history(self) -> bool:
        """Whether this operation answers from the stored revision records."""
        return self.operation in ("history", "revision", "blame") or (
            self.operation == "delta"
            and any(self.config.get(key) is not None for key in ("from_revision", "to_revision"))
        )

    @staticmethod
    async def _load_history(snapshot: _CodeGraphSnapshot) -> None:
        """Read the dataset's revision records into ``snapshot``, once in its lifetime.

        A load that writes a record invalidates the snapshot cache, so the
        records a snapshot holds are those of the graph it holds.
        """
        if snapshot.history_loaded:
            return
        graph_engine = await get_graph_engine()
        nodes, _edges = await graph_engine.get_filtered_graph_data([{"type": [_REVISION_TYPE]}])
        records = []
        for node_id, raw_properties in nodes:
            properties = _normalize_properties(raw_properties)
            if properties.get("type") == _REVISION_TYPE:
                records.append({**properties, "id": str(node_id)})
        snapshot.history = RevisionLog(records)
        snapshot.history_loaded = True

    async def get_retrieved_objects(self, query: str | None, query_batch=None) -> dict[str, Any]:
        if query_batch is not None:
            raise CodeSearchValidationError(
                "SearchType.CODE does not support batched queries.", param="query_batch"
            )
        snapshot = await self._snapshot()
        if self._reads_history():
            await self._load_history(snapshot)
        handler = getattr(self, f"_{self.operation}")
        if inspect.iscoroutinefunction(handler):
            # locate: its graph walk runs in a thread, its enola run as a subprocess.
            result = await handler(snapshot, query or "")
        else:
            # Off the event loop: an operation walks the graph once per seed or
            # per changed symbol, which on a large graph takes long enough to
            # stall other requests. Handlers only read the snapshot.
            result = await asyncio.to_thread(handler, snapshot, query or "")
        # test_plan and review draw a view of their answer themselves.
        if self.diagram_format is not None and "diagram" not in result:
            result["diagram"] = render_result_diagram(result, self.diagram_format)
        return result

    async def get_context_from_objects(
        self,
        query: str | None = None,
        query_batch=None,
        retrieved_objects: Any = None,
    ) -> str:
        return _json_key(retrieved_objects)

    async def get_completion_from_context(
        self,
        query: str | None = None,
        query_batch=None,
        retrieved_objects: Any = None,
        context: Any = None,
    ) -> dict[str, Any]:
        return retrieved_objects

    def _delta(self, graph: _CodeGraphSnapshot, query: str) -> dict[str, Any]:
        """What the last ingestion changed, per repository.

        Reads the last_delta record that add_code_graph_edges stamps on each
        CodeRepository node after a completed load + sweep (counts of added/
        updated/removed nodes and edges, capped name samples, the snapshot id
        and load timestamp). A repository loaded before delta stamping existed
        reports delta: None.
        """
        if self._reads_history():
            return self._delta_between(graph)
        repo_filter = self.config.get("repo") or self.config.get("name") or query or ""
        repo_filter = str(repo_filter).strip().casefold()
        repositories = []
        for node_id in sorted(graph.repositories):
            node = graph.repositories[node_id]
            repo_name = str(node.get("name") or "")
            if repo_filter and repo_filter not in repo_name.casefold():
                continue
            repositories.append(
                {
                    "id": node_id,
                    "repo": repo_name,
                    "last_snapshot_id": node.get("last_snapshot_id"),
                    "delta": node.get("last_delta"),
                    # receipt.json projection stamped with the snapshot: format
                    # and enola versions, git provenance, counts and the
                    # extraction-quality block (parse errors, files parsed vs
                    # seen, skip census). None before receipt stamping existed.
                    "receipt": _normalize_value(node.get("last_receipt")),
                }
            )
        return {"operation": "delta", "repositories": repositories}

    def _optional_limit(self) -> int | None:
        """``limit`` of the history operations: unset shows every entry, none is a default."""
        value = self.config.get("limit")
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise CodeSearchValidationError("CODE limit must be a positive integer.", param="limit")
        return value

    def _resolve_revision(
        self,
        graph: _CodeGraphSnapshot,
        field: str,
        in_repo: Callable[[str], bool],
        default: int | None = None,
    ) -> dict[str, Any]:
        """The one stored revision the ``field`` argument addresses.

        By position: an integer N or ``"latest~N"`` (N back from the latest),
        or ``"latest"``; a position needs one repository. Or by the start of a
        snapshot id (with or without ``sha256:``) or of a git commit, at least
        four hex characters, which must match one revision of the repositories
        ``in_repo`` accepts.
        ``default`` is the position an absent argument means.
        """
        candidates = [
            revision
            for repo in sorted(graph.history.by_repo)
            if in_repo(repo)
            for revision in graph.history.by_repo[repo]
        ]
        if not candidates:
            raise CodeSeedNotFoundError(
                "CODE found no recorded revision"
                + (f" of repo {self.config['repo']!r}" if self.config.get("repo") else "")
                + ": a revision is recorded when a repository is indexed.",
                param=field,
            )
        value = self.config.get(field)
        position = default if value is None else None
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            position = value
        elif isinstance(value, str):
            match = re.fullmatch(r"latest(?:~(\d+))?", value.strip().lower())
            if match:
                position = int(match.group(1) or 0)
        elif value is not None:
            raise CodeSearchValidationError(
                f"CODE {field} must be a snapshot id, a git commit, 'latest', 'latest~N' or "
                "a non-negative integer (N back from the latest).",
                param=field,
            )

        if position is not None:
            repo_names = sorted({revision["repo"] for revision in candidates})
            if len(repo_names) > 1:
                raise CodeSearchValidationError(
                    f"CODE {field} is a position, which needs one repository; give repo "
                    f"(one of {', '.join(repo_names)}).",
                    param="repo",
                )
            for revision in candidates:
                if revision["position"] == position:
                    return revision
            raise CodeSeedNotFoundError(
                f"CODE repo {repo_names[0]!r} has {len(candidates)} recorded revision(s); "
                f"none is {position} back from the latest.",
                param=field,
            )

        text = value.strip().lower()
        prefix = text.removeprefix("sha256:")
        if len(prefix) < 4 or any(character not in "0123456789abcdef" for character in prefix):
            raise CodeSearchValidationError(
                f"CODE {field} must be a snapshot id, a git commit (at least four hex "
                "characters of either), 'latest', 'latest~N' or a non-negative integer.",
                param=field,
            )
        matches = [
            revision
            for revision in candidates
            if str(revision.get("snapshot_id") or "").removeprefix("sha256:").startswith(prefix)
            or (prefix == text and str(revision.get("git_commit") or "").startswith(prefix))
        ]
        if not matches:
            raise CodeSeedNotFoundError(
                f"CODE found no recorded revision whose snapshot id or commit starts with "
                f"{value!r}.",
                param=field,
            )
        if len(matches) > 1:
            choices = ", ".join(
                f"[repo={revision['repo']}, position={revision['position']}, "
                f"snapshot={str(revision.get('snapshot_id'))[:19]}, "
                f"commit={str(revision.get('git_commit'))[:12]}, at={revision.get('indexed_at')}]"
                for revision in reversed(matches)
            )
            raise CodeSeedNotFoundError(
                f"CODE {field} {value!r} matches {len(matches)} recorded revisions; address "
                f"one by position with repo. Candidates: {choices}",
                code="ambiguous",
                param=field,
            )
        return matches[0]

    def _delta_between(self, graph: _CodeGraphSnapshot) -> dict[str, Any]:
        """What differs between two stored revisions of one repository.

        ``from_revision`` and ``to_revision`` are addressed as ``revision``'s
        argument; an omitted ``to_revision`` is the latest, an omitted
        ``from_revision`` the oldest recorded. The answer is the net of the
        records after ``from_revision`` up to ``to_revision`` (see
        ``compose_changes``), in the lists ``revision`` returns, with the
        composed ``revisions`` newest first. A baseline among them has no
        change list, so the difference across it cannot be told: an error.
        """
        in_repo = graph.repo_matcher(self._identifier_arg("repo"))
        if self.config.get("to_revision") is not None:
            newer = self._resolve_revision(graph, "to_revision", in_repo)
            revisions = graph.history.by_repo[newer["repo"]]
            older = (
                self._resolve_revision(graph, "from_revision", newer["repo"].__eq__)
                if self.config.get("from_revision") is not None
                else revisions[0]
            )
        else:
            older = self._resolve_revision(graph, "from_revision", in_repo)
            revisions = graph.history.by_repo[older["repo"]]
            newer = revisions[-1]
        if older["position"] < newer["position"]:
            raise CodeSearchValidationError(
                "CODE from_revision is newer than to_revision; swap them.", param="from_revision"
            )
        between = [
            revision
            for revision in revisions
            if newer["position"] <= revision["position"] < older["position"]
        ]
        unrecorded = [revision for revision in between if revision.get("baseline")]
        if unrecorded:
            raise CodeSearchValidationError(
                f"CODE cannot tell what changed across the revision indexed at "
                f"{unrecorded[0].get('indexed_at')} (position {unrecorded[0]['position']}): its "
                "change list was not recorded (the first index after one that did not "
                "complete). Compare revisions on one side of it.",
                code="not_itemized",
                param="from_revision",
            )
        return {
            "operation": "delta",
            "repo": newer["repo"],
            "from": revision_header(older),
            "to": revision_header(newer),
            "revisions": [revision_header(revision) for revision in reversed(between)],
            **expand_changes(compose_changes(between), self._optional_limit()),
        }

    def _history(self, graph: _CodeGraphSnapshot, query: str) -> dict[str, Any]:
        """The stored revisions of each repository, newest first.

        One entry per index that changed the repository's graph (see
        ``tasks/code_graph/history.py``): its snapshot id, the indexed tree's
        git commit, ref and dirty flag, the time, the enola and mapping
        versions (and whether either differs from the revision before) and a
        ``summary`` of what it changed, counted by fact kind and by relation.
        ``position`` counts back from the latest (0). ``repo`` narrows to one
        repository (an exact name wins over names containing it). Every
        revision is listed; with ``limit``, ``not_shown`` counts the older ones
        left out.
        """
        in_repo = graph.repo_matcher(self._identifier_arg("repo"))
        limit = self._optional_limit()
        current = {
            str(node.get("name") or ""): node.get("last_snapshot_id")
            for node in graph.repositories.values()
        }
        repositories = []
        for repo in sorted(graph.history.by_repo):
            if not in_repo(repo):
                continue
            newest_first = graph.history.by_repo[repo][::-1]
            shown = newest_first if limit is None else newest_first[:limit]
            repositories.append(
                {
                    "repo": repo,
                    "current_snapshot_id": current.get(repo),
                    "revision_count": len(newest_first),
                    "revisions": [revision_header(item, summary=True) for item in shown],
                    "not_shown": len(newest_first) - len(shown),
                }
            )
        return {"operation": "history", "repositories": repositories}

    def _revision(self, graph: _CodeGraphSnapshot, query: str) -> dict[str, Any]:
        """What one stored revision changed.

        ``revision`` addresses it (see ``_resolve_revision``; the latest when
        absent), ``repo`` names its repository. The lists: ``facts_added``,
        ``facts_removed``, ``facts_changed`` (each with ``changed``: ``body``
        and/or ``props``), ``facts_moved`` (``from``/``to``: one symbol under a
        new enola id), ``relations_added`` and ``relations_removed``
        (``source``, ``relation``, ``target``), ``findings_added`` and
        ``findings_removed`` (insight titles). A fact is ``{"id", "repo",
        "kind", "name", "file"}``, ``id`` its enola id. No list is cut; with
        ``limit`` each holds that many and ``not_shown`` counts the rest.
        ``counts`` are the full sizes. A baseline revision has empty lists:
        its ``summary`` counts the graph it recorded.
        """
        in_repo = graph.repo_matcher(self._identifier_arg("repo"))
        revision = self._resolve_revision(graph, "revision", in_repo, default=0)
        return {
            "operation": "revision",
            "repo": revision["repo"],
            "revision": revision_header(revision, summary=True),
            **expand_changes(graph.history.changes(revision), self._optional_limit()),
        }

    def _blame_subject(self, field: str) -> dict[str, str] | None:
        """One blame subject argument as ``{"id" | "name", "file", "repo", "kind"}``.

        A string is an id (an enola fact id or a node id) or a name; an object
        is a stamp as ``locate`` returns it, or any of those keys.
        """
        value = self.config.get(field)
        if value is None:
            return None
        if isinstance(value, str) and value.strip():
            return {field if field in ("id", "name") else "name_or_id": value.strip()}
        if not isinstance(value, Mapping) or field in ("id", "name"):
            raise CodeSearchValidationError(
                f"CODE {field} must be a non-empty string"
                + ("." if field in ("id", "name") else " or a symbol object (a stamp)."),
                param=field,
            )
        subject = {}
        for key in ("id", "name", "file", "repo", "kind"):
            item = value.get(key)
            if item is None:
                continue
            if not isinstance(item, str):
                raise CodeSearchValidationError(
                    f"CODE {field}.{key} must be a string.", param=field
                )
            if item.strip():
                subject[key] = item.strip()
        if "id" not in subject and "name" not in subject:
            raise CodeSearchValidationError(f"CODE {field} needs an id or a name.", param=field)
        return subject

    def _blame_lineages(
        self, graph: _CodeGraphSnapshot, subject: dict[str, str], field: str
    ) -> list[frozenset[str]]:
        """The symbols a blame subject names, each as the enola ids it has had.

        An id names one. A name is matched like every CODE seed (exact, else
        short name, else substring; the best tier wins) against the facts of
        the graph and of every revision record, so a symbol no longer present
        is found too; ``file``, ``kind`` and ``repo`` narrow it. Every match
        is answered: a name is not an error for naming two symbols.
        """
        from cognee.tasks.code_graph.enola import is_enola_id

        refs = graph.fact_refs()
        lineages = graph.history.lineages()
        given = subject.get("id") or subject.get("name_or_id")
        if given is not None and (is_enola_id(given) or given in graph.nodes):
            enola_id = given if is_enola_id(given) else graph.nodes[given].get("enola_id")
            if not enola_id:
                raise CodeSearchValidationError(
                    f"CODE {field} {given!r} is a node without an enola id; revisions are "
                    "kept by enola id.",
                    param=field,
                )
            if enola_id not in refs:
                raise CodeSeedNotFoundError(
                    f"CODE found no fact with id {given!r} in the graph or its recorded revisions.",
                    param=field,
                )
            return [lineages.get(enola_id, frozenset({enola_id}))]
        if "id" in subject:
            raise CodeSeedNotFoundError(
                f"CODE could not resolve {field} id {subject['id']!r}.", param=field
            )

        term = (subject.get("name") or given or "").casefold()
        in_repo = graph.repo_matcher(subject.get("repo") or self._identifier_arg("repo"))
        kind, file_path = subject.get("kind"), subject.get("file")
        ranked: list[tuple[int, str]] = []
        for enola_id, (repo, fact_kind, name, fact_file) in refs.items():
            if not in_repo(repo):
                continue
            if kind is not None and kind != fact_kind:
                continue
            if file_path is not None and file_path not in (fact_file, f"{repo}/{fact_file}"):
                continue
            tier = _match_tier(name, term)
            if tier >= 0:
                ranked.append((tier, enola_id))
        if not ranked:
            raise CodeSeedNotFoundError(
                f"CODE found no fact named {subject.get('name') or given!r} in the graph or "
                "its recorded revisions.",
                param=field,
            )
        best = max(tier for tier, _ in ranked)
        found = {
            lineages.get(enola_id, frozenset({enola_id}))
            for tier, enola_id in ranked
            if tier == best
        }
        return sorted(found, key=lambda ids: sorted(tuple(refs[enola_id]) for enola_id in ids))

    def _blame(self, graph: _CodeGraphSnapshot, query: str) -> dict[str, Any]:
        """The revision that introduced a symbol or a relation, last changed it, removed it.

        A symbol is named by ``name`` (the query text when absent; optional
        ``file``, ``kind``, ``repo``), by ``id`` (its enola fact id, or a node
        id) or by ``stamp`` (as ``locate`` returns it). A relation is named by
        ``source`` and ``target``, each a name, an id or such an object, and
        optionally ``relation`` (``calls``, ``imports``, ...; every relation
        between the two when absent). Answered from the stored revision
        records and the graph; ``results`` holds one entry per symbol (or per
        relation) the arguments name:

        - ``subject``: the fact as the graph has it now, or as last recorded;
          for a relation ``{"source", "relation", "target"}``. ``present``:
          whether the graph holds it now.
        - ``introduced``: the revision that added it, or None when it was
          there before the records could say: then ``known_since`` is the
          baseline revision it is known since (None when it predates the first
          record) and ``message`` says "present since the first recorded
          revision". No origin is ever inferred.
        - ``removed``: the revision that removed something no longer present.
        - a symbol also has ``last_changed`` (the revision, with ``changed``:
          ``body`` and/or ``props``), ``moves`` (a move to another file or
          module gives the symbol a new enola id; it is followed, not reported
          as removed and added) and ``ids``, every enola id it has had.
        - ``events``: everything recorded about it, oldest first (``added``,
          ``changed``, ``moved``, ``removed``), each with its ``revision``.
        """
        log = graph.history
        refs = graph.fact_refs()
        source, target = self._blame_subject("source"), self._blame_subject("target")
        if source is not None or target is not None:
            if source is None or target is None:
                raise CodeSearchValidationError(
                    "CODE blame of a relation needs both source and target.",
                    param="target" if target is None else "source",
                )
            relation = self._identifier_arg("relation")
            results = []
            for sources in self._blame_lineages(graph, source, "source"):
                for targets in self._blame_lineages(graph, target, "target"):
                    present: dict[str, tuple[str, str]] = {}
                    for source_id in sorted(sources & graph.by_enola_id.keys()):
                        for edge in graph.forward.get(graph.by_enola_id[source_id], ()):
                            target_id = graph.nodes[edge["target_id"]].get("enola_id")
                            if target_id in targets:
                                present.setdefault(edge["type"], (source_id, target_id))
                    names = recorded_relations(log, set(sources), set(targets)) | set(present)
                    for name in sorted(names if relation is None else names & {relation}):
                        results.append(
                            blame_relation(
                                log, set(sources), name, set(targets), refs, present.get(name)
                            )
                        )
            if not results:
                raise CodeSeedNotFoundError(
                    "CODE found no such relation in the graph or its recorded revisions.",
                    param="relation" if relation is not None else "target",
                )
            return {"operation": "blame", "subject_kind": "relation", "results": results}

        subject = (
            self._blame_subject("stamp")
            or self._blame_subject("id")
            or self._blame_subject("name")
            or ({"name": query.strip()} if query.strip() else None)
        )
        if subject is None:
            raise CodeSearchValidationError(
                "CODE blame needs a symbol (name, id or stamp) or a relation (source and target).",
                param="name",
            )
        for key in ("file", "kind"):
            value = self._identifier_arg(key)
            if value is not None:
                subject.setdefault(key, value)
        results = []
        for lineage in self._blame_lineages(graph, subject, "name"):
            present_ids = sorted(lineage & graph.by_enola_id.keys())
            results.append(blame_fact(log, lineage, refs, present_ids[0] if present_ids else None))
        return {"operation": "blame", "subject_kind": "symbol", "results": results}

    def _architecture(self, graph: _CodeGraphSnapshot, query: str) -> dict[str, Any]:
        """Module-level overview of the code graph, drawn as a diagram by default.

        Shows modules plus the routes, storage and services they declare
        (``node_types`` overrides the set), and rolls every other edge up to
        the modules that declare its endpoints: two symbols calling across
        modules become one ``calls`` edge between the modules, carrying a
        ``count``. Edges internal to one module are dropped. ``repo`` narrows
        to one repository; ``max_nodes`` (default 80) keeps the picture
        readable by keeping the best-connected nodes and reporting
        ``truncated``.
        """
        repo = self.config.get("repo")
        node_types = _node_types(self.config.get("node_types")) or set(_ARCHITECTURE_DEFAULT_TYPES)
        max_nodes = _bounded_int(
            self.config.get("max_nodes"), field="max_nodes", default=80, maximum=300
        )
        relation_types = self._relation_types()

        def in_scope(node_id: str) -> bool:
            node = graph.nodes[node_id]
            return node.get("type") in node_types and (repo is None or node.get("repo") == repo)

        module_cache: dict[str, str | None] = {}

        def module_of(node_id: str) -> str | None:
            """The module that declares a fact: its `declares` edge, else its file's directory."""
            if node_id in module_cache:
                return module_cache[node_id]
            node = graph.nodes[node_id]
            found: str | None = None
            if node.get("type") == "CodeModule":
                found = node_id
            else:
                for edge in graph.forward.get(node_id, []):
                    if (
                        edge["type"] == "declares"
                        and graph.nodes[edge["target_id"]].get("type") == "CodeModule"
                    ):
                        found = edge["target_id"]
                        break
                if found is None:
                    directory = (
                        graph.file_of(node).rsplit("/", 1)[0] if "/" in graph.file_of(node) else "."
                    )
                    while found is None:
                        candidates = sorted(
                            candidate
                            for candidate in graph.by_name.get(directory, set())
                            if graph.nodes[candidate].get("type") == "CodeModule"
                            and graph.nodes[candidate].get("repo") == node.get("repo")
                        )
                        if candidates:
                            found = candidates[0]
                        elif directory in (".", ""):
                            break
                        else:
                            directory = directory.rsplit("/", 1)[0] if "/" in directory else "."
            module_cache[node_id] = found
            return found

        def endpoint(node_id: str) -> str | None:
            return node_id if in_scope(node_id) else module_of(node_id)

        rolled: dict[tuple[str, str, str], int] = defaultdict(int)
        for edge in graph.edges:
            if edge["type"] in _ARCHITECTURE_SKIPPED_EDGE_TYPES:
                continue
            if relation_types is not None and edge["type"] not in relation_types:
                continue
            source = endpoint(edge["source_id"])
            target = endpoint(edge["target_id"])
            if source is None or target is None or source == target:
                continue
            if not in_scope(source) or not in_scope(target):
                continue
            if edge["type"] == "declares" and graph.nodes[source].get("type") != "CodeModule":
                # A route/storage fact declares its module; draw it the way an
                # architecture reads — the module declares (exposes) the fact.
                source, target = target, source
            rolled[(source, target, edge["type"])] += 1

        degree: dict[str, int] = defaultdict(int)
        for source, target, _type in rolled:
            degree[source] += 1
            degree[target] += 1
        candidates = [node_id for node_id in graph.nodes if in_scope(node_id)]
        candidates.sort(key=lambda node_id: (-degree[node_id], graph.node_sort_key(node_id)))
        kept = candidates[:max_nodes]
        kept_set = set(kept)
        kept.sort(key=graph.node_sort_key)

        edges = []
        for (source, target, edge_type), count in sorted(
            rolled.items(),
            key=lambda item: (
                item[0][2],
                graph.node_sort_key(item[0][0]),
                graph.node_sort_key(item[0][1]),
            ),
        ):
            if source in kept_set and target in kept_set:
                edges.append(
                    {
                        "source_id": source,
                        "source": graph.nodes[source].get("name"),
                        "target_id": target,
                        "target": graph.nodes[target].get("name"),
                        "type": edge_type,
                        "count": count,
                    }
                )
        repos = sorted({str(graph.nodes[node_id].get("repo") or "") for node_id in kept})
        return {
            "operation": "architecture",
            "repos": [item for item in repos if item],
            "nodes": [graph.fact(node_id, include_relations=False) for node_id in kept],
            "edges": edges,
            "stats": {
                "nodes_total": len(candidates),
                "nodes_shown": len(kept),
                "edges_shown": len(edges),
                "truncated": len(candidates) > len(kept),
            },
        }

    def _insights(self, graph: _CodeGraphSnapshot, query: str) -> dict[str, Any]:
        """Explainer findings (CodeInsight nodes) with the facts they cite.

        Filters: ``source``/``sources`` (explainer names such as cycles,
        hotspots, god-class), ``min_confidence`` (0-1; enola scores
        structural findings 1.0 and heuristic ones below), ``informational``
        (True keeps only describe-the-graph findings, False drops them),
        ``repo``, and a title substring via ``name`` (or the query text when
        no other filter is set). Each insight carries ``evidence``: the facts
        its ``evidences`` edges resolve to. Ordered by confidence descending,
        then the stable node order; paginated like query_facts.

        ``file`` (a path relative to its repository) keeps the findings about
        one file: those citing a fact of that file (the file itself, a symbol,
        route or other fact declared in it) or the module that declares those
        facts (a cycle cites modules). With it ``repo`` names the repository
        the file is in, by exact name first (``repo_matcher``), not the
        finding's own. The result then carries ``file``, which a server
        without the filter does not.
        """
        sources = set(_as_strings(self.config.get("sources"), "sources"))
        if self.config.get("source"):
            sources.add(str(self.config["source"]))
        min_confidence = _confidence(self.config.get("min_confidence"), field="min_confidence")
        informational = _optional_bool(self.config.get("informational"), field="informational")
        repo = self.config.get("repo")
        file_name = self._identifier_arg("file")
        about_file: set[str] | None = None
        if file_name is not None:
            in_repo = graph.repo_matcher(self._identifier_arg("repo"))
            repo = None
            about_file = {
                node_id
                for node_id in graph.by_file.get(file_name, ())
                if in_repo(str(graph.nodes[node_id].get("repo") or ""))
            }
            about_file |= {
                edge["target_id"]
                for node_id in tuple(about_file)
                for edge in graph.forward.get(node_id, [])
                if edge["type"] == "declares"
                and graph.nodes[edge["target_id"]].get("type") == "CodeModule"
            }
        query_name = query if set(self.config).issubset({"operation"}) else ""
        substring = str(self.config.get("name") or query_name).strip().casefold()

        def confidence_of(node_id: str) -> float | None:
            value = graph.properties_of(graph.nodes[node_id]).get("confidence")
            return (
                float(value)
                if isinstance(value, (int, float)) and not isinstance(value, bool)
                else None
            )

        matched = []
        for node_id in graph.by_type.get("CodeInsight", set()):
            node = graph.nodes[node_id]
            properties = graph.properties_of(node)
            if sources and properties.get("source") not in sources:
                continue
            if min_confidence is not None:
                confidence = confidence_of(node_id)
                if confidence is None or confidence < min_confidence:
                    continue
            if informational is not None and bool(properties.get("informational")) != informational:
                continue
            if repo is not None and node.get("repo") != repo:
                continue
            if substring and substring not in str(node.get("name") or "").casefold():
                continue
            if about_file is not None and not any(
                edge["type"] == "evidences" and edge["target_id"] in about_file
                for edge in graph.forward.get(node_id, [])
            ):
                continue
            matched.append(node_id)

        matched.sort(
            key=lambda node_id: (
                -(confidence_of(node_id) if confidence_of(node_id) is not None else -1.0),
                graph.node_sort_key(node_id),
            )
        )
        by_source: dict[str, int] = defaultdict(int)
        for node_id in matched:
            by_source[
                str(graph.properties_of(graph.nodes[node_id]).get("source") or "unknown")
            ] += 1

        total = len(matched)
        offset = _offset(self.config.get("offset"))
        limit = _bounded_int(self.config.get("limit"), field="limit", default=50, maximum=500)
        page = matched[offset : offset + limit]
        insights = []
        for node_id in page:
            insight = graph.fact(node_id, include_relations=False)
            insight["evidence"] = [
                graph.fact(edge["target_id"], include_relations=False)
                for edge in graph.forward.get(node_id, [])
                if edge["type"] == "evidences"
            ]
            insights.append(insight)
        result = {
            "operation": "insights",
            "insights": insights,
            "total": total,
            "offset": offset,
            "limit": limit,
            "has_more": offset + len(page) < total,
            "by_source": dict(sorted(by_source.items())),
        }
        if file_name is not None:
            result["file"] = file_name
        return result

    def _query_facts(self, graph: _CodeGraphSnapshot, query: str) -> dict[str, Any]:
        kinds = _as_strings(self.config.get("kinds"), "kinds")
        if self.config.get("kind"):
            kinds.append(str(self.config["kind"]))
        type_filter = {_node_type(kind, "kinds") for kind in kinds} if kinds else None

        files = set(_as_strings(self.config.get("files"), "files"))
        if self.config.get("file"):
            files.add(str(self.config["file"]))
        names = set(_as_strings(self.config.get("names"), "names"))
        # query_text is a convenient shorthand only for an otherwise unconfigured
        # query_facts call. API/tool callers often must send a generic non-empty
        # query even when their structured filters (including pagination) are
        # complete; never let that text silently narrow a structured request.
        query_name = query if set(self.config).issubset({"operation"}) else ""
        substring = str(self.config.get("name") or query_name).strip().casefold()
        file_prefix = str(self.config.get("file_prefix") or "")
        repo = self.config.get("repo")
        relation_types = self._relation_types()
        property_name = self.config.get("property") or self.config.get("prop")
        if "property_value" in self.config:
            expected_property = self.config["property_value"]
        elif "prop_value" in self.config:
            expected_property = self.config["prop_value"]
        else:
            expected_property = _MISSING

        candidate_ids: set[str] | None = None
        indexed_sets = []
        if type_filter:
            indexed_sets.append(set().union(*(graph.by_type[item] for item in type_filter)))
        if files and not file_prefix:
            # With file_prefix present the file condition is a union (exact
            # file OR prefix), which the exact-file index cannot express;
            # leave it to the post-filter below.
            indexed_sets.append(set().union(*(graph.by_file[item] for item in files)))
        if names and not substring:
            indexed_sets.append(set().union(*(graph.by_name[item] for item in names)))
        if repo is not None:
            indexed_sets.append(set(graph.by_repo[str(repo)]))
        if property_name:
            property_buckets = graph.by_property.get(str(property_name), {})
            if expected_property is _MISSING:
                indexed_sets.append(
                    set().union(*property_buckets.values()) if property_buckets else set()
                )
            else:
                indexed_sets.append(
                    set(property_buckets.get(_scalar_text(expected_property), set()))
                )
        for indexed in indexed_sets:
            candidate_ids = indexed if candidate_ids is None else candidate_ids & indexed
        if candidate_ids is None:
            candidate_ids = set(graph.nodes)

        matched = []
        for node_id in sorted(candidate_ids, key=graph.node_sort_key):
            node = graph.nodes[node_id]
            if type_filter and node.get("type") not in type_filter:
                continue
            file_name = graph.file_of(node)
            if (
                (files or file_prefix)
                and file_name not in files
                and not (file_prefix and file_name.startswith(file_prefix))
            ):
                continue
            node_name = str(node.get("name") or "")
            if (
                (names or substring)
                and node_name not in names
                and not (substring and substring in node_name.casefold())
            ):
                continue
            if repo is not None and node.get("repo") != repo:
                continue
            if relation_types and not any(
                edge["type"] in relation_types for edge in graph.forward.get(node_id, [])
            ):
                continue
            if property_name and not self._matches_property(
                node, str(property_name), expected_property
            ):
                continue
            matched.append(node_id)

        total = len(matched)
        offset = _offset(self.config.get("offset"))
        limit = _bounded_int(self.config.get("limit"), field="limit", default=100, maximum=500)
        page = matched[offset : offset + limit]
        return {
            "operation": "query_facts",
            "facts": [graph.fact(node_id) for node_id in page],
            "total": total,
            "offset": offset,
            "limit": limit,
            "has_more": offset + len(page) < total,
        }

    @staticmethod
    def _matches_property(
        node: Mapping[str, Any], property_name: str, expected: Any = _MISSING
    ) -> bool:
        # A fact_properties key may be shadowed by an always-present top-level
        # field (type, name, line, ...); both sources are indexed, so both
        # must be able to satisfy the filter.
        for source in (node, _CodeGraphSnapshot.properties_of(node)):
            value: Any = source
            found = True
            for part in property_name.split("."):
                if isinstance(value, Mapping) and part in value:
                    value = value[part]
                else:
                    found = False
                    break
            if found and (expected is _MISSING or _scalar_text(value) == _scalar_text(expected)):
                return True
        return False

    def _explore(self, graph: _CodeGraphSnapshot, query: str) -> dict[str, Any]:
        node_id = graph.resolve(
            name=self.config.get("name") or self.config.get("focus") or query,
            node_id=self.config.get("id") or self.config.get("node_id"),
            repo=self.config.get("repo"),
            role="explore seed",
        )
        traversal = self._traverse_graph(
            graph,
            [node_id],
            direction=_direction(self.config.get("direction"), default="both"),
            relation_types=self._relation_types(),
            node_types=_node_types(self.config.get("node_types")),
            max_depth=_bounded_int(
                self.config.get("max_depth"), field="max_depth", default=1, maximum=2
            ),
            max_nodes=_bounded_int(
                self.config.get("max_nodes"), field="max_nodes", default=100, maximum=500
            ),
        )
        return {"operation": "explore", "focus": graph.fact(node_id), **traversal}

    def _traverse(self, graph: _CodeGraphSnapshot, query: str) -> dict[str, Any]:
        seeds = self._resolve_seeds(
            graph,
            query,
            role="traverse seed",
            name_aliases=("start", "starts"),
            id_aliases=("start_id", "start_ids"),
        )
        direction = _direction(self.config.get("direction"), default="forward")
        if direction == "reverse" and self.config.get("type_rollup", True):
            seeds = self._impact_seeds(graph, seeds)
        traversal = self._traverse_graph(
            graph,
            seeds,
            direction=direction,
            relation_types=self._relation_types(),
            node_types=_node_types(self.config.get("node_types")),
            max_depth=_bounded_int(
                self.config.get("max_depth"), field="max_depth", default=5, maximum=20
            ),
            max_nodes=_bounded_int(
                self.config.get("max_nodes"), field="max_nodes", default=100, maximum=500
            ),
        )
        return {"operation": "traverse", **traversal}

    def _find_path(self, graph: _CodeGraphSnapshot, query: str) -> dict[str, Any]:
        source_id = graph.resolve(
            name=(
                self.config.get("source")
                or self.config.get("from")
                or self.config.get("name")
                or query
            ),
            node_id=(
                self.config.get("source_id") or self.config.get("from_id") or self.config.get("id")
            ),
            repo=self.config.get("source_repo") or self.config.get("repo"),
            role="path source",
        )
        target_id = graph.resolve(
            name=self.config.get("target") or self.config.get("to"),
            node_id=self.config.get("target_id") or self.config.get("to_id"),
            repo=self.config.get("target_repo"),
            role="path target",
        )
        max_depth = _bounded_int(
            self.config.get("max_depth"), field="max_depth", default=10, maximum=20
        )
        relation_types = self._relation_types()
        target_candidates = (
            self._impact_seeds(graph, [target_id])
            if self.config.get("target_rollup", True)
            else [target_id]
        )
        target_candidate_set = set(target_candidates)

        if source_id in target_candidate_set:
            result = {
                "operation": "find_path",
                "from": graph.fact(source_id, include_relations=False),
                "to": graph.fact(target_id, include_relations=False),
                "found": True,
                "path": [graph.fact(source_id, depth=0, include_relations=False)],
                "edges": [],
            }
            if source_id != target_id:
                result["matched_to"] = graph.fact(source_id, include_relations=False)
            return result

        parent: dict[str, tuple[str, dict[str, Any]]] = {}
        visited = {source_id}
        queue = deque([(source_id, 0)])
        matched_target_id: str | None = None
        while queue and matched_target_id is None:
            node_id, depth = queue.popleft()
            if depth >= max_depth:
                continue
            for neighbor_id, edge in graph.adjacent(node_id, "forward", relation_types):
                if neighbor_id in visited:
                    continue
                visited.add(neighbor_id)
                parent[neighbor_id] = (node_id, edge)
                if neighbor_id in target_candidate_set:
                    matched_target_id = neighbor_id
                    break
                queue.append((neighbor_id, depth + 1))

        path_ids = []
        path_edges = []
        if matched_target_id is not None:
            current = matched_target_id
            while current != source_id:
                path_ids.append(current)
                previous, edge = parent[current]
                path_edges.append(edge)
                current = previous
            path_ids.append(source_id)
            path_ids.reverse()
            path_edges.reverse()
        result = {
            "operation": "find_path",
            "from": graph.fact(source_id, include_relations=False),
            "to": graph.fact(target_id, include_relations=False),
            "found": matched_target_id is not None,
            "path": [
                graph.fact(node_id, depth=depth, include_relations=False)
                for depth, node_id in enumerate(path_ids)
            ],
            "edges": [graph.edge_payload(edge) for edge in path_edges],
        }
        if matched_target_id is not None and matched_target_id != target_id:
            result["matched_to"] = graph.fact(matched_target_id, include_relations=False)
        return result

    def _impact_analysis(self, graph: _CodeGraphSnapshot, query: str) -> dict[str, Any]:
        targets = self._resolve_seeds(
            graph,
            query,
            role="impact target",
            name_aliases=("target", "targets"),
            id_aliases=("target_id", "target_ids"),
        )
        impact_seeds = self._impact_seeds(graph, targets)
        max_depth = _bounded_int(
            self.config.get("max_depth"), field="max_depth", default=3, maximum=10
        )
        max_nodes = _bounded_int(
            self.config.get("max_nodes"), field="max_nodes", default=200, maximum=500
        )
        reverse = self._traverse_graph(
            graph,
            impact_seeds,
            direction="reverse",
            relation_types=self._relation_types(),
            node_types=_node_types(self.config.get("node_types")),
            max_depth=max_depth,
            max_nodes=max_nodes,
        )
        by_depth: dict[str, list[dict[str, Any]]] = defaultdict(list)
        seed_set = set(impact_seeds)
        for node in reverse["nodes"]:
            if node["id"] not in seed_set and node["depth"] > 0:
                by_depth[str(node["depth"])].append(node)
        by_depth = dict(sorted(by_depth.items(), key=lambda item: int(item[0])))
        total_dependents = self._reachable_count(
            graph,
            impact_seeds,
            direction="reverse",
            relation_types=self._relation_types(),
            max_depth=max_depth,
        )

        target_repos = {str(graph.nodes[node_id].get("repo") or "") for node_id in targets}
        cross_repo = sorted(
            {
                str(node.get("repo"))
                for nodes in by_depth.values()
                for node in nodes
                if node.get("repo") and str(node.get("repo")) not in target_repos
            }
        )
        result = {
            "operation": "impact_analysis",
            "targets": [graph.fact(node_id, include_relations=False) for node_id in targets],
            "impact_seeds": [
                graph.fact(node_id, depth=0, include_relations=False) for node_id in impact_seeds
            ],
            "by_depth": by_depth,
            "edges": reverse["edges"],
            "total_dependents": total_dependents,
            "cross_repo_impact": cross_repo,
            "summary": self._impact_summary(by_depth, total_dependents),
            "stats": reverse["stats"],
        }
        if self.config.get("include_dependencies", False) or self.config.get(
            "include_forward", False
        ):
            result["forward_dependencies"] = self._traverse_graph(
                graph,
                targets,
                direction="forward",
                relation_types=self._relation_types(),
                node_types=_node_types(self.config.get("node_types")),
                max_depth=max_depth,
                max_nodes=max_nodes,
            )
        return result

    def _resolve_seeds(
        self,
        graph: _CodeGraphSnapshot,
        query: str,
        *,
        role: str,
        name_aliases: tuple[str, ...] = (),
        id_aliases: tuple[str, ...] = (),
    ) -> list[str]:
        ids = _as_strings(self.config.get("node_ids"), "node_ids")
        if self.config.get("id"):
            ids.append(str(self.config["id"]))
        for field in id_aliases:
            ids.extend(_as_strings(self.config.get(field), field))
        names = _as_strings(self.config.get("names"), "names")
        if self.config.get("name"):
            names.append(str(self.config["name"]))
        for field in name_aliases:
            names.extend(_as_strings(self.config.get(field), field))
        if not ids and not names and query.strip():
            names.append(query.strip())
        resolved = [
            graph.resolve(node_id=node_id, repo=self.config.get("repo"), role=role)
            for node_id in ids
        ]
        resolved.extend(
            graph.resolve(name=name, repo=self.config.get("repo"), role=role) for name in names
        )
        if not resolved:
            raise CodeSearchValidationError(
                f"CODE {role} requires query_text, names, or node_ids.", param="names"
            )
        return sorted(set(resolved), key=graph.node_sort_key)

    def _relation_types(self) -> set[str] | None:
        values = []
        for field in ("relation_types", "relation_kinds", "relation"):
            values.extend(_as_strings(self.config.get(field), field))
        return set(values) if values else None

    @staticmethod
    def _traverse_graph(
        graph: _CodeGraphSnapshot,
        seeds: list[str],
        *,
        direction: str,
        relation_types: set[str] | None,
        node_types: set[str] | None,
        max_depth: int,
        max_nodes: int,
    ) -> dict[str, Any]:
        seeds = sorted(set(seeds), key=graph.node_sort_key)
        visited = set(seeds)
        included = set(seeds)
        nodes = [graph.fact(node_id, depth=0, include_relations=False) for node_id in seeds]
        queue = deque((node_id, 0) for node_id in seeds)
        traversed: dict[tuple[str, str, str], dict[str, Any]] = {}
        max_depth_reached = 0
        truncated = len(nodes) > max_nodes

        while queue:
            node_id, depth = queue.popleft()
            if depth >= max_depth:
                continue
            for neighbor_id, edge in graph.adjacent(node_id, direction, relation_types):
                edge_key = (edge["source_id"], edge["target_id"], edge["type"])
                traversed.setdefault(edge_key, edge)
                if neighbor_id in visited:
                    continue
                visited.add(neighbor_id)
                neighbor_depth = depth + 1
                max_depth_reached = max(max_depth_reached, neighbor_depth)
                if (
                    node_types is not None
                    and graph.nodes[neighbor_id].get("type") not in node_types
                ):
                    queue.append((neighbor_id, neighbor_depth))
                    continue
                if len(nodes) >= max_nodes:
                    truncated = True
                    continue
                included.add(neighbor_id)
                nodes.append(
                    graph.fact(
                        neighbor_id,
                        depth=neighbor_depth,
                        include_relations=False,
                    )
                )
                queue.append((neighbor_id, neighbor_depth))

        edges = [
            graph.edge_payload(edge)
            for edge in sorted(traversed.values(), key=graph.edge_sort_key)
            if edge["source_id"] in included and edge["target_id"] in included
        ]
        return {
            "nodes": nodes,
            "edges": edges,
            "stats": {
                "nodes_visited": len(visited),
                "edges_traversed": len(traversed),
                "max_depth_reached": max_depth_reached,
                "truncated": truncated,
            },
        }

    @staticmethod
    def _reachable_count(
        graph: _CodeGraphSnapshot,
        seeds: list[str],
        *,
        direction: str,
        relation_types: set[str] | None,
        max_depth: int,
    ) -> int:
        seed_set = set(seeds)
        visited = set(seeds)
        queue = deque((node_id, 0) for node_id in seeds)
        while queue:
            node_id, depth = queue.popleft()
            if depth >= max_depth:
                continue
            for neighbor_id, _edge in graph.adjacent(node_id, direction, relation_types):
                if neighbor_id in visited:
                    continue
                visited.add(neighbor_id)
                queue.append((neighbor_id, depth + 1))
        return len(visited - seed_set)

    @staticmethod
    def _impact_seeds(graph: _CodeGraphSnapshot, targets: list[str]) -> list[str]:
        seeds = set(targets)
        for target_id in targets:
            node = graph.nodes[target_id]
            if (
                node.get("type") != "CodeSymbol"
                or node.get("symbol_kind") not in _TYPE_SYMBOL_KINDS
            ):
                continue
            for edge in graph.forward.get(target_id, []):
                if edge["type"] == "has_method":
                    seeds.add(edge["target_id"])

            name = str(node.get("name") or "")
            if "." in name:
                package, short_name = name.rsplit(".", 1)
                constructor = f"{package}.New{short_name}"
            else:
                package = graph.file_of(node).rsplit("/", 1)[0]
                short_name = name
                constructor = f"New{short_name}"
            for candidate_id in graph.by_name.get(constructor, set()):
                candidate = graph.nodes[candidate_id]
                candidate_file = graph.file_of(candidate)
                candidate_package = (
                    str(candidate.get("name") or "").rsplit(".", 1)[0]
                    if "." in str(candidate.get("name") or "")
                    else candidate_file.rsplit("/", 1)[0]
                )
                if candidate.get("repo") == node.get("repo") and candidate_package == package:
                    seeds.add(candidate_id)
        return sorted(seeds, key=graph.node_sort_key)

    @staticmethod
    def _impact_summary(by_depth: Mapping[str, list[dict[str, Any]]], total: int) -> str:
        if total == 0:
            return "No dependents found."
        shown = sum(len(nodes) for nodes in by_depth.values())
        groups = []
        for depth, nodes in by_depth.items():
            counts: dict[str, int] = defaultdict(int)
            for node in nodes:
                counts[str(node.get("kind") or "unknown")] += 1
            detail = ", ".join(
                f"{count} {kind}{'s' if count != 1 else ''}"
                for kind, count in sorted(counts.items())
            )
            groups.append(f"depth {depth}: {detail}")
        prefix = f"{total} total dependents"
        if shown < total:
            prefix += f" (showing {shown})"
        return prefix + (" — " + "; ".join(groups) if groups else "")

    # --- Agent navigation: capabilities, search, neighbors, subgraph, flows, hubs, ask ---

    def _limit(self, operation: str, field: str) -> int:
        bounds = _LIMITS[operation][field]
        return _count(
            self.config.get(field), field=field, default=bounds["default"], maximum=bounds["max"]
        )

    def _text_arg(self, query: str, *fields: str) -> str:
        """The first non-empty string among config fields, else the query text."""
        for field in fields:
            value = self.config.get(field)
            if value is None:
                continue
            if not isinstance(value, str):
                raise CodeSearchValidationError(f"CODE {field} must be a string.", param=field)
            if value.strip():
                return value.strip()
        return (query or "").strip()

    def _identifier_arg(self, *fields: str) -> str | None:
        """The first non-empty id, name or repo among config fields, as a string.

        A list, number or other non-string is a usage error (``invalid_argument``),
        not an identifier that fails to resolve: ``not_found`` is softened into a
        per-dataset miss, which would hide the caller's mistake.
        """
        for field in fields:
            value = self.config.get(field)
            if value is None:
                continue
            if isinstance(value, UUID):
                return str(value)
            if not isinstance(value, str):
                raise CodeSearchValidationError(
                    f"CODE {field} must be a string, got {type(value).__name__}.", param=field
                )
            if value.strip():
                return value.strip()
        return None

    def _include_tests(self) -> bool:
        return bool(_optional_bool(self.config.get("include_tests"), field="include_tests"))

    def _search_kinds(self) -> set[str] | None:
        """Node types a text search covers, flows included; None means every kind."""
        kinds = _as_strings(self.config.get("kinds"), "kinds") or list(_SEARCH_DEFAULT_KINDS)
        if any(kind.strip().lower() == "all" for kind in kinds):
            return None
        types = set()
        for kind in kinds:
            if kind.strip().lower() in {"flow", "codeflow"}:
                types.add(_FLOW_TYPE)
                continue
            try:
                types.add(_node_type(kind, "kinds"))
            except CodeSearchValidationError:
                # The fact kinds' own message leaves out what only a text
                # search takes.
                raise CodeSearchValidationError(
                    f"Unsupported CODE node kind/type {kind!r}; expected one of "
                    f"{', '.join(sorted([*_FACT_TYPE_BY_KIND, 'flow']))}, or all.",
                    param="kinds",
                ) from None
        return types

    @staticmethod
    def _incident_edges(
        graph: _CodeGraphSnapshot, node_id: str, direction: str
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """(neighbour, edge) pairs read straight off the sorted adjacency lists."""
        if direction in {"forward", "both"}:
            for edge in graph.forward.get(node_id, ()):
                yield edge["target_id"], edge
        if direction in {"reverse", "both"}:
            for edge in graph.reverse.get(node_id, ()):
                yield edge["source_id"], edge

    @staticmethod
    def _text_matches(
        graph: _CodeGraphSnapshot,
        text: str,
        *,
        kinds: set[str] | None,
        repo: str | None,
        file_prefix: str,
        include_tests: bool,
        limit: int | None = None,
    ) -> tuple[list[str], list[tuple[str, float, tuple[str, ...]]]]:
        """Rank facts and flows against text: (query terms, [(id, score, matched fields)]).

        BM25 over name, doc, file and flow summary, plus the exact-name bonus;
        ordered by score, then the stable node order. ``limit`` keeps only the
        best that many, without ordering the rest.
        """
        terms = query_terms(text)
        index = graph.text_index()
        matches = index.bm25.search(terms)
        lowered = text.strip().casefold()
        hits = []
        for key in set(matches).union(index.name_forms.get(lowered, ())):
            entity = graph.entity(key)
            if kinds is not None and entity.get("type") not in kinds:
                continue
            if repo and entity.get("repo") != repo:
                continue
            if file_prefix and not graph.file_of(entity).startswith(file_prefix):
                continue
            if not include_tests and graph.is_test(key):
                continue
            hits.append((key, entity))
        # A storage or association view named after its declaration leaves the
        # name bonus to that declaration when both are hits: the name means
        # the declaration (see _CodeGraphSnapshot.declaration_of).
        hit_set = {key for key, _entity in hits}
        ranked = []
        for key, entity in hits:
            match = matches.get(key)
            score = match.score if match else 0.0
            fields = match.fields if match else ()
            tier = _match_tier(str(entity.get("name") or ""), lowered)
            if tier in _EXACT_NAME_BONUS and graph.declaration_of.get(key) not in hit_set:
                score += _EXACT_NAME_BONUS[tier]
                if "name" not in fields:
                    fields = ("name", *fields)
            if score > 0:
                ranked.append((key, round(score, 4), fields))
        if limit is not None and 0 < limit < len(ranked):
            # Ties at the cut stay in, so the stable order below picks among them.
            cutoff = heapq.nlargest(limit, (score for _key, score, _fields in ranked))[-1]
            ranked = [item for item in ranked if item[1] >= cutoff]
        ranked.sort(key=lambda item: (-item[1], graph.entity_sort_key(item[0])))
        return terms, ranked if limit is None else ranked[:limit]

    @staticmethod
    def _hit(
        graph: _CodeGraphSnapshot, key: str, score: float, fields: tuple[str, ...]
    ) -> dict[str, Any]:
        entity = graph.entity(key)
        node_type = str(entity["type"])
        hit: dict[str, Any] = {
            "id": key,
            "kind": _KIND_BY_TYPE[node_type],
            "type": node_type,
            "name": entity.get("name"),
            "file": graph.file_of(entity) or None,
            "line": entity.get("line"),
            "repo": entity.get("repo"),
        }
        optional = {
            "end_line": entity.get("end_line"),
            "symbol_kind": entity.get("symbol_kind"),
            "doc": graph.doc_of(entity),
        }
        hit.update({name: value for name, value in optional.items() if value not in (None, "")})
        hit["score"] = score
        hit["matched"] = list(fields)
        if key in graph.flows:
            properties = graph.properties_of(entity)
            hit["mechanism"] = properties.get("mechanism")
            hit["rank"] = properties.get("rank")
            hit["summary"] = graph.flow_summary_text(key)
            hit["enola_id"] = entity.get("enola_id")
        return hit

    def _review(self, graph: _CodeGraphSnapshot, query: str) -> dict[str, Any]:
        """The stored `enola check` verdict of each repository, and where to look.

        Reads the CodeReview nodes analyze_code_repo's check writes; enola is
        never run here. ``graph_snapshot_id`` is the code graph the repository
        had when it was reviewed, ``current_graph_snapshot_id`` the one it has
        now: when they differ the graph was reloaded since. A non-empty
        ``rule_files_changed`` means the reviewed change touched the files
        that decide its own grade. A repository never checked has no entry.

        With the change under review (``diff``, a unified diff, and/or
        ``locations``, as ``test_plan`` takes them) the result also carries
        ``where_to_look``, computed from the graph and the stored verdicts:

        - ``changed_symbols``: the symbols the change touches (see
          ``_changed_symbols``), each with ``dependents`` and
          ``direct_dependents``, what reaches it within ``max_depth`` hops
          (default 3, at most 10) and in one, ``ambiguous_dependents`` and
          ``ambiguous_direct_dependents`` as in ``test_plan`` (how many of
          them rest on a reference to a name several symbols carry), and
          ``findings``: the failures
          and new findings of its repository's stored verdict whose evidence
          names it, each ``{"list", "index", "source", "title"}`` pointing
          into ``verdict[list]`` (``failures``) or ``verdict["diff"][list]``
          (``findings_new``).
        - ``places``: what has a reason to be read, most depended-on first
          (dependents, then direct dependents, then findings; ties by repo,
          file, line and name): the changed symbols with a dependent or a
          finding, the other symbols a failure or new finding names, and the
          symbols the verdict says the change removed
          (``verdict["diff"]["facts_removed"]``). Each is ``{"symbol", "repo",
          "file", "line", "changed", "removed", "dependents",
          "direct_dependents", "ambiguous_dependents", "findings"}``; the
          counts are None for a place that is no changed symbol. Every place
          is listed.
        - ``source``: where the counts come from, as in ``test_plan``.
        - ``files_without_symbols`` and ``not_determined`` as in ``test_plan``;
          a repository with changed symbols and no stored verdict is listed in
          ``not_determined`` (its findings are unknown, not absent).

        - ``impact`` and ``blind_spots`` as in ``test_plan``; each changed
          symbol and each place of one also has ``dependents_by`` and
          ``ambiguous_dependents_by``.

        How often a symbol was fixed before is git history, which the graph
        does not hold: the ``touched`` analysis answers that.

        ``diagram`` ("mermaid", "dot" or true) attaches one picture, chosen by
        ``view``: ``change`` (the default with a change; see ``test_plan``,
        here also marking what a failure or new finding names) or ``rules``
        (the default without one): the declared components and the declared
        rules between them, a rule a stored verdict reports as violated drawn
        as such with the offending relation (code_change_diagram.rules_view).
        """
        repo_filter = self.config.get("repo") or self.config.get("name") or query or ""
        repo_filter = str(repo_filter).strip().casefold()
        current_snapshots = graph.snapshot_ids()
        reviews = []
        for node_id in sorted(graph.reviews, key=lambda key: str(graph.reviews[key].get("repo"))):
            node = graph.reviews[node_id]
            repo_name = str(node.get("repo") or "")
            if repo_filter and repo_filter not in repo_name.casefold():
                continue
            reviews.append(
                {
                    "id": node_id,
                    "repo": repo_name,
                    "base": node.get("base"),
                    "base_commit": node.get("base_commit"),
                    "reviewed_at": node.get("reviewed_at"),
                    "enola_version": node.get("enola_version"),
                    "exit_code": node.get("exit_code"),
                    "graph_snapshot_id": node.get("graph_snapshot_id"),
                    "current_graph_snapshot_id": current_snapshots.get(repo_name),
                    "rule_files_changed": _normalize_value(node.get("rule_files_changed")) or [],
                    "verdict": _normalize_value(node.get("verdict")),
                }
            )
        result = {"operation": "review", "reviews": reviews}
        changes = self._changes()
        view = None
        if self.diagram_format is not None:
            view = self.diagram_view or ("change" if changes else "rules")
            if view == "change" and not changes:
                raise CodeSearchValidationError(
                    "CODE review draws the change diagram of a change: pass diff or "
                    "locations, or view 'rules'.",
                    param="view",
                )
        if changes:
            result["where_to_look"], diagram = self._where_to_look(
                graph, changes, repo_filter, reviews, draw=view == "change"
            )
            if diagram is not None:
                result["diagram"] = diagram
        if view == "rules":
            result["diagram"] = render_view(
                rules_view(
                    graph,
                    in_repo=lambda repo: repo_filter in repo.casefold(),
                    reviews=reviews,
                    bounds=self._diagram_bounds(),
                ),
                self.diagram_format,
            )
        return result

    def _where_to_look(
        self,
        graph: _CodeGraphSnapshot,
        changes: list[dict[str, Any]],
        repo_filter: str,
        reviews: list[dict[str, Any]],
        draw: bool,
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """``where_to_look`` of a review, and with ``draw`` the change's diagram block."""
        max_depth = self._change_depth(_WHERE_TO_LOOK_DEPTH)
        symbols, outside = self._changed_symbols(graph, changes, repo_filter)

        # (repo, symbol name, file) -> the findings naming it, and the removed symbols.
        named: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
        lines: dict[tuple[str, str, str], Any] = {}
        removed: dict[tuple[str, str, str], Any] = {}
        reviewed = set()
        for review in reviews:
            repo = review["repo"]
            reviewed.add(repo)
            verdict = review["verdict"] if isinstance(review["verdict"], dict) else {}
            diff = verdict.get("diff") if isinstance(verdict.get("diff"), dict) else {}
            for list_name, findings in (
                ("failures", verdict.get("failures")),
                ("findings_new", diff.get("findings_new")),
            ):
                for index, finding in enumerate(findings if isinstance(findings, list) else []):
                    if not isinstance(finding, Mapping):
                        continue
                    reference = {
                        "list": list_name,
                        "index": index,
                        "source": finding.get("source"),
                        "title": finding.get("title"),
                    }
                    for evidence in _mappings(finding.get("evidence")):
                        if not evidence.get("symbol") or not evidence.get("file"):
                            continue
                        key = (repo, str(evidence["symbol"]), str(evidence["file"]))
                        lines.setdefault(key, evidence.get("line"))
                        if reference not in named[key]:
                            named[key].append(reference)
            for fact in _mappings(diff.get("facts_removed")):
                if fact.get("kind") == "symbol" and fact.get("name"):
                    key = (repo, str(fact["name"]), str(fact.get("file") or ""))
                    removed.setdefault(key, fact.get("line"))

        places: dict[tuple[str, str, str], dict[str, Any]] = {}

        def place(key: tuple[str, str, str], line: Any) -> dict[str, Any]:
            return places.setdefault(
                key,
                {
                    "symbol": key[1],
                    "repo": key[0],
                    "file": key[2],
                    "line": line,
                    "changed": False,
                    "removed": False,
                    "dependents": None,
                    "direct_dependents": None,
                    "ambiguous_dependents": None,
                    "dependents_by": None,
                    "ambiguous_dependents_by": None,
                    "findings": [],
                },
            )

        tested = set()
        for symbol in symbols:
            depths, unsure = _dependent_depths(
                graph, self._impact_seeds(graph, [symbol["node_id"]]), max_depth=max_depth
            )
            self._count_dependents(graph, symbol, depths, unsure)
            if any(graph.nodes[node_id].get("type") == "CodeTestReference" for node_id in depths):
                tested.add(symbol["node_id"])
            key = (symbol["repo"], symbol["name"], symbol["file"])
            symbol["findings"] = list(named.get(key, ()))
            if symbol["dependents"] or symbol["findings"]:
                entry = place(key, symbol["line"])
                entry.update(
                    changed=True,
                    dependents=symbol["dependents"],
                    direct_dependents=symbol["direct_dependents"],
                    ambiguous_dependents=symbol["ambiguous_dependents"],
                    dependents_by=symbol["dependents_by"],
                    ambiguous_dependents_by=symbol["ambiguous_dependents_by"],
                )
        for key, findings in named.items():
            place(key, lines[key])["findings"] = list(findings)
        for key, line in removed.items():
            place(key, line)["removed"] = True

        not_determined = self._ambiguous_reference_notes(symbols)
        for repo in sorted({symbol["repo"] for symbol in symbols} - reviewed):
            not_determined.append(
                {
                    "what": "findings",
                    "repo": repo,
                    "reason": "no check verdict is stored for this repository; run the check "
                    "analysis to have its findings here",
                }
            )
        impact, walk = self._change_impact(graph, symbols, max_depth)
        diagram = None
        if draw:
            # The graph nodes a failure or new finding names, with how many name each.
            named_nodes = {
                node_id: len(findings)
                for (repo, name, file_path), findings in named.items()
                for node_id in graph.by_name.get(name, ())
                if str(graph.nodes[node_id].get("repo") or "") == repo
                and graph.file_of(graph.nodes[node_id]) == file_path
            }
            diagram = self._change_diagram(
                graph, "review", symbols, walk, tested, named_nodes, repo_filter, max_depth
            )
        where = {
            "max_depth": max_depth,
            "source": self._graph_source(graph),
            "impact": impact,
            "changed_symbols": symbols,
            "places": sorted(
                places.values(),
                key=lambda entry: (
                    -(entry["dependents"] or 0),
                    -(entry["direct_dependents"] or 0),
                    -len(entry["findings"]),
                    entry["repo"],
                    entry["file"],
                    entry["line"] or 0,
                    entry["symbol"],
                ),
            ),
            "files_without_symbols": outside,
            "not_determined": not_determined,
            "blind_spots": self._blind_spots(graph, symbols, changes, outside, repo_filter),
        }
        return where, diagram

    def _changes(self) -> list[dict[str, Any]]:
        """The change a caller passed, per file: ``diff`` and/or ``locations``.

        Each entry is ``{"file", "runs", "deletions", "deleted"}``: ``runs``
        the changed line ranges, ``deletions`` the ``(line, count)`` runs of
        removed lines that stood between unchanged ones (see code_diff), and
        ``deleted`` a file the change removes. Empty when neither was passed.
        """
        changes = []
        diff = self.config.get("diff")
        if diff is not None:
            if not isinstance(diff, str) or not diff.strip():
                raise CodeSearchValidationError(
                    "CODE diff must be the text of a unified diff.", param="diff"
                )
            try:
                files = parse_unified_diff(diff)
            except ValueError as error:
                raise CodeSearchValidationError(
                    f"CODE diff is not a unified diff: {error}.", param="diff"
                ) from error
            if not files:
                raise CodeSearchValidationError(
                    "CODE diff names no file (it has no '+++' line); pass the text of a "
                    "unified diff, as `git diff` prints it.",
                    param="diff",
                )
            changes.extend(
                {
                    "file": one.path.replace("\\", "/"),
                    "runs": _line_runs(one.lines),
                    "deletions": one.deletions,
                    "deleted": one.deleted,
                }
                for one in files
            )
        changes.extend(
            {
                "file": location["file"],
                "runs": [(location["start"], location["end"])],
                "deletions": [],
                "deleted": False,
            }
            for location in self._locate_locations()
        )
        return changes

    def _change_depth(self, default: int) -> int:
        return _bounded_int(
            self.config.get("max_depth"),
            field="max_depth",
            default=default,
            maximum=_CHANGE_MAX_DEPTH,
        )

    @staticmethod
    def _changed_symbols(
        graph: _CodeGraphSnapshot, changes: list[dict[str, Any]], repo_filter: str
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """The symbols a change touches, and its files that touch none.

        A changed line is credited to the innermost symbols holding it, by
        locate's rule (a line in a method gives the method, not its class). A
        symbol's span is ``[line, end_line]``, opened at enola's ``span_start``
        when the fact has one (a decorator above a function). A run of removed
        lines is credited only when one symbol holds the lines on both sides
        of where it was: a deletion between two functions, or of a whole
        function, changes neither neighbour. A file is found by the path the
        graph stores, or an absolute path ending with it, as in locate.

        A symbol is returned once per graph node, as locate's stamp with
        ``node_id``, ``changed_lines`` (how many of the change's lines fell in
        it) and ``name_shared_by``: how many other symbols of its repository
        carry its name. A reference enola could not tie to one of several
        same-named symbols is in the graph for each of them, marked ambiguous
        (see ``_dependent_depths``).

        Each file without a symbol is ``{"file", "reason"}``: ``deleted`` (the
        change removes it), ``test_file`` (the graph knows it as test code: run
        it itself), ``outside_symbols`` (its changed lines are in no symbol),
        ``no_symbol_span`` (the graph has facts of the file but no symbol with
        an ``end_line``, such as a markdown document: enola's ``locate`` then
        takes the nearest declaration above, which is a guess this does not
        make) or ``not_in_graph`` (the graph has nothing of that path:
        configuration, a new or unindexed file).
        """
        spans: dict[str, dict[str, list[tuple]]] = defaultdict(lambda: defaultdict(list))
        for node_id in graph.by_type.get("CodeSymbol", ()):
            declarations = _symbol_declarations(graph, node_id)
            span_start = _int_or_none(graph.properties_of(graph.nodes[node_id]).get("span_start"))
            for declaration in declarations:
                if (
                    declaration["end_line"] is None
                    or repo_filter not in declaration["repo"].casefold()
                ):
                    continue
                first = declaration["line"]
                if len(declarations) == 1 and span_start is not None and 1 <= span_start < first:
                    first = span_start
                spans[declaration["file"]][declaration["repo"]].append(
                    (first, declaration["end_line"], node_id, declaration)
                )

        found: dict[str, dict[str, Any]] = {}
        outside = []
        for change in changes:
            if change["deleted"]:
                outside.append({"file": change["file"], "reason": "deleted"})
                continue
            stored = _stored_paths(spans, change["file"])
            credited = 0

            def credit(span: tuple, count: int) -> None:
                nonlocal credited
                credited += count
                entry = found.setdefault(
                    span[2], {**span[3], "node_id": span[2], "changed_lines": 0}
                )
                entry["changed_lines"] += count

            for path in stored:
                for repo_spans in spans[path].values():
                    first = min(span[0] for span in repo_spans)
                    last = max(span[1] for span in repo_spans)
                    for start, end in change["runs"]:
                        for line in range(max(start, first), min(end, last) + 1):
                            for span in _innermost_at(repo_spans, line):
                                credit(span, 1)
                    for line, count in change["deletions"]:
                        after = _innermost_at(repo_spans, line)
                        for span in _innermost_at(repo_spans, line - 1):
                            if span in after:
                                credit(span, count)
            if credited:
                continue
            known = {
                graph.nodes[node_id].get("type")
                for path in _stored_paths(graph.by_file, change["file"])
                for node_id in graph.by_file[path]
                if repo_filter in str(graph.nodes[node_id].get("repo") or "").casefold()
            }
            if stored:
                reason = "outside_symbols"
            elif "CodeTestReference" in known:
                reason = "test_file"
            elif known:
                reason = "no_symbol_span"
            else:
                reason = "not_in_graph"
            outside.append({"file": change["file"], "reason": reason})

        symbols = sorted(found.values(), key=_symbol_order)
        for symbol in symbols:
            symbol["name_shared_by"] = sum(
                1
                for other_id in graph.by_name.get(symbol["name"], ())
                if other_id != symbol["node_id"]
                and graph.nodes[other_id].get("type") == "CodeSymbol"
                and str(graph.nodes[other_id].get("repo") or "") == symbol["repo"]
            )
        return symbols, outside

    @staticmethod
    def _area_of(graph: _CodeGraphSnapshot, node: Mapping[str, Any]) -> str:
        """The area of a fact, as enola's ``impact`` defines it.

        Its repository and the first directory of its file in that repository
        (``shop/app`` for ``app/api/orders.py`` of ``shop``): a package root,
        an app, a dbt project. A fact whose file is at the repository's root,
        or that has no file, is in the area named after the repository alone.
        """
        repo = str(node.get("repo") or "")
        first, separator, _rest = graph.file_of(node).removeprefix(repo + "/").partition("/")
        return f"{repo}/{first}" if separator and first else repo

    @classmethod
    def _dependents_by(
        cls, graph: _CodeGraphSnapshot, depths: Mapping[str, int], node_ids: Iterable[str]
    ) -> dict[str, dict[str, int]]:
        """The dependents among ``node_ids`` counted by repository, area, kind and depth.

        The grouping of enola's ``impact`` tally (``by_repo``, ``by_area``,
        ``by_kind``, ``by_depth``), over cognee's walk; a depth is keyed by
        its number as text, as JSON has it.
        """
        by_depth: dict[int, int] = defaultdict(int)
        by = {"repo": defaultdict(int), "area": defaultdict(int), "kind": defaultdict(int)}
        for node_id in node_ids:
            if depths[node_id] <= 0:
                continue
            node = graph.nodes[node_id]
            by_depth[depths[node_id]] += 1
            by["repo"][str(node.get("repo") or "")] += 1
            by["area"][cls._area_of(graph, node)] += 1
            by["kind"][_KIND_BY_TYPE[str(node["type"])]] += 1
        return {
            **{key: dict(sorted(counts.items())) for key, counts in by.items()},
            "depth": {str(depth): by_depth[depth] for depth in sorted(by_depth)},
        }

    @classmethod
    def _count_dependents(
        cls,
        graph: _CodeGraphSnapshot,
        symbol: dict[str, Any],
        depths: dict[str, int],
        unsure: set[str],
    ) -> None:
        """Set a changed symbol's dependent counts from ``_dependent_depths``' answer.

        ``dependents`` and ``direct_dependents`` count everything that reaches
        it; ``ambiguous_dependents`` and ``ambiguous_direct_dependents`` say how
        many of each are there only through a reference to its name that
        several symbols carry. ``dependents_by`` groups the first and
        ``ambiguous_dependents_by`` the third (see ``_dependents_by``).
        """
        symbol["dependents"] = sum(1 for depth in depths.values() if depth > 0)
        symbol["direct_dependents"] = sum(1 for depth in depths.values() if depth == 1)
        symbol["ambiguous_dependents"] = len(unsure)
        symbol["ambiguous_direct_dependents"] = sum(1 for node_id in unsure if depths[node_id] == 1)
        symbol["dependents_by"] = cls._dependents_by(graph, depths, depths)
        symbol["ambiguous_dependents_by"] = cls._dependents_by(graph, depths, sorted(unsure))

    def _change_impact(
        self, graph: _CodeGraphSnapshot, symbols: list[dict[str, Any]], max_depth: int
    ) -> tuple[dict[str, Any], tuple[list[str], dict[str, int], set[str]]]:
        """The dependents of a change as a whole, and the walk that found them.

        One walk back from every changed symbol (and a changed type's methods
        and constructor) at once: each dependent is counted once, at its
        nearest hop to any of them, and a changed symbol is no dependent of
        another. The counts are those ``_count_dependents`` sets on a symbol.
        """
        seeds = self._impact_seeds(graph, [symbol["node_id"] for symbol in symbols])
        depths, unsure = _dependent_depths(graph, seeds, max_depth=max_depth)
        impact: dict[str, Any] = {}
        self._count_dependents(graph, impact, depths, unsure)
        return impact, (seeds, depths, unsure)

    @staticmethod
    def _route_handlers(
        graph: _CodeGraphSnapshot, repo_filter: str
    ) -> tuple[dict[str, list[str]], list[str]]:
        """Handler symbol -> the routes it serves, and the served routes with no handler symbol.

        The second are the routes of ``repo_filter``'s repositories that name
        a handler the graph ties to no symbol: whether they reach a change is
        unknown.
        """
        handlers: dict[str, list[str]] = defaultdict(list)
        unresolved_routes = []
        for route_id in sorted(graph.by_type.get("ApiEndpoint", ()), key=graph.node_sort_key):
            handled_by = [
                edge["target_id"]
                for edge in graph.forward.get(route_id, ())
                if edge["type"] == "handled_by"
            ]
            for handler_id in handled_by:
                handlers[handler_id].append(route_id)
            route = graph.nodes[route_id]
            properties = graph.properties_of(route)
            if (
                not handled_by
                and properties.get("handler")
                and properties.get("role") != "client"
                and repo_filter in str(route.get("repo") or "").casefold()
            ):
                unresolved_routes.append(CodeRetriever._endpoint_key(graph, route_id))
        return handlers, unresolved_routes

    def _change_diagram(
        self,
        graph: _CodeGraphSnapshot,
        title: str,
        symbols: list[dict[str, Any]],
        walk: tuple[list[str], dict[str, int], set[str]],
        tested: set[str],
        named: Mapping[str, int],
        repo_filter: str,
        max_depth: int,
    ) -> dict[str, Any]:
        """The ``diagram`` block of a change (code_change_diagram.change_view).

        ``walk`` is ``_change_impact``'s, ``tested`` the changed symbols a test
        file references and ``named`` the nodes a finding names.
        """
        seeds, depths, unsure = walk
        bounds = self._diagram_bounds()
        reach, unsure_reach = _dependent_depths(
            graph, seeds, max_depth=_ENDPOINT_WALK_MAX_DEPTH, relation_types=_ENDPOINT_RELATIONS
        )
        handlers, _unresolved = self._route_handlers(graph, repo_filter)
        routes: dict[str, dict[str, Any]] = {}
        for handler_id in sorted(reach, key=lambda node_id: (reach[node_id], node_id)):
            for route_id in handlers.get(handler_id, ()):
                routes.setdefault(
                    route_id,
                    {
                        "handler_id": handler_id,
                        "key": self._endpoint_key(graph, route_id),
                        "ambiguous": handler_id in unsure_reach,
                    },
                )
        shown = min(bounds["diagram_depth"], max_depth)
        view = change_view(
            graph,
            title=f"{title}: {len(symbols)} changed symbol(s), dependents within "
            f"{shown} of {max_depth} hop(s)",
            changed=[
                {
                    "node_id": symbol["node_id"],
                    "tested": symbol["node_id"] in tested,
                    "name_shared_by": symbol["name_shared_by"],
                }
                for symbol in symbols
            ],
            seeds=seeds,
            depths=depths,
            unsure=unsure,
            reach=reach,
            routes=routes,
            named={
                **named,
                **{
                    symbol["node_id"]: len(symbol["findings"])
                    for symbol in symbols
                    if symbol.get("findings")
                },
            },
            endpoint_relations=_ENDPOINT_RELATIONS,
            bounds=bounds,
        )
        return render_view(view, self.diagram_format)

    def _blind_spots(
        self,
        graph: _CodeGraphSnapshot,
        symbols: list[dict[str, Any]],
        changes: list[dict[str, Any]],
        outside: list[dict[str, Any]],
        repo_filter: str,
    ) -> dict[str, Any]:
        """What the graph did not see of the change's repositories (code_blind_spots).

        The repositories are those of the changed symbols. A changed file the
        graph has nothing of could be any repository's, so with one, every
        repository ``repo`` admits is looked at.
        """
        repos = {symbol["repo"] for symbol in symbols}
        if any(entry["reason"] == "not_in_graph" for entry in outside):
            repos |= {
                name
                for name in (str(node.get("name") or "") for node in graph.repositories.values())
                if repo_filter in name.casefold()
            }
        return blind_spots(
            graph,
            repos=repos,
            changed_files=[change["file"] for change in changes],
            files_without_symbols=outside,
            normalize=_normalize_value,
        )

    @staticmethod
    def _graph_source(graph: _CodeGraphSnapshot) -> dict[str, Any]:
        """Where the counts of a change operation come from: cognee's graph, not an enola run."""
        return {"dependents": "cognee_graph", "snapshot_ids": graph.snapshot_ids()}

    @staticmethod
    def _ambiguous_reference_notes(symbols: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """A ``not_determined`` entry for each changed symbol with ambiguous dependents."""
        return [
            {
                "what": "references",
                "symbol": symbol["name"],
                "repo": symbol["repo"],
                "file": symbol["file"],
                "ambiguous_dependents": symbol["ambiguous_dependents"],
                "reason": f"{symbol['ambiguous_dependents']} of its {symbol['dependents']} "
                f"dependent(s) reach it through a reference to its name, which "
                f"{symbol['name_shared_by']} other symbol(s) of this repository carry: enola "
                "could not tie the reference to one of them, so it is counted for each and "
                "marked ambiguous. Flows do not follow such a reference",
            }
            for symbol in symbols
            if symbol["ambiguous_dependents"]
        ]

    def _test_plan(self, graph: _CodeGraphSnapshot, query: str) -> dict[str, Any]:
        """What to test for a change, from the stored graph: no enola run, no LLM.

        The change is ``diff`` (the text of a unified diff; its added lines and
        the removed runs between unchanged lines decide, see code_diff) and/or
        ``locations`` (``[{"file", "start", "end"}]``, as locate takes them).
        ``repo`` narrows it to repositories whose name contains it. The graph's
        lines are those of the last index: index the tree the diff is against
        first, or lines that moved since name other symbols.
        ``repositories`` gives each touched repository's ``graph_snapshot_id``.

        ``symbols`` are the changed symbols (see ``_changed_symbols``), each with

        - ``dependents`` / ``direct_dependents``: what reaches it within
          ``max_depth`` hops (default 6, at most 10) and in one. The walk goes
          back over every relation, as enola's ``impact`` does, from the symbol
          and, for a type, its methods and constructor.
        - ``ambiguous_dependents`` / ``ambiguous_direct_dependents``: how many
          of those are counted only because of a reference to a name several
          symbols carry. enola could not tell which of them such a reference
          means, so the graph holds it for each: a real dependent of one of
          them, never left out and never counted unmarked. 0 for a symbol
          whose every dependent is tied to it.
        - ``tests``: the test files among those dependents (enola's
          ``test_ref`` facts), ``{"file", "depth", "node_id", "ambiguous"}``,
          nearest first; ``ambiguous`` is True for one reached only through
          such a reference.
        - ``endpoints``: the served routes whose handler is the symbol or
          reaches it through ``calls``, ``instantiates`` or ``injects`` (at most
          20 deep, enola's rule), ``{"key", "method", "path", "handler", "repo",
          "file", "line", "node_id", "depth", "ambiguous", "callers"}``;
          ``depth`` is the handler's distance, and ``callers`` are the client
          call sites the graph ties to the route (``{"name", "repo", "file",
          "line", "via"}``).
        - ``flows``: the flows through it, as ``flows`` (mode ``through``)
          lists them: ``{"id", "enola_id", "name", "mechanism", "rank",
          "entry", "via", "distance"}``.

        ``untested`` lists the changed symbols no test file references within
        ``max_depth`` hops, not even through an ambiguous reference. A test
        references a symbol by name: one that drives the code through a
        router, a subprocess or reflection is invisible, so this means "no
        test names a path to it", not "certainly untested". ``endpoints`` and
        ``flows`` merge the per-symbol ones (``through``: the changed symbols
        each passes through), nearest and best-ranked first. ``run_first`` is
        every referencing test file once, ``{"file", "depth", "symbols",
        "ambiguous"}``: fewest hops to a changed symbol, then most changed
        symbols referenced, then path. A merged endpoint or test file is
        ``ambiguous`` only when every changed symbol it reaches, it reaches
        ambiguously. ``files_without_symbols`` are the changed files that touch
        no symbol, each with its reason.

        ``not_determined`` lists what the graph cannot say, never as "no test":
        a changed symbol with ambiguous dependents (``references``, with their
        number), a graph without flows or a flow walk cut at its cap
        (``flows``), served routes whose handler the graph does not resolve
        (``endpoints``). No list is cut.

        ``source`` says where the numbers come from: ``{"dependents":
        "cognee_graph", "snapshot_ids": {<repo>: <snapshot id>}}``. They are
        walked on cognee's graph of those snapshots, not asked of enola, whose
        ``impact`` needs the repository; ``test_enola_test_plan_parity`` holds
        them to it.

        Each symbol also has ``dependents_by`` (its dependents counted
        ``{"repo", "area", "kind", "depth"}``, each a name -> count mapping;
        an area is a repository and the first directory in it, see
        ``_area_of``) and ``ambiguous_dependents_by`` (the same for its
        ambiguous dependents). ``impact`` has the six counts for the change
        as a whole (``_change_impact``).

        ``blind_spots`` says what the graph did not see of the change's
        repositories (code_blind_spots.blind_spots): files enola did not
        parse, relations no fact could be tied to, and the changed files that
        have no symbols for that reason.

        ``diagram`` ("mermaid", "dot" or true) attaches a picture of the
        change (code_change_diagram.change_view): the changed symbols, their
        dependents within ``diagram_depth`` hops (default 1), the test files
        and the endpoints, at most ``diagram_max_nodes`` nodes (default 40)
        and ``diagram_max_edges`` edges (default 120). The block says what it
        left out: ``not_drawn`` (counts) and ``collapsed`` (per package).
        """
        changes = self._changes()
        if not changes:
            raise CodeSearchValidationError(
                "CODE test_plan requires the change: diff (unified diff text) or locations.",
                param="diff",
            )
        max_depth = self._change_depth(_TEST_PLAN_DEPTH)
        repo_filter = (self._identifier_arg("repo") or "").casefold()
        symbols, outside = self._changed_symbols(graph, changes, repo_filter)
        not_determined: list[dict[str, Any]] = []

        handlers, unresolved_routes = self._route_handlers(graph, repo_filter)
        if symbols and unresolved_routes:
            not_determined.append(
                {
                    "what": "endpoints",
                    "routes": unresolved_routes,
                    "reason": f"{len(unresolved_routes)} served route(s) have a handler the "
                    "graph ties to no symbol, so whether they reach the change is unknown",
                }
            )
        if symbols and not graph.flows:
            not_determined.append({"what": "flows", "reason": _NO_FLOWS_MESSAGE})

        endpoints: dict[str, dict[str, Any]] = {}
        flows: dict[str, dict[str, Any]] = {}
        tests: dict[str, dict[str, Any]] = {}
        for symbol in symbols:
            node_id = symbol["node_id"]
            seeds = self._impact_seeds(graph, [node_id])
            depths, unsure = _dependent_depths(graph, seeds, max_depth=max_depth)
            self._count_dependents(graph, symbol, depths, unsure)
            symbol["tests"] = sorted(
                (
                    {
                        "file": graph.file_of(graph.nodes[dependent])
                        or str(graph.nodes[dependent].get("name") or ""),
                        "depth": depth,
                        "node_id": dependent,
                        "ambiguous": dependent in unsure,
                    }
                    for dependent, depth in depths.items()
                    if graph.nodes[dependent].get("type") == "CodeTestReference"
                ),
                key=lambda test: (test["depth"], test["file"], test["node_id"]),
            )
            for test in symbol["tests"]:
                entry = tests.setdefault(
                    test["file"],
                    {
                        "file": test["file"],
                        "depth": test["depth"],
                        "symbols": [],
                        "ambiguous": True,
                    },
                )
                entry["depth"] = min(entry["depth"], test["depth"])
                entry["symbols"].append(symbol["name"])
                entry["ambiguous"] = entry["ambiguous"] and test["ambiguous"]

            reach, unsure_reach = _dependent_depths(
                graph,
                seeds,
                max_depth=_ENDPOINT_WALK_MAX_DEPTH,
                relation_types=_ENDPOINT_RELATIONS,
            )
            symbol["endpoints"] = sorted(
                (
                    {
                        **self._endpoint(graph, route_id, handler_id),
                        "depth": depth,
                        "ambiguous": handler_id in unsure_reach,
                    }
                    for handler_id, depth in reach.items()
                    for route_id in handlers.get(handler_id, ())
                ),
                key=lambda endpoint: (endpoint["depth"], endpoint["key"], endpoint["node_id"]),
            )
            for endpoint in symbol["endpoints"]:
                entry = endpoints.setdefault(endpoint["node_id"], {**endpoint, "through": []})
                entry["depth"] = min(entry["depth"], endpoint["depth"])
                entry["ambiguous"] = entry["ambiguous"] and endpoint["ambiguous"]
                entry["through"].append(
                    {"name": symbol["name"], "file": symbol["file"], "depth": endpoint["depth"]}
                )

            reached, truncated = graph.calls_reach(node_id)
            through = graph.flows_reaching(node_id, reached)
            symbol["flows"] = [
                {
                    key: value
                    for key, value in graph.flow_summary(flow_id).items()
                    if key in ("id", "enola_id", "name", "mechanism", "rank", "entry")
                }
                | {"via": through[flow_id][0], "distance": through[flow_id][1]}
                for flow_id in sorted(
                    through, key=lambda flow_id: (through[flow_id][1], graph.flow_rank_key(flow_id))
                )
            ]
            for flow in symbol["flows"]:
                entry = flows.setdefault(
                    flow["id"],
                    {key: value for key, value in flow.items() if key not in ("via", "distance")}
                    | {"through": []},
                )
                entry["through"].append(symbol["name"])
            if truncated:
                not_determined.append(
                    {
                        "what": "flows",
                        "symbol": symbol["name"],
                        "repo": symbol["repo"],
                        "file": symbol["file"],
                        "reason": f"the walk over its callers stopped at {_FLOW_WALK_MAX_VISITED} "
                        "symbols, so flows entering further up are not listed",
                    }
                )

        current_snapshots = graph.snapshot_ids()
        impact, walk = self._change_impact(graph, symbols, max_depth)
        result = {
            "operation": "test_plan",
            "max_depth": max_depth,
            "source": self._graph_source(graph),
            "impact": impact,
            "repositories": [
                {"repo": repo, "graph_snapshot_id": current_snapshots.get(repo)}
                for repo in sorted({symbol["repo"] for symbol in symbols})
            ],
            "symbols": symbols,
            "untested": [
                {key: symbol[key] for key in ("name", "repo", "file", "line", "node_id")}
                for symbol in symbols
                if not symbol["tests"]
            ],
            "endpoints": sorted(
                endpoints.values(),
                key=lambda endpoint: (endpoint["depth"], endpoint["key"], endpoint["node_id"]),
            ),
            "flows": sorted(flows.values(), key=lambda flow: graph.flow_rank_key(flow["id"])),
            "run_first": sorted(
                tests.values(),
                key=lambda test: (test["depth"], -len(test["symbols"]), test["file"]),
            ),
            "files_without_symbols": outside,
            "not_determined": self._ambiguous_reference_notes(symbols) + not_determined,
            "blind_spots": self._blind_spots(graph, symbols, changes, outside, repo_filter),
        }
        if self.diagram_format is not None:
            result["diagram"] = self._change_diagram(
                graph,
                "test plan",
                symbols,
                walk,
                {symbol["node_id"] for symbol in symbols if symbol["tests"]},
                {},
                repo_filter,
                max_depth,
            )
        return result

    @staticmethod
    def _endpoint_key(graph: _CodeGraphSnapshot, route_id: str) -> str:
        route = graph.nodes[route_id]
        properties = graph.properties_of(route)
        path = str(properties.get("path") or route.get("name") or "")
        return f"{properties.get('method') or ''} {path}".strip()

    def _endpoint(
        self, graph: _CodeGraphSnapshot, route_id: str, handler_id: str
    ) -> dict[str, Any]:
        """A served route and the client call sites the graph ties to it.

        A client call is a route fact of its own, linked to the route that
        serves it by ``reaches_route`` and to the symbol making it by
        ``makes_request``; a call its own repository serves shares the served
        route's node, so its ``makes_request`` edge ends on the route itself.
        """
        route = graph.nodes[route_id]
        properties = graph.properties_of(route)
        callers = []

        def add_callers(target_id: str, via: str | None) -> bool:
            symbols = [
                edge["source_id"]
                for edge in graph.reverse.get(target_id, ())
                if edge["type"] == "makes_request"
            ]
            for symbol_id in symbols:
                symbol = graph.nodes[symbol_id]
                callers.append(
                    {
                        "name": symbol.get("name"),
                        "repo": symbol.get("repo"),
                        "file": graph.file_of(symbol),
                        "line": symbol.get("line"),
                        "via": via,
                    }
                )
            return bool(symbols)

        add_callers(route_id, None)
        for edge in graph.reverse.get(route_id, ()):
            if edge["type"] != "reaches_route":
                continue
            client = graph.nodes[edge["source_id"]]
            if not add_callers(edge["source_id"], client.get("name")):
                callers.append(
                    {
                        "name": None,
                        "repo": client.get("repo"),
                        "file": graph.file_of(client),
                        "line": client.get("line"),
                        "via": client.get("name"),
                    }
                )
        return {
            "key": self._endpoint_key(graph, route_id),
            "method": properties.get("method"),
            "path": properties.get("path") or route.get("name"),
            "handler": graph.nodes[handler_id].get("name"),
            "repo": route.get("repo"),
            "file": graph.file_of(route),
            "line": route.get("line"),
            "node_id": route_id,
            "callers": sorted(
                callers,
                key=lambda caller: (
                    str(caller["repo"]),
                    caller["file"],
                    caller["line"] or 0,
                    str(caller["name"]),
                ),
            ),
        }

    def _rules_for_file(self, graph: _CodeGraphSnapshot, query: str) -> dict[str, Any]:
        """The declared architecture rules that govern one file, with their reasons.

        Read from what the ``plan`` analysis stored (analyze_code_repo, ``plan``
        of ``paths`` without a patch): enola decided, from the declaration
        files of the working tree (``enola-intent.yaml``,
        ``enola/constraints/*.yaml``), which components the path belongs to and
        which rules govern each. The graph holds the compiled declarations
        (``intent`` facts) but not that decision, so nothing is derived here
        and enola is never run. ``file`` is a planned path, or an absolute path
        ending with one; ``repo`` narrows to repositories whose name contains it.

        Each stored plan gives one entry of ``plans``: ``repo``, ``planned_at``,
        ``enola_version``, ``graph_snapshot_id`` (the graph loaded when enola
        planned) beside ``current_graph_snapshot_id``, ``constraints_declared``
        and ``planned``. ``planned`` False means that plan did not cover the
        file (``planned_files`` says how many it covers): its rules are
        unknown, not absent; run ``plan`` with the path. Otherwise ``path`` is
        the planned path, ``rules`` the governing rules, each once
        (``{"rule", "statement", "because", "mode", "source", "components"}``,
        in enola's order), and ``components`` (each with its ``rules``),
        ``no_rule_governs``, ``measured`` (the snapshot enola read held the
        file) and ``blast_radius`` (what uses the file, by that snapshot; None
        when enola gave none) are enola's own for the path. ``snapshot`` is
        enola's note on the snapshot it read (``generated_at``, and
        ``staleness`` when the tree had changed since). A rule file edited
        since ``planned_at`` is not reflected until ``plan`` runs again.
        """
        file_path = self._identifier_arg("file", "path")
        if file_path is None:
            file_path = query.strip()
        if not file_path:
            raise CodeSearchValidationError(
                "CODE rules_for_file requires file: the path of the file.", param="file"
            )
        file_path = file_path.replace("\\", "/")
        repo_filter = (self._identifier_arg("repo") or "").casefold()
        current_snapshots = graph.snapshot_ids()
        plans = []
        for node_id in sorted(
            graph.rule_plans, key=lambda key: str(graph.rule_plans[key].get("repo"))
        ):
            node = graph.rule_plans[node_id]
            repo_name = str(node.get("repo") or "")
            if repo_filter not in repo_name.casefold():
                continue
            files = _normalize_value(node.get("files"))
            files = files if isinstance(files, dict) else {}
            plan = {
                "id": node_id,
                "repo": repo_name,
                "planned_at": node.get("planned_at"),
                "enola_version": node.get("enola_version"),
                "graph_snapshot_id": node.get("graph_snapshot_id"),
                "current_graph_snapshot_id": current_snapshots.get(repo_name),
                "constraints_declared": bool(node.get("constraints_declared")),
                "snapshot": _normalize_value(node.get("snapshot")) or {},
                "planned_files": len(files),
            }
            paths = _stored_paths(files, file_path)
            if len(paths) != 1:
                plans.append({**plan, "planned": False})
                continue
            target = files[paths[0]] if isinstance(files[paths[0]], dict) else {}
            rules: dict[str, dict[str, Any]] = {}
            for binding in _mappings(target.get("components")):
                component = str(binding.get("component") or "")
                for rule in _mappings(binding.get("rules")):
                    if not rule.get("rule"):
                        continue
                    entry = rules.setdefault(
                        str(rule["rule"]),
                        {
                            "rule": str(rule["rule"]),
                            "statement": rule.get("statement"),
                            "because": rule.get("because"),
                            "mode": rule.get("mode"),
                            "source": rule.get("source"),
                            "components": [],
                        },
                    )
                    if component and component not in entry["components"]:
                        entry["components"].append(component)
            plans.append(
                {
                    **plan,
                    "planned": True,
                    "path": paths[0],
                    "rules": list(rules.values()),
                    "components": target.get("components") or [],
                    "no_rule_governs": bool(target.get("no_rule_governs")),
                    "measured": bool(target.get("measured")),
                    "blast_radius": target.get("blast_radius"),
                }
            )
        return {"operation": "rules_for_file", "file": file_path, "plans": plans}

    def _rule_proposals(self, graph: _CodeGraphSnapshot, query: str) -> dict[str, Any]:
        """The candidate rules enola mined for each repository, ranked.

        Read from what the ``constraints_mine`` analysis stored
        (analyze_code_repo); enola is never run here, and no rule file is
        written: ``yaml`` is the text of a candidate's rule and ``rule_file``
        where a client writes it once a person accepted it.

        Each repository mined gives one entry of ``proposals``: ``repo``,
        ``mined_at``, ``enola_version``, ``graph_snapshot_id`` (the graph the
        candidates were mined from) beside ``current_graph_snapshot_id``,
        ``report`` (enola's header: the floors the run mined with),
        ``suppressed`` (its per-family counts of what fell below them) and
        ``candidates``. A candidate is enola's record (``rank``, ``family``,
        ``kind``, ``identity``, ``statement``, ``numerator``, ``denominator``,
        ``confidence``, ``exceptions``, ``yaml``, ...) with ``id`` (ten hex
        characters of its hashed ``identity``, stable across runs),
        ``rule_name``, ``rule_file`` and ``lessons``.

        Arguments, all optional: ``repo``; ``exclude``, candidate ids not to
        propose again (counted in ``excluded``); ``min_confidence`` (0-1) and
        ``min_support`` (the least ``numerator``), which narrow what was mined
        (counted in ``below_floors``; they cannot widen it, the stored run's
        floors are in ``report``); ``lessons``, a list of ``{"files",
        "symbols": [{"name"}], "body", ...}`` objects: a candidate lists those
        that mention a file or symbol of its exceptions or witnesses
        (``_related_lessons``), given back as passed; ``limit``, how many
        candidates to return per repository (the rest counted in
        ``not_shown``; all when absent). Order: candidates with a related
        lesson first, then enola's ``rank``. ``total`` counts the stored
        candidates. Whether a candidate passes ``constraints lint`` needs
        enola: the ``constraints_lint`` analysis takes its ``yaml`` as
        ``declaration``.
        """
        repo_filter = (self._identifier_arg("repo") or "").casefold()
        excluded_ids = set(_as_strings(self.config.get("exclude"), "exclude"))
        min_confidence = _confidence(self.config.get("min_confidence"), field="min_confidence")
        min_support = self.config.get("min_support")
        if min_support is not None and (_int_or_none(min_support) is None or min_support < 1):
            raise CodeSearchValidationError(
                "CODE min_support must be an integer of 1 or more.", param="min_support"
            )
        limit = self.config.get("limit")
        if limit is not None and (_int_or_none(limit) is None or limit < 1):
            raise CodeSearchValidationError(
                "CODE limit must be an integer of 1 or more.", param="limit"
            )
        lessons = self.config.get("lessons")
        if lessons is None:
            lessons = []
        if not isinstance(lessons, list) or not all(isinstance(one, Mapping) for one in lessons):
            raise CodeSearchValidationError(
                "CODE lessons must be a list of lesson objects.", param="lessons"
            )
        current_snapshots = graph.snapshot_ids()
        proposals = []
        for node_id in sorted(
            graph.rule_proposals, key=lambda key: str(graph.rule_proposals[key].get("repo"))
        ):
            node = graph.rule_proposals[node_id]
            repo_name = str(node.get("repo") or "")
            if repo_filter not in repo_name.casefold():
                continue
            stored = _mappings(_normalize_value(node.get("candidates")))
            excluded = below_floors = 0
            candidates = []
            for candidate in stored:
                candidate_id = _proposal_id(candidate)
                if candidate_id in excluded_ids:
                    excluded += 1
                    continue
                confidence = candidate.get("confidence")
                support = candidate.get("numerator")
                if (
                    min_confidence is not None
                    and not (isinstance(confidence, (int, float)) and confidence >= min_confidence)
                ) or (
                    min_support is not None
                    and not (isinstance(support, int) and support >= min_support)
                ):
                    below_floors += 1
                    continue
                rule_name = _proposal_rule_name(candidate)
                candidates.append(
                    {
                        **candidate,
                        "id": candidate_id,
                        "rule_name": rule_name,
                        "rule_file": f"{_RULES_DIRECTORY}/{rule_name}.yaml",
                        "lessons": _related_lessons(candidate, lessons),
                    }
                )
            candidates.sort(
                key=lambda candidate: (
                    not candidate["lessons"],
                    candidate.get("rank") if isinstance(candidate.get("rank"), int) else 0,
                    candidate["id"],
                )
            )
            shown = candidates if limit is None else candidates[:limit]
            proposals.append(
                {
                    "id": node_id,
                    "repo": repo_name,
                    "mined_at": node.get("mined_at"),
                    "enola_version": node.get("enola_version"),
                    "graph_snapshot_id": node.get("graph_snapshot_id"),
                    "current_graph_snapshot_id": current_snapshots.get(repo_name),
                    "report": _normalize_value(node.get("report")) or {},
                    "total": len(stored),
                    "excluded": excluded,
                    "below_floors": below_floors,
                    "not_shown": len(candidates) - len(shown),
                    "candidates": shown,
                    "suppressed": _normalize_value(node.get("suppressed")) or [],
                }
            )
        return {"operation": "rule_proposals", "proposals": proposals}

    async def _locate(self, graph: _CodeGraphSnapshot, query: str) -> dict[str, Any]:
        """The symbols at source locations, and what became of symbols stamped earlier.

        ``locations`` is a list of ``{"file", "start", "end"}`` (1-based lines,
        ``end`` defaults to ``start``). ``file`` is the path the graph stores, or
        an absolute path ending with one; among several stored paths an absolute
        path ends with, the longest is meant. Each location yields the innermost
        symbols whose ``[line, end_line]`` span overlaps it: an overlapping symbol
        whose span holds another overlapping symbol's span is left out, so a line
        inside a method gives the method, not its class. Only CodeSymbol
        declarations with ``line``, ``end_line`` and ``symbol_kind`` take part; a
        location overlapping none of them is listed in ``unmatched``. ``repo``
        narrows the locations to repositories whose name contains it. Locations
        are answered from cognee's graph (enola's own ``locate`` also guesses the
        nearest declaration above a line of a file without spans; this does not).

        A returned symbol is a stamp, enola's own with the fields cognee had
        before: ``id`` (the enola fact id), ``repo``, ``name``, ``symbol_kind``,
        ``body_hash``, ``inner_hash``, ``decl_hash``, and ``file``, ``kind`` (the
        ``symbol_kind`` again), ``line``, ``end_line``. A hash the extractor gave
        none of is None. Keep it whole to ask about the symbol later.

        ``symbols`` is a list of stamps to check, and enola checks them: one
        ``enola locate -facts <snapshot> -stamps`` run answers all of them from
        the facts of the snapshot the graph was loaded from, which cognee keeps
        (``kept_snapshot``). cognee decides no status itself. Of a stamp's
        fields enola reads ``id``, ``body_hash``, ``decl_hash``, ``inner_hash``,
        ``name``, ``symbol_kind`` (``kind`` when there is none), ``repo``,
        ``cited_hash`` and ``cited_lines``. enola needs an id: a stamp without
        one, the stamp of an earlier cognee, needs ``repo``, ``file``, ``name``
        and ``kind``, and is sent under the id the graph holds for the symbol
        of that repo, file and name (under an id no fact has when there is
        none, so enola looks for it by name and body). Each stamp yields one
        entry of ``stamps``: ``{"stamp", "status"}``, the stamp as it was
        given, and what enola adds by status:

        - ``current``: same symbol, same code. With ``symbol``.
        - ``rewritten``: same symbol, other code. With ``symbol``, and ``change``
          (``signature`` when the code after the signature is the same, ``body``
          when it is not) if both sides have an ``inner_hash``.
        - ``present``: same symbol, but one side has no ``body_hash``. With ``symbol``.
        - ``moved``: under a new id, with the same declared name and
          ``body_hash``, in the stamp's ``repo`` when it names one. With
          ``symbol``, where it is now.
        - ``gone``: not in the snapshot. ``candidates``, when there are any, are
          symbols of the same declared name (and kind): enola lists five.
        - ``ambiguous``: cannot be tied to one symbol. With ``candidates``.

        ``cited`` (``intact``) is enola's too, for a ``current`` or ``moved``
        stamp that carries ``cited_hash`` and ``cited_lines``; a stored snapshot
        has no source to tell it for a rewritten one. ``symbol`` and
        ``candidates`` are stamps as above.

        A dataset whose repositories were indexed separately holds several
        snapshots: a stamp is checked against its ``repo``'s, one enola run per
        snapshot, and a stamp that names none of the repositories is rejected.
        When the kept facts of a snapshot are missing or are not the graph's
        snapshot, the operation fails with ``snapshot_unavailable``: index the
        repository again. It never answers by rules of its own.

        ``symbols`` in the result holds the symbols of the locations and of the
        stamps that have one, once each, ordered by repo, file, line and name.
        ``missing`` repeats the stamps that are ``moved``, ``gone`` or
        ``ambiguous``. ``source`` says who answered: ``locations`` from
        ``cognee_graph``, ``stamps`` (when any were given) by ``enola`` of
        ``enola_version``, and ``snapshot_ids``, the snapshot of each repository.
        """
        locations = self._locate_locations()
        stamps = self._locate_stamps()
        if not locations and not stamps:
            raise CodeSearchValidationError(
                "CODE locate requires locations or symbols.", param="locations"
            )
        found, unmatched, runs = await asyncio.to_thread(
            self._locate_on_graph, graph, locations, stamps
        )
        source: dict[str, Any] = {"locations": "cognee_graph"}
        checks: list[dict[str, Any]] = [{} for _stamp in stamps]
        missing = []
        if stamps:
            from cognee.tasks.code_graph.analysis import check_stamps
            from cognee.tasks.code_graph.enola import enola_version

            version, *answers = await asyncio.gather(
                enola_version(),
                *(
                    check_stamps(facts_path, [asked for _, asked in run])
                    for facts_path, run in runs
                ),
            )
            source.update(stamps="enola", enola_version=version)
            for (_facts_path, run), answer in zip(runs, answers):
                for (index, _asked), check in zip(run, answer):
                    # The stamp as the caller gave it: enola echoes only its own fields.
                    check = {**check, "stamp": stamps[index]}
                    if "symbol" in check:
                        check["symbol"] = _located_symbol(check["symbol"])
                        found[_json_key(check["symbol"])] = check["symbol"]
                    if "candidates" in check:
                        check["candidates"] = [
                            _located_symbol(candidate) for candidate in check["candidates"]
                        ]
                    checks[index] = check
            missing = [
                check["stamp"]
                for check in checks
                if check["status"] in ("moved", "gone", "ambiguous")
            ]
        source["snapshot_ids"] = graph.snapshot_ids()

        return {
            "operation": "locate",
            "symbols": sorted(found.values(), key=_symbol_order),
            "unmatched": unmatched,
            "stamps": checks,
            "missing": missing,
            "source": source,
        }

    def _locate_on_graph(
        self,
        graph: _CodeGraphSnapshot,
        locations: list[dict[str, Any]],
        stamps: list[dict[str, Any]],
    ) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], list[tuple[Path, list[tuple]]]]:
        """What locate reads off the graph: the symbols at ``locations`` (by their
        key), the locations at none, and the enola runs the ``stamps`` need:
        ``(kept facts file, [(index of the stamp, the stamp as enola is given it)])``.
        """
        repo_filter = (self._identifier_arg("repo") or "").casefold()

        spans_by_file: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for node_id in graph.by_type.get("CodeSymbol", ()) if locations else ():
            for symbol in _symbol_declarations(graph, node_id):
                if symbol["end_line"] is not None and repo_filter in symbol["repo"].casefold():
                    spans_by_file[symbol["file"]].append(symbol)

        found: dict[str, dict[str, Any]] = {}
        unmatched = []
        for location in locations:
            file_path, start, end = location["file"], location["start"], location["end"]
            overlapping = [
                symbol
                for stored in _stored_paths(spans_by_file, file_path)
                for symbol in spans_by_file[stored]
                if symbol["line"] <= end and start <= symbol["end_line"]
            ]
            innermost = [
                symbol
                for symbol in overlapping
                if not any(
                    symbol["line"] <= other["line"]
                    and other["end_line"] <= symbol["end_line"]
                    and (other["line"], other["end_line"]) != (symbol["line"], symbol["end_line"])
                    and other["repo"] == symbol["repo"]
                    for other in overlapping
                )
            ]
            if innermost:
                found.update((_json_key(symbol), symbol) for symbol in innermost)
            else:
                unmatched.append(location)

        return found, unmatched, self._stamp_runs(graph, stamps)

    @staticmethod
    def _stamp_runs(
        graph: _CodeGraphSnapshot, stamps: list[dict[str, Any]]
    ) -> list[tuple[Path, list[tuple]]]:
        """The enola runs that check ``stamps``: one per snapshot the graph was loaded from.

        Each is ``(the kept facts file of the snapshot, [(index, enola stamp)])``.
        A stamp belongs to the snapshot of the repository its ``repo`` names;
        one that names no repository of the graph, to the graph's snapshot when
        every repository shares one (a single repository, a cluster).
        """
        if not stamps:
            return []
        from cognee.tasks.code_graph.kept_snapshot import kept_snapshot_facts

        if not graph.repositories:
            raise CodeGraphUnavailableError(_NO_CODE_GRAPH_MESSAGE, param="symbols")
        snapshot_ids = graph.snapshot_ids()
        shared = set(snapshot_ids.values())
        by_snapshot: dict[Any, list[tuple]] = defaultdict(list)
        for index, stamp in enumerate(stamps):
            enola_id = stamp.get("id")
            if enola_id is None:
                enola_id = next(
                    (
                        graph.nodes[node_id]["enola_id"]
                        for node_id in sorted(graph.by_name.get(stamp["name"], ()))
                        if graph.nodes[node_id].get("type") == "CodeSymbol"
                        and graph.nodes[node_id].get("repo") == stamp["repo"]
                        and graph.file_of(graph.nodes[node_id]) == stamp["file"]
                        and graph.nodes[node_id].get("enola_id")
                    ),
                    _NO_ENOLA_ID,
                )
            asked = _enola_stamp(stamp, enola_id)
            if stamp.get("repo") in snapshot_ids:
                snapshot_id = snapshot_ids[stamp["repo"]]
            elif len(shared) == 1:
                snapshot_id = next(iter(shared))
            else:
                raise CodeSearchValidationError(
                    "The repositories of this dataset were indexed separately "
                    f"({', '.join(sorted(snapshot_ids))}): a CODE symbol must name one of them "
                    "in repo to be checked against its snapshot.",
                    param="symbols",
                )
            by_snapshot[snapshot_id].append((index, asked))

        runs = []
        for snapshot_id, run in by_snapshot.items():
            repos = sorted(repo for repo, held in snapshot_ids.items() if held == snapshot_id)
            facts_path = next(
                (
                    path
                    for node in graph.repositories.values()
                    if str(node.get("name") or "") in repos
                    and (path := kept_snapshot_facts(node.get("snapshot_facts"), snapshot_id))
                ),
                None,
            )
            if facts_path is None:
                raise CodeGraphUnavailableError(
                    f"The facts of the snapshot the code graph of {', '.join(repos)} was "
                    "loaded from are not available (never kept, removed, or of another "
                    "snapshot), so enola cannot check stamps against it. Index the "
                    "repository again, then repeat the search.",
                    code="snapshot_unavailable",
                    param="symbols",
                )
            runs.append((facts_path, run))
        return runs

    def _locate_locations(self) -> list[dict[str, Any]]:
        """The validated ``locations`` argument, duplicates dropped, in the given order."""
        value = self.config.get("locations")
        if value is None:
            return []
        if not isinstance(value, list) or not all(isinstance(item, Mapping) for item in value):
            raise CodeSearchValidationError(
                "CODE locations must be a list of {file, start, end} objects.", param="locations"
            )
        locations: dict[tuple[str, int, int], dict[str, Any]] = {}
        for item in value:
            file_path = item.get("file")
            start = item.get("start")
            end = start if item.get("end") is None else item["end"]
            if not isinstance(file_path, str) or not file_path.strip():
                raise CodeSearchValidationError(
                    "CODE locations need a non-empty file path.", param="locations"
                )
            if _int_or_none(start) is None or _int_or_none(end) is None or not 1 <= start <= end:
                raise CodeSearchValidationError(
                    "CODE locations need integer lines with 1 <= start <= end.",
                    param="locations",
                )
            file_path = file_path.strip().replace("\\", "/")
            locations[(file_path, start, end)] = {"file": file_path, "start": start, "end": end}
        return list(locations.values())

    def _locate_stamps(self) -> list[dict[str, Any]]:
        """The validated ``symbols`` argument, duplicates dropped, in the given order."""
        value = self.config.get("symbols")
        if value is None:
            return []
        if not isinstance(value, list) or not all(isinstance(item, Mapping) for item in value):
            raise CodeSearchValidationError(
                "CODE symbols must be a list of stamp objects, as locate returns them.",
                param="symbols",
            )
        from cognee.tasks.code_graph.enola import is_enola_id

        stamps: dict[str, dict[str, Any]] = {}
        for item in value:
            stamp = dict(item)
            # A null id is how locate returns a symbol the graph has no enola id
            # for: such a stamp is checked by its four names, like one without.
            if stamp.get("id") is not None:
                if not is_enola_id(stamp["id"]):
                    raise CodeSearchValidationError(
                        "A CODE symbol's id must be an enola fact id (32 hex characters).",
                        param="symbols",
                    )
            elif not all(
                isinstance(stamp.get(field), str) and stamp[field]
                for field in ("repo", "file", "name", "kind")
            ):
                raise CodeSearchValidationError(
                    "CODE symbols need an id, or non-empty repo, file, name and kind strings.",
                    param="symbols",
                )
            for field in _STAMP_TEXT_FIELDS:
                if stamp.get(field) is not None and not isinstance(stamp[field], str):
                    raise CodeSearchValidationError(
                        f"A CODE symbol's {field} must be a string.", param="symbols"
                    )
            stamps[_json_key(stamp)] = stamp
        return list(stamps.values())

    def _capabilities(self, graph: _CodeGraphSnapshot, query: str) -> dict[str, Any]:
        """What this server can do and what this dataset's code graph holds.

        Never raises, also not for a dataset without a code graph (counts are
        then zero). Clients probe it before using the navigation operations.
        """
        symbols = graph.by_type.get("CodeSymbol", set())
        versions = set()
        for repository in graph.repositories.values():
            receipt = _normalize_value(repository.get("last_receipt"))
            version = receipt.get("enola_version") if isinstance(receipt, dict) else None
            if isinstance(version, str) and version:
                versions.add(version)
        return {
            "operation": "capabilities",
            "version": _CAPABILITIES_VERSION,
            "operations": sorted(_OPERATIONS),
            "features": {"docs": bool(graph.documented), "flows": bool(graph.flows)},
            "counts": {
                "nodes": len(graph.nodes),
                "edges": len(graph.edges),
                "symbols": len(symbols),
                "symbols_with_docs": len(graph.documented & symbols),
                "flows": len(graph.flows),
                "repositories": len(graph.repositories),
            },
            "enola_versions": sorted(versions),
            "limits": copy.deepcopy(_LIMITS),
            # The operations that draw a view of their answer, with their views
            # and the bounds of those pictures (request parameters).
            "diagram_views": {
                operation: list(views) for operation, views in sorted(_DIAGRAM_VIEWS.items())
            },
            "diagram_bounds": copy.deepcopy(DIAGRAM_BOUNDS),
        }

    def _search(self, graph: _CodeGraphSnapshot, query: str) -> dict[str, Any]:
        """Rank facts and flows against free text, without embeddings.

        The text is ``text``, ``query`` or ``q``, else the query text. BM25 over
        each fact's qualified name (weight 3), docstring (2) and file path (1),
        and a flow's summary (1), plus a bonus for an exact or short name
        match. ``kinds`` (default symbol, route, flow, module, storage,
        service; "all" for every kind), ``repo``, ``file_prefix`` and
        ``include_tests`` (default false) narrow it; ``limit`` (10, max 50)
        and ``offset`` page it. No match is an empty ``hits`` list.
        """
        text = self._text_arg(query, "text", "query", "q")
        if not text:
            raise CodeSearchValidationError(
                "CODE search requires text or query text.", param="text"
            )
        kinds = self._search_kinds()
        include_tests = self._include_tests()
        limit = self._limit("search", "limit")
        offset = _offset(self.config.get("offset"))
        terms, ranked = self._text_matches(
            graph,
            text,
            kinds=kinds,
            repo=self.config.get("repo") or None,
            file_prefix=str(self.config.get("file_prefix") or ""),
            include_tests=include_tests,
        )
        page = ranked[offset : offset + limit]
        return {
            "operation": "search",
            "query": text,
            "terms": terms,
            "hits": [self._hit(graph, *item) for item in page],
            "total": len(ranked),
            "offset": offset,
            "limit": limit,
            "has_more": offset + len(page) < len(ranked),
        }

    def _neighbors(self, graph: _CodeGraphSnapshot, query: str) -> dict[str, Any]:
        """Every edge of one node, as (relation, direction, neighbour) entries.

        The anchor comes from ``name``, ``id``/``node_id`` or the query text.
        ``direction`` (both; forward lists "out" edges, reverse "in" edges),
        ``relation_types`` and ``kinds`` (neighbour kinds) filter; entries are
        ordered by relation, direction and the stable node order, and paged by
        ``limit`` (50, max 200) and ``offset``. ``flows`` names the flows the
        anchor is the entry, a stage or a route of.
        """
        # Arguments first: a bad one is a usage error whether or not the
        # anchor resolves.
        direction = _direction(self.config.get("direction"), default="both")
        relation_types = self._relation_types()
        kinds = _node_types(self.config.get("kinds"), "kinds")
        limit = self._limit("neighbors", "limit")
        offset = _offset(self.config.get("offset"))
        name = self._identifier_arg("name")
        node_id = self._identifier_arg("id", "node_id")
        repo = self._identifier_arg("repo")
        anchor = graph.resolve(
            name=name or query,
            node_id=node_id,
            repo=repo,
            role="neighbors anchor",
        )

        passes = []
        if direction in {"forward", "both"}:
            passes.append(("out", "target_id", graph.forward.get(anchor, ())))
        if direction in {"reverse", "both"}:
            passes.append(("in", "source_id", graph.reverse.get(anchor, ())))
        entries = []
        for edge_direction, end, edges in passes:
            for edge in edges:
                neighbor_id = edge[end]
                if relation_types is not None and edge["type"] not in relation_types:
                    continue
                if kinds is not None and graph.nodes[neighbor_id].get("type") not in kinds:
                    continue
                entries.append((edge["type"], edge_direction, neighbor_id))
        entries.sort(key=lambda entry: (entry[0], entry[1], graph.node_sort_key(entry[2])))
        page = entries[offset : offset + limit]
        has_more = offset + len(page) < len(entries)
        result: dict[str, Any] = {
            "operation": "neighbors",
            "anchor": graph.fact(anchor, include_relations=False),
            "neighbors": [
                {
                    "relation": relation,
                    "direction": edge_direction,
                    "node": graph.fact(neighbor_id, include_relations=False),
                }
                for relation, edge_direction, neighbor_id in page
            ],
        }
        flows = [
            {"id": flow_id, "name": graph.flows[flow_id].get("name"), "as": role}
            for flow_id, role in graph.flows_by_node.get(anchor, ())
        ]
        if flows:
            result["flows"] = flows
        result.update(
            total=len(entries), offset=offset, limit=limit, has_more=has_more, truncated=has_more
        )
        return result

    def _subgraph(self, graph: _CodeGraphSnapshot, query: str) -> dict[str, Any]:
        """The graph around up to 20 seeds, with every cut reported.

        Seeds come from ``seeds``/``names`` (names), ``seed_ids``/``node_ids``/
        ``ids`` (cognee or enola ids), else the query text. ``depth`` (1, max
        3; ``max_depth`` is an alias), ``direction`` (both), ``relation_types``,
        ``kinds`` (node kinds to include; other nodes are walked through but
        not returned, as in explore), ``max_nodes`` (100, max 500; the seeds
        count towards it), ``max_edges`` (300, max 1000) and ``repo`` shape
        it. Seeds that do not resolve go to ``seeds_missing`` with
        candidates; only when none resolves does the call fail.
        ``truncation_reasons`` lists every cut, in order: max_seeds (over 20
        seeds), max_depth (depth over 3), max_nodes and max_edges (a limit was
        reached).
        """
        limits = _LIMITS["subgraph"]
        requested: list[tuple[str, str]] = []
        for field in ("seeds", "names"):
            requested.extend(
                ("name", value) for value in _as_strings(self.config.get(field), field)
            )
        for field in ("seed_ids", "node_ids", "ids"):
            requested.extend(("id", value) for value in _as_strings(self.config.get(field), field))
        if not requested and query.strip():
            requested.append(("name", query.strip()))
        requested = list(dict.fromkeys(requested))
        if not requested:
            raise CodeSearchValidationError(
                "CODE subgraph requires seeds, seed_ids, or query text.", param="seeds"
            )
        reasons = []
        if len(requested) > limits["seeds"]:
            requested = requested[: limits["seeds"]]
            reasons.append("max_seeds")
        depth_field = "depth" if self.config.get("depth") is not None else "max_depth"
        raw_depth = self.config.get(depth_field)
        depth = _count(
            raw_depth,
            field=depth_field,
            default=limits["depth"]["default"],
            maximum=limits["depth"]["max"],
        )
        if (_int_or_none(raw_depth) or 0) > limits["depth"]["max"]:
            reasons.append("max_depth")
        max_nodes = self._limit("subgraph", "max_nodes")
        max_edges = self._limit("subgraph", "max_edges")
        direction = _direction(self.config.get("direction"), default="both")
        relation_types = self._relation_types()
        kinds = _node_types(self.config.get("kinds"), "kinds") or _node_types(
            self.config.get("node_types")
        )
        repo = self.config.get("repo") or None

        seeds: list[str] = []
        missing: list[tuple[str, str, CodeSeedNotFoundError]] = []
        for seed_kind, value in requested:
            try:
                node_id = graph.resolve(
                    name=value if seed_kind == "name" else None,
                    node_id=value if seed_kind == "id" else None,
                    repo=repo,
                    role="subgraph seed",
                )
            except CodeSeedNotFoundError as error:
                missing.append((value, seed_kind, error))
                continue
            if node_id not in seeds:
                seeds.append(node_id)
        if not seeds:
            codes = {error.error_code for _value, _kind, error in missing}
            raise CodeSeedNotFoundError(
                "; ".join(error.message for _value, _kind, error in missing),
                code="ambiguous" if codes == {"ambiguous"} else "not_found",
                param="seeds",
            )

        # max_nodes counts the seeds too: past it, the later seeds are cut.
        node_limit_reached = len(seeds) > max_nodes
        seeds = seeds[:max_nodes]
        included = {seed: 0 for seed in seeds}
        visited = set(seeds)
        queue = deque((seed, 0) for seed in seeds)
        traversed: dict[tuple[str, str, str], dict[str, Any]] = {}
        edges_considered = 0
        depth_reached = 0
        while queue:
            node_id, node_depth = queue.popleft()
            if node_depth >= depth:
                continue
            for neighbor_id, edge in self._incident_edges(graph, node_id, direction):
                if relation_types is not None and edge["type"] not in relation_types:
                    continue
                edges_considered += 1
                traversed.setdefault((edge["source_id"], edge["target_id"], edge["type"]), edge)
                if neighbor_id in visited:
                    continue
                visited.add(neighbor_id)
                depth_reached = max(depth_reached, node_depth + 1)
                if kinds is not None and graph.nodes[neighbor_id].get("type") not in kinds:
                    queue.append((neighbor_id, node_depth + 1))
                    continue
                if len(included) >= max_nodes:
                    node_limit_reached = True
                    continue
                included[neighbor_id] = node_depth + 1
                queue.append((neighbor_id, node_depth + 1))
        if node_limit_reached:
            reasons.append("max_nodes")

        # Under the edge limit, keep the edges nearest the seeds.
        edges = sorted(
            (
                edge
                for edge in traversed.values()
                if edge["source_id"] in included and edge["target_id"] in included
            ),
            key=lambda edge: (
                max(included[edge["source_id"]], included[edge["target_id"]]),
                graph.edge_sort_key(edge),
            ),
        )
        if len(edges) > max_edges:
            edges = edges[:max_edges]
            reasons.append("max_edges")
        edges.sort(key=graph.edge_sort_key)

        nodes = sorted(
            included, key=lambda node_id: (included[node_id], graph.node_sort_key(node_id))
        )
        return {
            "operation": "subgraph",
            "seeds": [graph.fact(seed, include_relations=False) for seed in seeds],
            "seeds_missing": [
                self._missing_seed(graph, value, seed_kind, error, repo)
                for value, seed_kind, error in missing
            ],
            "nodes": [
                graph.fact(node_id, depth=included[node_id], include_relations=False)
                for node_id in nodes
            ],
            "edges": [graph.edge_payload(edge) for edge in edges],
            "limits": {
                "seeds": limits["seeds"],
                "depth": depth,
                "max_nodes": max_nodes,
                "max_edges": max_edges,
            },
            "truncated": bool(reasons),
            "truncation_reason": reasons[0] if reasons else None,
            "truncation_reasons": reasons,
            "stats": {
                "nodes_visited": len(visited),
                "edges_considered": edges_considered,
                "depth_reached": depth_reached,
            },
        }

    def _missing_seed(
        self,
        graph: _CodeGraphSnapshot,
        value: str,
        seed_kind: str,
        error: CodeSeedNotFoundError,
        repo: str | None,
    ) -> dict[str, Any]:
        """A seed that did not resolve, with up to five nodes it may have meant."""
        if error.error_code == "ambiguous":
            candidates = graph.name_matches(value, repo=repo)
        elif seed_kind == "name":
            # No node name contains the seed; offer what the text search finds.
            _terms, ranked = self._text_matches(
                graph,
                value,
                kinds=set(_FACT_TYPE_BY_KIND.values()),
                repo=repo,
                file_prefix="",
                include_tests=True,
                limit=5,
            )
            candidates = [key for key, _score, _fields in ranked]
        else:
            candidates = []
        return {
            "seed": value,
            "reason": error.error_code,
            "candidates": [
                {
                    "id": node_id,
                    "name": graph.nodes[node_id].get("name"),
                    "kind": _KIND_BY_TYPE[str(graph.nodes[node_id]["type"])],
                    "file": graph.file_of(graph.nodes[node_id]) or None,
                }
                for node_id in candidates[:5]
            ],
        }

    def _flows(self, graph: _CodeGraphSnapshot, query: str) -> dict[str, Any]:
        """Enola's flows: the ways into the program and what each one reaches.

        ``mode`` "list" (the default) ranks them as Enola does (``repo``,
        ``mechanism``, ``include_side`` (false), ``limit`` (20, max 50),
        ``offset``); "show" (the default when ``id``, ``name`` or ``flow`` is
        given) returns one flow with its stages; "through" (the default when
        ``symbol`` or ``through`` is given) lists the flows whose calls reach
        a symbol. A graph without flows raises CodeGraphUnavailableError
        (``feature_unavailable``): they come from Enola's flows.json.
        """
        mode = self.config.get("mode")
        if mode is None:
            if self.config.get("symbol") or self.config.get("through"):
                mode = "through"
            elif self.config.get("id") or self.config.get("name") or self.config.get("flow"):
                mode = "show"
            else:
                mode = "list"
        mode = str(mode).strip().lower()
        if mode not in {"list", "show", "through"}:
            raise CodeSearchValidationError(
                "CODE flows mode must be 'list', 'show', or 'through'.", param="mode"
            )
        # Arguments first, like _neighbors: a bad one is a usage error whether or
        # not this graph has flows. The "no flows" miss below is softened into a
        # per-dataset miss, which would otherwise hide the caller's mistake.
        repo = self._identifier_arg("repo")
        if mode == "list":
            mechanisms = set(_as_strings(self.config.get("mechanism"), "mechanism"))
            include_side = bool(
                _optional_bool(self.config.get("include_side"), field="include_side")
            )
            limit = self._limit("flows", "limit")
            offset = _offset(self.config.get("offset"))
        elif mode == "show":
            self._identifier_arg("id")
            self._identifier_arg("name", "flow")
        else:
            self._identifier_arg("symbol", "through", "name")
            self._identifier_arg("id")
        if not graph.flows:
            if not graph.nodes:
                raise CodeGraphUnavailableError(_NO_CODE_GRAPH_MESSAGE)
            raise CodeGraphUnavailableError(
                _NO_FLOWS_MESSAGE, code="feature_unavailable", param="operation"
            )
        if mode == "show":
            flow_id = self._resolve_flow(graph, query)
            return {"operation": "flows", "mode": "show", "flow": graph.flow_detail(flow_id)}
        if mode == "through":
            return self._flows_through(graph, query)

        matched = []
        for flow_id in graph.flow_order:
            flow = graph.flows[flow_id]
            properties = graph.properties_of(flow)
            if repo and flow.get("repo") != repo:
                continue
            if mechanisms and properties.get("mechanism") not in mechanisms:
                continue
            if not include_side and properties.get("side") is True:
                continue
            matched.append(flow_id)
        page = matched[offset : offset + limit]
        return {
            "operation": "flows",
            "mode": "list",
            "flows": [graph.flow_summary(flow_id) for flow_id in page],
            "total": len(matched),
            "offset": offset,
            "limit": limit,
            "has_more": offset + len(page) < len(matched),
        }

    def _resolve_flow(self, graph: _CodeGraphSnapshot, query: str) -> str:
        """A flow by cognee or Enola id, else by name: exact, then suffix, then substring."""
        repo = self._identifier_arg("repo")
        raw_id = self._identifier_arg("id")
        if raw_id:
            flow_id = raw_id
            if flow_id not in graph.flows:
                flow_id = graph.flow_by_enola_id.get(flow_id, flow_id)
            if flow_id not in graph.flows or (repo and graph.flows[flow_id].get("repo") != repo):
                raise CodeSeedNotFoundError(
                    f"CODE could not resolve flow id {str(raw_id)!r}.", param="id"
                )
            return flow_id

        term = (self._identifier_arg("name", "flow") or query or "").strip()
        if not term:
            raise CodeSearchValidationError(
                "CODE flows show requires a flow id or name.", param="name"
            )
        lowered = term.casefold()
        tiers: dict[int, list[str]] = defaultdict(list)
        for flow_id in graph.flow_order:
            flow = graph.flows[flow_id]
            if repo and flow.get("repo") != repo:
                continue
            name = str(flow.get("name") or "").casefold()
            if name == lowered:
                tiers[3].append(flow_id)
            elif name.endswith(lowered):
                tiers[2].append(flow_id)
            elif lowered in name:
                tiers[1].append(flow_id)
        for tier in (3, 2, 1):
            matches = tiers.get(tier, [])
            if len(matches) == 1:
                return matches[0]
            if matches:
                choices = ", ".join(
                    f"{graph.flows[flow_id].get('name')} "
                    f"[repo={graph.flows[flow_id].get('repo') or '-'}, id={flow_id}]"
                    for flow_id in matches[:10]
                )
                raise CodeSeedNotFoundError(
                    f"CODE flow name {term!r} is ambiguous; use an exact id or repo. "
                    f"Candidates: {choices}",
                    code="ambiguous",
                    param="name",
                )
        raise CodeSeedNotFoundError(f"CODE could not resolve flow name {term!r}.", param="name")

    def _flows_through(self, graph: _CodeGraphSnapshot, query: str) -> dict[str, Any]:
        symbol = graph.resolve(
            name=self._identifier_arg("symbol", "through", "name") or query,
            node_id=self._identifier_arg("id"),
            repo=self._identifier_arg("repo"),
            role="flows symbol",
        )
        reached, truncated = graph.calls_reach(symbol)
        found = graph.flows_reaching(symbol, reached)
        ordered = sorted(
            found, key=lambda flow_id: (found[flow_id][1], graph.flow_rank_key(flow_id))
        )
        flows = [
            {
                **graph.flow_summary(flow_id),
                "via": found[flow_id][0],
                "distance": found[flow_id][1],
            }
            for flow_id in ordered
        ]
        return {
            "operation": "flows",
            "mode": "through",
            "symbol": graph.fact(symbol, include_relations=False),
            "flows": flows,
            "total": len(flows),
            "truncated": truncated,
        }

    def _hubs(self, graph: _CodeGraphSnapshot, query: str) -> dict[str, Any]:
        """The most connected nodes: a starting point when no name is known.

        ``kinds`` (default symbol), ``direction`` (both; forward counts
        out-degree, reverse in-degree), ``relation_types`` (default every
        relation except part_of, declares and evidences), ``repo``,
        ``file_prefix``, ``include_tests`` (false: test code is neither listed
        nor counted in a degree, so a function called from many tests is not a
        hub for it) and ``limit`` (20, max 100). Ordered by degree, then the
        stable node order.
        """
        kinds = _node_types(self.config.get("kinds"), "kinds") or {"CodeSymbol"}
        direction = _direction(self.config.get("direction"), default="both")
        relation_types = self._relation_types()
        repo = self.config.get("repo") or None
        file_prefix = str(self.config.get("file_prefix") or "")
        include_tests = self._include_tests()
        limit = self._limit("hubs", "limit")

        def counted(edges: Iterable[Mapping[str, Any]], end: str) -> int:
            return sum(
                1
                for edge in edges
                if (
                    edge["type"] in relation_types
                    if relation_types is not None
                    else edge["type"] not in _CONTAINMENT_EDGE_TYPES
                )
                and (include_tests or edge[end] not in graph.test_nodes)
            )

        ranked = []
        for node_type in kinds:
            for node_id in graph.by_type.get(node_type, ()):
                node = graph.nodes[node_id]
                if repo and node.get("repo") != repo:
                    continue
                if file_prefix and not graph.file_of(node).startswith(file_prefix):
                    continue
                if not include_tests and graph.is_test(node_id):
                    continue
                in_degree = counted(graph.reverse.get(node_id, ()), "source_id")
                out_degree = counted(graph.forward.get(node_id, ()), "target_id")
                degree = {
                    "both": in_degree + out_degree,
                    "forward": out_degree,
                    "reverse": in_degree,
                }[direction]
                if degree:
                    ranked.append((degree, in_degree, out_degree, node_id))
        ranked.sort(key=lambda item: (-item[0], graph.node_sort_key(item[3])))
        return {
            "operation": "hubs",
            "hubs": [
                {
                    **graph.fact(node_id, include_relations=False),
                    "degree": degree,
                    "in_degree": in_degree,
                    "out_degree": out_degree,
                }
                for degree, in_degree, out_degree, node_id in ranked[:limit]
            ],
            "total": len(ranked),
            "limit": limit,
        }

    def _ask(self, graph: _CodeGraphSnapshot, query: str) -> dict[str, Any]:
        """Evidence for a natural-language question about the code, with citations.

        The question is ``question`` or ``text``, else the query text. It is
        searched like ``search`` (``kinds``, ``repo``, ``include_tests``) for
        ``max_seeds`` x 4 hits; the first ``max_seeds`` (5, max 10) fact hits
        are the seeds and flow hits are matched flows. Up to three flows
        follow (matched ones and those whose calls reach the seeds, ranked by
        seeds reached, best seed score, then rank), then the seeds' one-hop
        neighbourhood (callers, callees, route links, the rest; test code only
        with ``include_tests``; ``max_nodes`` (60, max 200) caps it, seeds
        included), then file:line citations (``max_citations``, 25, max 60)
        and a coverage block naming what the graph could not see. Its
        ``seeds`` counts the seeds that can carry a docstring (Enola writes one
        on symbols; a seed of another kind counts when it has one) and
        ``seeds_with_docs`` those that do. Nothing here is written by a model.
        """
        question = self._text_arg(query, "question", "text")
        if not question:
            raise CodeSearchValidationError(
                "CODE ask requires a question or query text.", param="question"
            )
        max_seeds = self._limit("ask", "max_seeds")
        max_nodes = self._limit("ask", "max_nodes")
        max_citations = self._limit("ask", "max_citations")
        repo = self.config.get("repo") or None
        kinds = self._search_kinds()
        include_tests = self._include_tests()
        if not graph.nodes:
            raise CodeGraphUnavailableError(_NO_CODE_GRAPH_MESSAGE)

        terms, ranked = self._text_matches(
            graph,
            question,
            kinds=kinds,
            repo=repo,
            file_prefix=str(self.config.get("file_prefix") or ""),
            include_tests=include_tests,
            limit=max_seeds * 4,
        )
        seed_hits = [item for item in ranked if item[0] in graph.nodes][:max_seeds]
        flow_hits = [item for item in ranked if item[0] in graph.flows]
        seeds = [key for key, _score, _fields in seed_hits]
        documentable = [
            seed
            for seed in seeds
            if seed in graph.documented or graph.nodes[seed].get("type") == "CodeSymbol"
        ]

        flows = self._ask_flows(graph, seed_hits, flow_hits)
        nodes, edges, links, neighborhood_cut = self._ask_neighborhood(
            graph, seeds, max_nodes, include_tests=include_tests
        )
        citations, citations_cut = self._ask_citations(graph, seeds, flows, links, max_citations)

        unresolved = [
            value
            for value in (_int_or_none(flow["metrics"].get("unresolved_calls")) for flow in flows)
            if value is not None
        ]
        unresolved_calls = sum(unresolved) if unresolved else None
        flow_cut = any(flow["metrics"].get("truncated") is True for flow in flows)
        truncated = neighborhood_cut or citations_cut or flow_cut

        notes = []
        if not ranked:
            notes.append(
                f"No symbol, route or flow matched these terms: {', '.join(terms) or '(none)'}. "
                "Try an exact identifier with neighbors, or grep."
            )
        if not graph.documented:
            notes.append("This snapshot has no docstrings, so matching used names and paths only.")
        if not graph.flows:
            notes.append("This snapshot has no flows, so entry points were not traced.")
        if unresolved_calls:
            notes.append(
                f"{unresolved_calls} calls in these flows go to code outside the graph "
                "(libraries or callees the extractor could not resolve)."
            )
        if neighborhood_cut:
            notes.append(
                f"The neighbourhood was cut at {max_nodes} nodes; use subgraph or neighbors "
                "to see more."
            )
        if citations_cut:
            notes.append(f"Citations were cut at {max_citations}.")

        return {
            "operation": "ask",
            "question": question,
            "terms": terms,
            "seeds": [self._hit(graph, *item) for item in seed_hits],
            "flows": flows,
            "neighborhood": {"nodes": nodes, "edges": edges},
            "citations": citations,
            "coverage": {
                "code_graph": True,
                "docs_present": bool(graph.documented),
                "seeds_with_docs": sum(1 for seed in documentable if seed in graph.documented),
                "seeds": len(documentable),
                "flows_present": bool(graph.flows),
                "unresolved_calls": unresolved_calls,
                "truncated": truncated,
                "notes": notes,
            },
            "next": self._ask_next(graph, question, seeds, flows, repo),
            "truncated": truncated,
        }

    @staticmethod
    def _ask_flows(
        graph: _CodeGraphSnapshot,
        seed_hits: list[tuple[str, float, tuple[str, ...]]],
        flow_hits: list[tuple[str, float, tuple[str, ...]]],
    ) -> list[dict[str, Any]]:
        """The matched flows plus the flows through the seeds, best three in show shape."""
        if not graph.flows:
            return []
        reaches: dict[str, list[str]] = {flow_id: [] for flow_id, _score, _fields in flow_hits}
        best: dict[str, float] = {flow_id: score for flow_id, score, _fields in flow_hits}
        for seed, score, _fields in seed_hits:
            reached, _truncated = graph.calls_reach(seed)
            for flow_id in graph.flows_reaching(seed, reached):
                reaches.setdefault(flow_id, []).append(seed)
                best[flow_id] = max(best.get(flow_id, 0.0), score)
        chosen = sorted(
            reaches,
            key=lambda flow_id: (
                -len(reaches[flow_id]),
                -best[flow_id],
                graph.flow_rank_key(flow_id),
            ),
        )[:_ASK_MAX_FLOWS]
        flows = []
        for flow_id in chosen:
            flow = graph.flow_detail(flow_id)
            flow["seeds_reached"] = [graph.nodes[seed].get("name") for seed in reaches[flow_id]]
            flows.append(flow)
        return flows

    @staticmethod
    def _seed_links(
        graph: _CodeGraphSnapshot, seed: str, *, include_tests: bool
    ) -> list[tuple[str, str, str]]:
        """A seed's neighbours as (node, role, relation), most telling first.

        Callers, then callees, then route links (handled_by and the client
        route edges, or any edge to a route), then every other relation
        except containment. Test code is left out unless include_tests.
        """
        callers, callees, routes, others = [], [], [], []
        for role_if_call, end, edges in (
            ("caller", "source_id", graph.reverse.get(seed, ())),
            ("callee", "target_id", graph.forward.get(seed, ())),
        ):
            for edge in edges:
                if edge["type"] in _CONTAINMENT_EDGE_TYPES:
                    continue
                neighbor_id = edge[end]
                if not include_tests and neighbor_id in graph.test_nodes:
                    continue
                if edge["type"] == "calls":
                    (callers if role_if_call == "caller" else callees).append(
                        (neighbor_id, role_if_call, "calls")
                    )
                elif (
                    edge["type"] in _ROUTE_EDGE_TYPES
                    or graph.nodes[neighbor_id].get("type") == "ApiEndpoint"
                ):
                    routes.append((neighbor_id, "neighbor", edge["type"]))
                else:
                    others.append((neighbor_id, "neighbor", edge["type"]))
        return callers + callees + routes + others

    def _ask_neighborhood(
        self,
        graph: _CodeGraphSnapshot,
        seeds: list[str],
        max_nodes: int,
        *,
        include_tests: bool,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, tuple[str, str, str]], bool]:
        """One hop around the seeds: (nodes, edges, links, cut).

        Seeds take turns adding their next neighbour, so ``max_nodes`` is
        shared fairly; it counts the seeds too, and past it the later seeds
        are cut. ``links`` maps every added neighbour to the (seed, role,
        relation) that brought it in, for its citation.
        """
        cut = len(seeds) > max_nodes
        seeds = seeds[:max_nodes]
        included = {seed: "seed" for seed in seeds}
        links: dict[str, tuple[str, str, str]] = {}
        queues = [self._seed_links(graph, seed, include_tests=include_tests) for seed in seeds]
        cursors = [0] * len(seeds)
        progressed = True
        while progressed and not cut:
            progressed = False
            for position, seed in enumerate(seeds):
                queue = queues[position]
                while cursors[position] < len(queue) and queue[cursors[position]][0] in included:
                    cursors[position] += 1
                if cursors[position] == len(queue):
                    continue
                if len(included) >= max_nodes:
                    cut = True
                    break
                neighbor_id, role, relation = queue[cursors[position]]
                cursors[position] += 1
                included[neighbor_id] = role
                links[neighbor_id] = (seed, role, relation)
                progressed = True

        nodes = []
        for node_id, role in included.items():
            fact = graph.fact(node_id, depth=0 if role == "seed" else 1, include_relations=False)
            fact["role"] = role
            nodes.append(fact)
        edges: dict[tuple[str, str, str], dict[str, Any]] = {}
        for seed in seeds:
            for neighbor_id, edge in self._incident_edges(graph, seed, "both"):
                if edge["type"] not in _CONTAINMENT_EDGE_TYPES and neighbor_id in included:
                    edges.setdefault((edge["source_id"], edge["target_id"], edge["type"]), edge)
        ordered_edges = sorted(edges.values(), key=graph.edge_sort_key)
        return nodes, [graph.edge_payload(edge) for edge in ordered_edges], links, cut

    @staticmethod
    def _ask_citations(
        graph: _CodeGraphSnapshot,
        seeds: list[str],
        flows: list[dict[str, Any]],
        links: Mapping[str, tuple[str, str, str]],
        max_citations: int,
    ) -> tuple[list[dict[str, Any]], bool]:
        """What to read before answering: seeds, flow entries and stages, then neighbours.

        One citation per node (the first reason wins), only for nodes with a
        file, at most ``max_citations``; returns (citations, cut).
        """
        citations: list[dict[str, Any]] = []
        seen: set[Any] = set()
        cut = False

        def add(key: Any, why: str, **fields: Any) -> None:
            nonlocal cut
            if not fields["file"] or key in seen:
                return
            if len(citations) >= max_citations:
                cut = True
                return
            seen.add(key)
            citation = {name: fields[name] for name in ("node_id", "kind", "name", "file")}
            for name in ("line", "end_line"):
                if fields[name] is not None:
                    citation[name] = fields[name]
            line = fields["line"]
            citation["cite"] = f"{fields['file']}:{line}" if line is not None else fields["file"]
            if fields["doc"]:
                citation["doc"] = fields["doc"]
            citation["why"] = why
            citations.append(citation)

        def add_node(node_id: str, why: str) -> None:
            node = graph.nodes[node_id]
            add(
                node_id,
                why,
                node_id=node_id,
                kind=_KIND_BY_TYPE[str(node["type"])],
                name=node.get("name"),
                file=graph.file_of(node),
                line=node.get("line"),
                end_line=node.get("end_line"),
                doc=graph.doc_of(node),
            )

        def add_ref(ref: Mapping[str, Any], why: str) -> None:
            if ref.get("node_id") in graph.nodes:
                add_node(ref["node_id"], why)
                return
            # Enola names a symbol the graph does not hold; its file and line
            # still say where to read.
            add(
                ("ref", ref.get("file"), ref.get("line"), ref.get("name")),
                why,
                node_id=None,
                kind="symbol",
                name=ref.get("name"),
                file=ref.get("file"),
                line=ref.get("line"),
                end_line=None,
                doc=ref.get("doc"),
            )

        for seed in seeds:
            add_node(seed, "seed")
        for flow in flows:
            add_ref(flow["entry"], f"entry of flow {flow['name']}")
        for flow in flows:
            for position, stage in enumerate(flow["stages"], 1):
                add_ref(stage, f"stage {stage.get('order') or position} of flow {flow['name']}")
        seed_names = {seed: graph.nodes[seed].get("name") for seed in seeds}
        for node_id, (seed, role, _relation) in links.items():
            if role == "caller":
                add_node(node_id, f"calls {seed_names[seed]}")
            elif role == "callee":
                add_node(node_id, f"called by {seed_names[seed]}")
        for node_id, (seed, role, relation) in links.items():
            if role == "neighbor":
                add_node(node_id, f"linked to {seed_names[seed]} by {relation}")
        return citations, cut

    @staticmethod
    def _ask_next(
        graph: _CodeGraphSnapshot,
        question: str,
        seeds: list[str],
        flows: list[dict[str, Any]],
        repo: str | None,
    ) -> list[dict[str, Any]]:
        """Two to four follow-up code_query calls that widen what ask returned."""
        steps: list[dict[str, Any]] = []
        if flows:
            steps.append(
                {
                    "code_query": {"operation": "flows", "mode": "show", "id": flows[0]["id"]},
                    "why": f"Every stage of flow {flows[0]['name']}.",
                }
            )
        if seeds:
            steps.append(
                {
                    "code_query": {"operation": "neighbors", "id": seeds[0]},
                    "why": f"Every caller, callee and other link of {graph.nodes[seeds[0]].get('name')}.",
                }
            )
            steps.append(
                {
                    "code_query": {"operation": "subgraph", "seed_ids": seeds[:3], "depth": 2},
                    "why": "The graph two hops around the top seeds.",
                }
            )
            return steps
        scope = {"repo": repo} if repo else {}
        if graph.flows and not flows:
            steps.append(
                {
                    "code_query": {"operation": "flows", **scope},
                    "why": "The entry points this snapshot traced, ranked by what they reach.",
                }
            )
        steps.append(
            {
                "code_query": {"operation": "hubs", **scope},
                "why": "The most connected symbols, a place to start when no name matched.",
            }
        )
        if len(steps) < 2:
            steps.append(
                {
                    "code_query": {
                        "operation": "search",
                        "text": question,
                        "kinds": "all",
                        "include_tests": True,
                        **scope,
                    },
                    "why": "The same terms over every kind, test code included.",
                }
            )
        return steps


async def code_graph_snapshot() -> _CodeGraphSnapshot:
    """The code graph of the dataset in context, as the CODE operations read it.

    The snapshot the operations share (cached per dataset), for code outside a
    search that needs the graph's own indexes: name lookup, declarations, the
    text index. Read-only.
    """
    return await CodeRetriever(config={"operation": "capabilities"})._snapshot()
