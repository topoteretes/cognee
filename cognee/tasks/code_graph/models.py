from typing import Any

from pydantic import Field

from cognee.infrastructure.engine.models.DataPoint import DataPoint


class CodeRepository(DataPoint):
    """The repository an enola snapshot was extracted from.

    last_snapshot_id records the enola snapshot identity of the last fully
    loaded (and swept) ingestion; extract_code_graph skips re-loading when the
    current snapshot carries the same id. It is stamped only after a load
    completes, so a crashed run can never be mistaken for an up-to-date one.
    last_mapping_version records the CODE_GRAPH_MAPPING_VERSION that load ran
    with: an unchanged snapshot mapped by an older cognee is loaded again.
    """

    name: str
    path: str
    last_snapshot_id: str | None = None
    last_mapping_version: int | None = None
    last_delta: dict | None = None
    # Projection of the snapshot's receipt.json (format_version, enola version,
    # git provenance, counts and the extraction-quality block) stamped with
    # the snapshot id, so SearchType.CODE's delta operation can report how the
    # graph was produced and how complete the extraction was.
    last_receipt: dict | None = None
    # The relations of the last loaded snapshot that edge resolution could not
    # tie to one fact, by cause and relation kind (see
    # ``_SnapshotScan.count_relation_gap``): ``{"unresolved": {<relation>: n},
    # "ambiguous": {...}, "ambiguous_kept": {...}, "malformed": n}``. Replaced
    # by each load; None on a node an older mapping wrote. SearchType.CODE's
    # test_plan and review report it under ``blind_spots``.
    last_relation_gaps: dict | None = None
    # Where cognee keeps the facts.jsonl of last_snapshot_id for this
    # repository (see kept_snapshot.py), stamped with the snapshot id: what
    # SearchType.CODE's locate has enola check stamps against. None for a
    # load outside a dataset, which keeps no copy.
    snapshot_facts: str | None = None
    metadata: dict = {"index_fields": ["name"]}


class CodeReview(DataPoint):
    """The latest ``enola check`` verdict of a repository (see ``review.py``).

    One node per repository, replaced by each check, linked to its
    CodeRepository node by a ``reviews`` edge and owned by the repository's
    Data row, so ``forget()`` removes it with the repository. It is no enola
    fact: a reload of the code graph neither rewrites nor sweeps it.

    ``graph_snapshot_id`` is the snapshot the code graph held when the check
    ran; the working tree the verdict grades may be newer than that graph.
    ``rule_files_changed`` lists the files that decide the grade
    (``enola-intent.yaml``, ``mcp-arch.yaml``, ``enola/constraints/``) that
    the graded change itself touches.
    """

    name: str
    repo: str
    base: str
    base_commit: str
    reviewed_at: str
    enola_version: str
    exit_code: int
    graph_snapshot_id: str
    rule_files_changed: list[str]
    verdict: dict
    metadata: dict = {"index_fields": []}


class CodeRuleProposals(DataPoint):
    """The latest ``enola constraints mine`` report of a repository (see ``rules.py``).

    One node per repository, replaced by each mining run, linked to its
    CodeRepository node by a ``proposes_rules`` edge and owned by the
    repository's Data row, like CodeReview. ``candidates`` and ``suppressed``
    are enola's own records of those types, ``report`` its ``mining-report``
    header (the floors the run mined with). ``graph_snapshot_id`` is the
    snapshot the code graph held when the candidates were mined.
    """

    name: str
    repo: str
    mined_at: str
    enola_version: str
    graph_snapshot_id: str
    report: dict
    candidates: list[dict]
    suppressed: list[dict]
    metadata: dict = {"index_fields": []}


class CodeRulePlan(DataPoint):
    """The latest ``enola plan`` answer for a repository's paths (see ``rules.py``).

    One node per repository, replaced by each ``plan`` of paths, linked to its
    CodeRepository node by a ``plans_rules`` edge and owned by the repository's
    Data row. ``files`` maps each planned path to enola's answer for it: the
    components the path belongs to with the declared rules that govern each.
    enola read the rules from the declaration files of the working tree at
    ``planned_at``; ``graph_snapshot_id`` is the code graph loaded then, and
    ``snapshot`` enola's own note on the snapshot it read for the rest.
    """

    name: str
    repo: str
    planned_at: str
    enola_version: str
    graph_snapshot_id: str
    constraints_declared: bool
    snapshot: dict
    files: dict[str, dict]
    metadata: dict = {"index_fields": []}


class CodeRevision(DataPoint):
    """One index that changed a repository's code graph (see ``history.py``).

    One node per recorded revision, never replaced or pruned, linked to its
    CodeRepository node by a ``revision_of`` edge and owned by the repository's
    Data row, so ``forget()`` removes it with the repository. It is no enola
    fact: a reload of the code graph neither rewrites nor sweeps it.

    ``snapshot_id`` is the enola snapshot the load stored and
    ``previous_snapshot_id`` the one the graph held before it (None for a
    baseline). ``git_commit``, ``git_ref`` and ``git_dirty`` are the indexed
    tree's, as enola's receipt gives them (None outside git). ``baseline``
    marks a revision whose change list was not recorded: the first index of a
    repository, or the first after a load that did not complete; ``summary``
    then counts the graph's facts by kind and ``changes`` is empty.

    Otherwise ``changes`` holds what the revision did, every fact named by its
    enola id (never by cognee's node id, so a changed mapping is no change):
    ``facts`` maps each id the record mentions to ``[repo, kind, name, file]``;
    ``added`` and ``removed`` list ids; ``changed`` maps an id to what changed
    (``body``: enola's ``body_hash``; ``props``: another property; a moved line
    alone is no change); ``moved`` lists ``[from_id, to_id]`` pairs, a removed
    and an added symbol with one body and one bare name; ``edges_added`` and
    ``edges_removed`` list ``[source_id, relation, target_id]`` between facts
    that carry an id; ``findings_added`` and ``findings_removed`` list insight
    titles (an insight has no enola id). ``summary`` counts all of it.
    """

    name: str
    repo: str
    snapshot_id: str
    previous_snapshot_id: str | None = None
    indexed_at: str
    enola_version: str | None = None
    extractor_version: str | None = None
    mapping_version: int
    git_commit: str | None = None
    git_ref: str | None = None
    git_dirty: bool | None = None
    baseline: bool
    summary: dict
    changes: dict
    metadata: dict = {"index_fields": []}


class CodeGraphEntity(DataPoint):
    """Common shape of every enola fact mapped into the graph.

    fact_hash fingerprints the derived fields, so re-ingestion can write only
    the facts whose content actually changed (delta writes).

    enola_id is the writer's own fact identity (32 hex chars over repo, kind,
    name and file; enola >= 0.4.10). Cognee's node identity is the same four
    values (see fact_node_id), so a node stands for one enola id. Facts that
    share an id share the node, which keeps the first one's content.
    Historical snapshots carry no enola_id.

    doc is the comment the author wrote on the symbol (enola's descriptive
    ``doc`` prop: the first paragraph, cut near 300 bytes), set only when the
    extractor read one; it is also the description.
    """

    name: str
    kind: str
    file_path: str | None = None
    line: int | None = None
    end_line: int | None = None
    repo: str | None = None
    enola_id: str | None = None
    description: str | None = None
    doc: str | None = None
    fact_properties: dict[str, Any] = Field(default_factory=dict)
    fact_hash: str | None = None
    part_of: CodeRepository | None = None
    metadata: dict = {"index_fields": ["name"]}


class CodeModule(CodeGraphEntity):
    """A module/package (enola fact kind: module)."""


class CodeSymbol(CodeGraphEntity):
    """A code symbol (enola fact kind: symbol).

    symbol_kind is one of the contract values function, method, getter, struct,
    interface, type, class, variable, constant, enum — plus descriptive values
    newer extractors add (e.g. document/section for markdown pages).

    body_hash, inner_hash and decl_hash are enola's versions of the symbol's
    source text (the props of those names), each set only when the extractor
    gave one: the whole declaration, the code after its signature, and its
    signature (written only on declarations that share their id). With
    ``enola_id`` they are the stamp SearchType.CODE's ``locate`` operation
    returns for a symbol and checks later.

    declarations is set only when several facts share this node (overloads, a
    getter and setter, ``#[cfg]`` variants in one file): every one of them, the
    node's own first, keyed by its line as text, each ``{"line", "end_line",
    "symbol_kind", "body_hash", "inner_hash", "decl_hash"}``.
    """

    symbol_kind: str | None = None
    body_hash: str | None = None
    inner_hash: str | None = None
    decl_hash: str | None = None
    declarations: dict[str, dict] | None = None


class ApiEndpoint(CodeGraphEntity):
    """An API route (enola fact kind: route)."""


class StorageResource(CodeGraphEntity):
    """A storage resource such as a table or bucket (enola fact kind: storage)."""


class ExternalDependency(CodeGraphEntity):
    """An external dependency (enola fact kind: dependency)."""


class CodeService(CodeGraphEntity):
    """A deployable service (enola fact kind: service)."""


class CodeTestReference(CodeGraphEntity):
    """A test-to-symbol reference (enola fact kind: test_ref)."""


class CodeFileReference(CodeGraphEntity):
    """A file-level reference (enola fact kind: file_ref)."""


class CodeInsight(CodeGraphEntity):
    """An architecture finding from an enola explainer (synthesized kind: insight).

    enola explainers (cycles, layers, hotspots, god-class, dependency-depth,
    exported-surface, complexity-outliers, dead-methods, unused-routes, ...)
    emit these into insights.json. Each insight is linked to the facts it
    cites via ``evidences`` edges (resolved through the evidence's ``fact_id``
    when the writer supplied one). The explainer name, confidence, the
    machine-readable ``metrics`` block and the ``informational`` flag live in
    fact_properties.
    """


class CodeFlow(CodeGraphEntity):
    """A way into the program and the code its calls reach (synthesized kind: flow).

    enola's flows renderer ranks the entry points (a served route's handler,
    a ``main``, a symbol a framework invokes) by what the calls from each
    reach, and writes them to flows.json. Each flow is linked to its entry
    symbol (``flow_entry``), its stages (``flow_stage``) and the routes it
    serves (``flow_route``), resolved through the writer's fact ids when
    present. Mechanism, rank, metrics, modules, the ``side`` flag and the
    entry/stage/route refs live in fact_properties; the summary prose is also
    the description. file_path and line are the entry's.
    """


class CodeIntent(CodeGraphEntity):
    """Architecture declared in enola-intent.yaml, not measured from source (kind: intent).

    intent_kind (service, seam/consumes, layer, claim, page, ...) and the
    declaration file live in fact_properties.
    """


class CodeExtractionAccount(CodeGraphEntity):
    """An extractor's own coverage account for one repo (kind: extraction).

    Named ``<extractor>:<account>`` (e.g. ``ruby:calls``); carries the
    extractor, language, edge_coverage and unresolved_* counters, so a thin
    graph can be told apart from a thin extraction.
    """


class CodeAssociation(CodeGraphEntity):
    """A framework model relationship such as Rails has_many/belongs_to (kind: association).

    Named ``Model#macro`` (or ``Child<Parent`` for an STI chain); model, macro,
    target and through live in fact_properties.
    """


class CodeLintFinding(CodeGraphEntity):
    """A finding an external linter reported through enola's provider seam (kind: lint)."""
