"""Where in a repository's code graph a memory-file statement belongs.

For each statement the research collects candidate anchors, each with the evidence
that produced it, strongest first:

- ``explicit_path``: a file path in the text (``mentioned_files``) or a directory
  written with ``/`` that the graph holds;
- ``explicit_symbol``: a code-like token (a code span, ``Name.member``, ``name()``,
  ``CamelCase``, ``snake_case``) that is a symbol's or module's name: its whole
  qualified name, else the end of one from a ``.`` or ``/`` on;
- ``searched``: no symbol was named, so the statement is searched with the CODE
  retriever's own text index (BM25 over names split into words, doc text
  and file paths), inside the files the statement names when it names any, else inside
  the directory the memory file governs;
- ``scope``: the directory the memory file governs by where it lies
  (``shop/pricing/AGENTS.md``) or by its ``globs`` front matter, and what a heading
  above the statement names.

An explicit reference that names one file, module or symbol is accepted as it is. A
name several symbols carry is ambiguous: those in a file the statement names are
accepted, and when it names none of their files all of them are offered to the judge.
Searched and heading candidates are only ever offered. An explicit reference the graph
does not hold is ``unresolved`` (a path whose extension the graph has files of; a code
span ``Owner.member`` whose owner the graph holds); nothing is anchored to it.

Nothing here calls a model, and nothing builds an index: names are looked up in the
snapshot, text is searched through ``CodeRetriever._text_matches``.
"""

import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from cognee.infrastructure.session.coding_turns import turn_symbols
from cognee.modules.retrieval.code_retriever import (
    CodeGraphUnavailableError,
    CodeRetriever,
    CodeSearchValidationError,
    _symbol_declarations,
)
from cognee.modules.session_distillation.lesson_store import mentioned_files

from .split import SplitFile, Statement, normalize_path

EXPLICIT_PATH = "explicit_path"
EXPLICIT_SYMBOL = "explicit_symbol"
SEARCHED = "searched"
SCOPE = "scope"

_ANCHOR_TYPES = {"CodeSymbol": "symbol", "CodeModule": "module"}
# Directories that hold memory files without scoping them: ``.cursor/rules/x.mdc``
# and ``docs/MEMORY.md`` speak about the directory above.
_MEMORY_DIRECTORIES = {".cursor", "rules", ".github", ".claude", "docs", "memory", "memories"}
_SELF_NAMES = {"self", "cls", "this"}

_IDENTIFIER = r"[A-Za-z_][A-Za-z0-9_]*"
_TOKEN = re.compile(rf"(?<![\w./:-]){_IDENTIFIER}(?:(?:\.|/|::){_IDENTIFIER})*(?:\(\))?")
_CODE_SPAN = re.compile(r"`([^`\n]+)`")
_URL = re.compile(r"(?:https?://|www\.)\S+")
_CODE_LIKE = re.compile(
    r"(?:.*(?:\.|/|::).*|.*\(\)|[A-Z][a-z0-9]+(?:[A-Z][a-z0-9]*)+|_*[A-Za-z0-9]+(?:_[A-Za-z0-9]+)+)"
)
_SEPARATOR = re.compile(r"::|[/.]")


@dataclass(frozen=True, slots=True)
class Candidate:
    """One place in the graph a statement may be about.

    ``kind`` is ``symbol``, ``module``, ``file`` or ``scope`` (a directory or file the
    statement falls under); ``node_id`` is the graph node of a symbol or module, else None. ``matched`` is the text that produced it: the
    token as written, or the search terms. ``ambiguous`` marks a name several carry.
    """

    kind: str
    name: str
    file: str
    evidence: str
    matched: str
    node_id: str | None = None
    symbol_kind: str | None = None
    doc: str | None = None
    ambiguous: bool = False
    score: float | None = None

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.kind, self.name, self.file)


@dataclass(slots=True)
class StatementResearch:
    """What the research found for one statement.

    ``accepted`` need no judgement. ``offered`` are for the judge to choose among;
    ``omitted`` counts the searched candidates past ``max_candidates``. ``scope`` are the
    directories and files the statement falls under, ``files`` the paths it names as it
    writes them when the graph does not cover that kind of file. ``unknown`` are the
    code spans that name nothing in the graph and have no owner in it: a symbol that is
    gone, or a parameter, command or library name; only the judge can tell.
    """

    accepted: list[Candidate] = field(default_factory=list)
    offered: list[Candidate] = field(default_factory=list)
    unresolved: list[dict[str, str]] = field(default_factory=list)
    scope: list[Candidate] = field(default_factory=list)
    files: list[str] = field(default_factory=list)
    unknown: list[str] = field(default_factory=list)
    omitted: int = 0


def _dotted(name: str) -> str:
    return _SEPARATOR.sub(".", name).strip(".").casefold()


def code_tokens(text: str, paths: list[str]) -> list[tuple[str, bool]]:
    """The code-like tokens of a text, in order, each with whether it stood in a code span.

    A code span that is one token counts whatever it looks like (``cancel``). Elsewhere
    a token counts when it is qualified (``a.b``, ``a/b``, ``a::b``), a call
    (``name()``), CamelCase or snake_case. ``paths`` (the file names of the text) and
    URLs are not tokens.
    """
    cleaned = _URL.sub(" ", text)
    for name in sorted(paths, key=len, reverse=True):
        cleaned = cleaned.replace(name, " ")
    found: dict[str, bool] = {}
    for span in _CODE_SPAN.findall(cleaned):
        tokens = _TOKEN.findall(span)
        whole = len(tokens) == 1 and tokens[0] == span.strip()
        for token in tokens:
            if whole or _CODE_LIKE.fullmatch(token):
                found[token] = True
    for token in _TOKEN.findall(_CODE_SPAN.sub(" ", cleaned)):
        if _CODE_LIKE.fullmatch(token):
            found.setdefault(token, False)
    return list(found.items())


class CodeAnchorIndex:
    """The symbols, modules and files of one repository of a code graph snapshot."""

    def __init__(self, snapshot, repo: str | None = None):
        repositories = sorted(
            {str(node.get("name") or "") for node in snapshot.repositories.values()}
            | {name for name in snapshot.by_repo if name}
        )
        if not repositories:
            raise CodeGraphUnavailableError(
                "The code dataset holds no code graph to stamp against: index the "
                "repository into it first, or import without code_dataset.",
                param="code_dataset",
            )
        if repo is None and len(repositories) > 1:
            raise CodeSearchValidationError(
                f"The code dataset holds several repositories ({', '.join(repositories)}): "
                "name the one to stamp against in repo.",
                param="repo",
            )
        if repo is not None and repo not in repositories:
            raise CodeSearchValidationError(
                f"The code dataset holds no repository named {repo!r} "
                f"(it holds {', '.join(repositories)}).",
                code="not_found",
                param="repo",
            )
        repo = repo or repositories[0]
        self.snapshot = snapshot
        self.repo = repo
        self.node_ids = [
            node_id
            for node_type in _ANCHOR_TYPES
            for node_id in sorted(snapshot.by_type.get(node_type, ()), key=snapshot.node_sort_key)
            if snapshot.nodes[node_id].get("repo") == repo
        ]
        # Every end of a dotted name from a separator on -> the nodes named so.
        self.forms: dict[str, list[str]] = defaultdict(list)
        # Every run of parts of a name that something is declared under: the
        # owners (a module file, a class) a qualified token may start with.
        self.owners: set[str] = set()
        for node_id in self.node_ids:
            node = snapshot.nodes[node_id]
            parts = _dotted(str(node.get("name") or "")).split(".")
            for start in range(len(parts)):
                self.forms[".".join(parts[start:])].append(node_id)
                for end in range(start + 1, len(parts)):
                    self.owners.add(".".join(parts[start:end]))
        # The files any fact of the repository lies in (test references and doc
        # sections too), not the directories modules are named after.
        self.files = {
            path
            for path, node_ids in snapshot.by_file.items()
            if "." in path.rsplit("/", 1)[-1]
            and any(snapshot.nodes[node_id].get("repo") == repo for node_id in node_ids)
        }
        self.extensions = {path.rsplit(".", 1)[-1].casefold() for path in self.files}
        self.directories = {
            path[:end] for path in self.files for end in range(len(path)) if path[end] == "/"
        }

    def candidate(self, node_id: str, evidence: str, matched: str, **extra: Any) -> Candidate:
        node = self.snapshot.nodes[node_id]
        return Candidate(
            kind=_ANCHOR_TYPES[node["type"]],
            name=str(node.get("name") or ""),
            file=self.snapshot.file_of(node),
            evidence=evidence,
            matched=matched,
            node_id=node_id,
            symbol_kind=node.get("symbol_kind"),
            doc=self.snapshot.doc_of(node),
            **extra,
        )

    def evidence(self, node_id: str, token: str) -> str:
        """A directory written with ``/`` is a path; any other name is a symbol's or module's."""
        is_directory = "/" in token and self.snapshot.nodes[node_id]["type"] == "CodeModule"
        return EXPLICIT_PATH if is_directory else EXPLICIT_SYMBOL

    def named(self, token: str) -> list[str]:
        """The nodes a token names: those of exactly that qualified name, else those
        whose name ends with it from a separator on."""
        dotted = _dotted(token.removesuffix("()"))
        matches = self.forms.get(dotted, [])
        exact = [
            node_id
            for node_id in matches
            if _dotted(str(self.snapshot.nodes[node_id].get("name") or "")) == dotted
        ]
        return exact or list(matches)

    def files_named(self, path: str) -> list[str]:
        """The graph's files a written path names: equal, or one ends with ``/`` plus the other."""
        path = normalize_path(path)
        return sorted(
            stored
            for stored in self.files
            if stored == path or stored.endswith("/" + path) or path.endswith("/" + stored)
        )

    def paths_in(self, text: str) -> list[str]:
        """The file paths a text names. ``mentioned_files`` reads any ``name.ext`` as a
        file, ``OrderService.cancel`` too: such a token is a path when the graph has
        files of its extension or holds nothing of that name, else an identifier."""
        return [
            path
            for path in mentioned_files(text)
            if path.rsplit(".", 1)[-1].casefold() in self.extensions
            or not (self.named(path) or ("/" not in path and self.owner_exists(path)))
        ]

    def owner_exists(self, token: str) -> bool:
        """Whether a leading part of a qualified token names something the graph holds."""
        parts = _dotted(token.removesuffix("()")).split(".")
        if parts[0] in _SELF_NAMES:
            return False
        return any(
            ".".join(parts[:end]) in self.owners or ".".join(parts[:end]) in self.forms
            for end in range(len(parts) - 1, 0, -1)
        )

    def stamps(self, node_id: str) -> list[dict]:
        """A symbol's stamps as a coding lesson stores them (``turn_symbols``)."""
        if self.snapshot.nodes[node_id]["type"] != "CodeSymbol":
            return []
        return turn_symbols({"symbols": _symbol_declarations(self.snapshot, node_id)})

    def search(
        self, text: str, prefix: str, files: set[str], limit: int
    ) -> tuple[list[Candidate], int]:
        """The best ``limit`` symbols and modules for a text, and how many more matched."""
        terms, ranked = CodeRetriever._text_matches(
            self.snapshot,
            text,
            kinds=set(_ANCHOR_TYPES),
            repo=self.repo,
            file_prefix=prefix,
            include_tests=False,
        )
        hits = [
            (key, score)
            for key, score, _fields in ranked
            if not files or self.snapshot.file_of(self.snapshot.nodes[key]) in files
        ]
        matched = " ".join(terms)
        return (
            [self.candidate(key, SEARCHED, matched, score=score) for key, score in hits[:limit]],
            max(0, len(hits) - limit),
        )


def governed_scope(split: SplitFile, index: CodeAnchorIndex) -> list[Candidate]:
    """The directories a memory file governs: where it lies, and its ``globs``.

    A file in ``shop/pricing/`` governs ``shop/pricing``; the directories memory files
    are kept in (``.cursor/rules``, ``docs``, ...) do not count, and the repository
    root is no scope. A ``globs`` entry gives the directory before its first wildcard.
    Only directories the graph has code in are returned.
    """
    parts = split.path.split("/")[:-1]
    while parts and parts[-1] in _MEMORY_DIRECTORIES:
        parts.pop()
    found = [("/".join(parts), "file_location")] if parts else []
    for glob in split.front_matter.get("globs", "").split(","):
        literal = []
        for part in glob.strip().strip("\"'[]").split("/"):
            if not part or re.search(r"[*?\[{]", part):
                break
            literal.append(part)
        if literal:
            found.append(("/".join(literal), "globs"))
    return [
        Candidate(SCOPE, path, path, SCOPE, matched)
        for path, matched in dict(found).items()
        if path in index.directories or path in index.files
    ]


def _add(candidates: list[Candidate], candidate: Candidate) -> None:
    if candidate.key not in {known.key for known in candidates}:
        candidates.append(candidate)


def research_statement(
    statement: Statement,
    index: CodeAnchorIndex,
    governed: list[Candidate],
    *,
    max_candidates: int,
) -> StatementResearch:
    """The candidate anchors of one statement (see the module docstring)."""
    research = StatementResearch(scope=list(governed))
    sentence = statement.sentence

    # a. Explicit file paths.
    paths = index.paths_in(sentence)
    for path in paths:
        stored = index.files_named(path)
        if len(stored) == 1:
            _add(research.accepted, Candidate("file", stored[0], stored[0], EXPLICIT_PATH, path))
        elif stored:
            for file in stored:
                _add(
                    research.offered,
                    Candidate("file", file, file, EXPLICIT_PATH, path, ambiguous=True),
                )
        elif path.rsplit(".", 1)[-1].casefold() in index.extensions:
            research.unresolved.append(
                {"reference": path, "kind": "path", "reason": "no such file in the code graph"}
            )
        else:
            research.files.append(path)
    named_files = {candidate.file for candidate in research.accepted if candidate.kind == "file"}

    # b. Explicit identifiers.
    for token, in_code_span in code_tokens(sentence, paths):
        nodes = index.named(token)
        if len(nodes) > 1:
            in_named_files = [
                node_id
                for node_id in nodes
                if index.snapshot.file_of(index.snapshot.nodes[node_id]) in named_files
            ]
            if in_named_files:
                for node_id in in_named_files:
                    evidence = index.evidence(node_id, token)
                    _add(research.accepted, index.candidate(node_id, evidence, token))
                continue
        if len(nodes) == 1:
            _add(
                research.accepted, index.candidate(nodes[0], index.evidence(nodes[0], token), token)
            )
        elif nodes:
            for node_id in nodes:
                evidence = index.evidence(node_id, token)
                _add(research.offered, index.candidate(node_id, evidence, token, ambiguous=True))
        elif in_code_span and index.owner_exists(token):
            research.unresolved.append(
                {
                    "reference": token,
                    "kind": "symbol",
                    "reason": "the code graph holds its owner but not this name",
                }
            )
        elif in_code_span:
            research.unknown.append(token)

    # d. What the headings name: a file or module is scope, a symbol a candidate.
    for heading in statement.section:
        heading_paths = index.paths_in(heading)
        for path in heading_paths:
            stored = index.files_named(path)
            if len(stored) == 1:
                _add(research.scope, Candidate(SCOPE, stored[0], stored[0], SCOPE, heading))
        for token, _in_code_span in code_tokens(heading, heading_paths):
            nodes = index.named(token)
            if len(nodes) != 1:
                continue
            candidate = index.candidate(nodes[0], SCOPE, heading)
            if candidate.kind == "module":
                _add(
                    research.scope,
                    Candidate(SCOPE, candidate.file, candidate.file, SCOPE, heading),
                )
            elif candidate.key not in {known.key for known in research.accepted}:
                _add(research.offered, candidate)

    # c. Implicit: nothing named a symbol, so search for what the statement describes.
    if not any(candidate.kind == "symbol" for candidate in research.accepted + research.offered):
        prefix = next(
            (scope.file + "/" for scope in governed if scope.file in index.directories), ""
        )
        found, research.omitted = index.search(sentence, prefix, named_files, max_candidates)
        known = {candidate.key for candidate in research.accepted}
        for candidate in found:
            if candidate.key not in known:
                _add(research.offered, candidate)
    return research
