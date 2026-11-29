"""The read-only enola analyses cognee runs on a repository it indexed.

``enola --generate`` builds the code graph; enola's other commands answer
questions about a repository without writing into it: what a change did to
the architecture (``check``), which symbols a diff touches (``locate``), what
depends on a symbol (``impact``), and so on. Each one is an entry of
``ANALYSES``: a name, a typed parameter model and the command line that model
builds.

No caller ever supplies a command line. Every value that reaches argv is a
validated field: nothing starts with ``-`` (enola would read it as a flag), a
git revision carries no character git gives a meaning beyond naming a commit,
a path is relative and stays inside the repository, and text that enola reads
from a file (a diff, a draft declaration, stamps) is written to a scratch
directory that is removed when the command ends. Flags are passed as
``-flag=value`` and the repository (or the cluster config) is always the last
argument, the one enola takes as its target.

Where a command prints JSON it is asked to, and the parsed value is returned;
``constraints lint`` and ``baseline show`` only print text, which is returned
as it is. ``constraints mine`` writes its full report as JSONL, to the scratch
directory, and that report is what is returned.

An analysis runs on one repository, over the cluster snapshot of a dataset
with several repositories, or both (``scopes``): enola's ``check --base``,
``touched``, ``plan``, ``constraints explain``/``ledger``, ``baseline show``
and the history readers take one repository only, and ``coverage`` needs two.

Left out on purpose:

- ``--generate``: cognee owns it (``enola.run_enola_generate``).
- ``baseline pin``/``clear``, ``constraints init``, ``check -write``,
  ``log -backfill``, ``constraints mine -scaffold-eslint``, ``gc``,
  ``history push``/``pull``/``verify``/``gc``, ``cluster init``: they write
  into the repository, its snapshot or enola's history.
- ``install``/``uninstall``, ``hook``, ``upgrade``, ``providers fetch``: they
  install or remove things.
- ``serve``, ``dashboard`` and the bare MCP server: they start a server.
- ``doctor``, ``--status``, ``--list``: they report on agent hooks and MCP
  servers cognee never installs or starts.
- ``check`` against anything but ``--base``: a pinned baseline is one cognee
  never pins, and ``-baseline <dir>`` and ``locate -facts``, ``diff -store``,
  ``blame -store`` take a directory of the caller's choosing. (``check_stamps``
  runs ``locate -facts`` on a snapshot cognee keeps: it is how
  SearchType.CODE's ``locate`` checks stamps, not an analysis a caller shapes.)
- Output formats other than JSON (``check -format sarif|annotations``) and
  the flags that only shape the text report (``-detail``, ``-list``,
  ``-oneline``, ``-graph``, ``-full``, ``constraints mine -top``).
"""

import json
import re
import tempfile
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Annotated, Any, ClassVar, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    model_validator,
)
from pydantic.alias_generators import to_camel

from cognee.exceptions import CogneeValidationError
from cognee.tasks.code_graph.enola import (
    EnolaCommandError,
    cluster_config_input,
    run_enola_command,
)
from cognee.tasks.code_graph.resolve_repo import git_output

REPOSITORY = "repository"
CLUSTER = "cluster"

# The explainer names ``check -fail-on`` accepts (``enola help check``, 0.5.4).
FAIL_ON_EXPLAINERS = (
    "cycles",
    "layers",
    "crossrepo",
    "coverage",
    "unused-routes",
    "messaging-coverage",
    "god-class",
    "hotspots",
    "dependency-depth",
    "exported-surface",
    "complexity-outliers",
    "intent",
    "constraints",
    "domain",
    "query-loops",
    "entry-points",
    "dead-methods",
    "vendored-candidates",
    "import-closure",
    "package-metrics",
    "dead-code",
    "performance",
    "packwerk",
    "final-inheritance",
)

# The files that decide how enola grades a repository: its config, the declared
# intent, and the per-domain constraint files.
RULE_FILES = ("enola-intent.yaml", "mcp-arch.yaml")
RULE_DIRECTORY = "enola/constraints/"


class CodeAnalysisError(CogneeValidationError):
    """A code analysis request that cannot be run as asked.

    ``error_code`` is a stable, machine-readable reason and ``error_param``
    the argument it concerns, both returned beside ``detail`` by the REST
    error handler: ``unknown_analysis``, ``invalid_argument``,
    ``no_code_repository``, ``repository_unavailable``, ``not_indexed``, ``multi_repository_dataset``,
    ``single_repository_dataset``, ``shallow_clone``.
    """

    def __init__(self, message: str, *, code: str = "invalid_argument", param: str | None = None):
        super().__init__(message=message, name="CodeAnalysisError", log=False)
        self.error_code = code
        self.error_param = param


_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")
# What cannot name a revision: whitespace and control characters, and the
# characters git reads as a pattern or an escape. ``~``, ``^``, ``:`` and ``@``
# stay: ``HEAD~3``, ``v1^``, a ``sha256:`` snapshot id and ``@2`` are revisions.
_REVISION_FORBIDDEN_CHARS = re.compile(r"[\x00-\x20\x7f?*\[\\]")
_LOCATION = re.compile(r"(?P<file>.+):\d+(-\d+)?")
_ENOLA_ID = re.compile(r"[0-9a-f]{32}")


def _text(value: str) -> str:
    """One command-line value: not empty, on one line, never read as a flag."""
    if not value.strip():
        raise ValueError("must not be empty")
    if value.startswith("-"):
        raise ValueError("must not start with '-'")
    if _CONTROL_CHARS.search(value):
        raise ValueError("must not contain control characters or line breaks")
    return value


def _list_item(value: str) -> str:
    """One entry of a value enola splits on commas."""
    if "," in _text(value):
        raise ValueError("must not contain ','")
    return value


def _revision(value: str) -> str:
    """A git ref or commit, or an enola revision (snapshot id, ``HEAD~N``, ``@<seq>``).

    The same kind of check ``resolve_repo._invalid_branch_reason`` applies to a
    branch name, without the parts of it that would refuse a commit.
    """
    _text(value)
    if _REVISION_FORBIDDEN_CHARS.search(value):
        raise ValueError("must not contain a space, control character or one of ? * [ \\")
    if ".." in value or "@{" in value:
        raise ValueError("must not contain '..' or '@{'")
    if value.startswith("/"):
        raise ValueError("must not start with '/'")
    return value


def _revision_or_range(value: str) -> str:
    """A revision, or ``A..B`` with at least one side given."""
    first, separator, second = value.partition("..")
    if not separator:
        return _revision(value)
    if not first and not second:
        raise ValueError("a range needs a revision on at least one side of '..'")
    for side in (first, second):
        if side:
            _revision(side)
    return value


def _repo_path(value: str) -> str:
    """A path inside the repository, as the repository names it: relative, no ``..``."""
    _list_item(value)
    if (
        value.startswith(("/", "\\", "~"))
        or PurePosixPath(value).is_absolute()
        or PureWindowsPath(value).is_absolute()
        or PureWindowsPath(value).drive
    ):
        raise ValueError("must be a path relative to the repository")
    if ".." in PurePosixPath(value.replace("\\", "/")).parts:
        raise ValueError("must stay inside the repository ('..' is not allowed)")
    return value


def _location(value: str) -> str:
    """``file:line`` or ``file:start-end``, the file inside the repository."""
    match = _LOCATION.fullmatch(_text(value))
    if match is None:
        raise ValueError("must be file:line or file:start-end")
    _repo_path(match["file"])
    return value


def _file_content(value: str) -> str:
    if not value.strip():
        raise ValueError("must not be empty")
    return value


Text = Annotated[str, AfterValidator(_text)]
ListItem = Annotated[str, AfterValidator(_list_item)]
Revision = Annotated[str, AfterValidator(_revision)]
RevisionOrRange = Annotated[str, AfterValidator(_revision_or_range)]
RepoPath = Annotated[str, AfterValidator(_repo_path)]
Location = Annotated[str, AfterValidator(_location)]
FileContent = Annotated[str, AfterValidator(_file_content)]
Confidence = Annotated[float, Field(gt=0, le=1)]


def _flags(**values: Any) -> list[str]:
    """``-name=value`` for each value given; ``-name`` for True, nothing for None/False/[]."""
    flags = []
    for name, value in values.items():
        flag = "-" + name.replace("_", "-")
        if value is None or value is False or value == []:
            continue
        if value is True:
            flags.append(flag)
        elif isinstance(value, list):
            flags.append(f"{flag}={','.join(value)}")
        else:
            flags.append(f"{flag}={value}")
    return flags


def _scratch_file(scratch: Path, name: str, content: str) -> str:
    path = scratch / name
    path.write_text(content, encoding="utf-8")
    return str(path)


class Analysis(BaseModel):
    """The parameters of one enola analysis, and the command line they build.

    ``arguments`` returns everything after the binary and before the target
    (the repository or cluster config, which the runner appends). ``scratch``
    is a directory of this run's own, for the files enola reads its text
    inputs from. ``answer_exit_codes`` are the nonzero exit codes that come
    with an answer rather than a failure.
    """

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="forbid")

    name: ClassVar[str]
    scopes: ClassVar[frozenset[str]] = frozenset({REPOSITORY, CLUSTER})
    answer_exit_codes: ClassVar[frozenset[int]] = frozenset()
    # Reads the repository's git history: a shallow clone cannot answer it.
    needs_history: ClassVar[bool] = False
    json_output: ClassVar[bool] = True

    def arguments(self, scratch: Path) -> list[str]:
        raise NotImplementedError

    def read_output(self, stdout: str, scratch: Path) -> Any:
        return json.loads(stdout) if self.json_output else stdout


class Check(Analysis):
    """Grade what the working tree did to the architecture since it left ``base``.

    enola snapshots the merge-base with ``base`` and the working tree
    (uncommitted edits included) itself and writes neither. Exit 1 is a
    regression under ``fail_on``/``max_spillover``, 3 a baseline enola
    declines to grade; both print a verdict.
    """

    name = "check"
    scopes = frozenset({REPOSITORY})
    answer_exit_codes = frozenset({1, 3})
    needs_history = True

    base: Revision
    fail_on: list[Literal[FAIL_ON_EXPLAINERS]] = []
    max_spillover: Annotated[int, Field(ge=0)] | None = None
    min_confidence: Confidence | None = None
    warn_only: bool = False
    target: Text | None = None
    expected: list[ListItem] = []
    focus: Text | None = None
    reviewers: bool = False
    author: Text | None = None
    reviewer_window: Annotated[int, Field(ge=1)] | None = None

    def arguments(self, scratch: Path) -> list[str]:
        return [
            "check",
            "-format=json",
            *_flags(**self.model_dump()),
        ]


class LocateStamp(BaseModel):
    """A remembered symbol, as ``locate`` reported it (enola's stamp).

    Only ``id`` is required; each other field gives enola more to go on (see
    ``enola help locate``): without ``body_hash`` the answer is ``present``,
    without ``inner_hash`` a rewrite has no ``change``, without ``name`` a
    moved symbol cannot be found. ``cited_hash`` and ``cited_lines`` come from
    a location's result. A key enola's stamp does not have (the ``file``,
    ``kind``, ``line`` and ``end_line`` of a stamp SearchType.CODE's ``locate``
    returned) is left out of what enola is given.
    """

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="ignore")

    id: Annotated[str, Field(pattern=_ENOLA_ID.pattern)]
    body_hash: Text | None = None
    decl_hash: Text | None = None
    inner_hash: Text | None = None
    name: Text | None = None
    symbol_kind: Text | None = None
    repo: Text | None = None
    cited_hash: Text | None = None
    cited_lines: Annotated[int, Field(ge=1)] | None = None


def _stamp_lines(stamps: list[LocateStamp]) -> str:
    """Stamps as the JSONL ``locate -stamps`` reads: one object per line."""
    return "".join(json.dumps(stamp.model_dump(exclude_none=True)) + "\n" for stamp in stamps)


# One stamp check reads a facts file and answers; a fifth of a second on a
# snapshot of forty thousand facts. Bounded as the other short enola calls are.
STAMP_CHECK_TIMEOUT_SECONDS = 60.0

# Every directory enola may write settings, caches or history to, pointed at
# the call's scratch directory: a stamp check reads a snapshot and must leave
# nothing behind (enola 0.5.4 writes nothing for it; this holds a later one to it).
_HOME_VARIABLES = (
    "HOME",
    "USERPROFILE",
    "XDG_CONFIG_HOME",
    "XDG_CACHE_HOME",
    "XDG_DATA_HOME",
    "XDG_STATE_HOME",
)


async def check_stamps(
    facts_path: Path,
    stamps: list[LocateStamp],
    timeout: float = STAMP_CHECK_TIMEOUT_SECONDS,
) -> list[dict]:
    """What became of each stamp, by enola: ``locate -facts <facts_path> -stamps``.

    ``facts_path`` is a snapshot's facts.jsonl that cognee keeps
    (``kept_snapshot``), never a path a caller chose. One enola run answers
    every stamp, from the facts alone: no repository is read. The stamps go in
    on standard input, the working directory and enola's home are a scratch
    directory removed when the run ends, and the subprocess runs off the
    event loop. Returns enola's ``stamps`` list as it is, one entry per stamp,
    in order. A run that fails raises EnolaCommandError, one past ``timeout``
    EnolaSnapshotError.
    """
    subject = f"the kept snapshot '{facts_path}'"
    with tempfile.TemporaryDirectory(prefix="cognee-enola-stamps-") as scratch:
        result = await run_enola_command(
            ["locate", "-json", f"-facts={facts_path}", "-stamps=-"],
            Path(scratch),
            timeout,
            subject,
            stdin_data=_stamp_lines(stamps).encode("utf-8"),
            env=dict.fromkeys(_HOME_VARIABLES, scratch),
        )
    try:
        checks = json.loads(result.stdout)["stamps"]
    except (ValueError, KeyError, TypeError) as error:
        raise EnolaCommandError(
            message=f"enola locate on {subject} left no readable output: {error}",
            status_code=500,
        ) from error
    if not isinstance(checks, list) or len(checks) != len(stamps):
        raise EnolaCommandError(
            message=f"enola locate on {subject} answered {len(checks or [])} of "
            f"{len(stamps)} stamp(s).",
            status_code=500,
        )
    return checks


class Locate(Analysis):
    """Map places in source, names, a unified diff or remembered stamps to symbols."""

    name = "locate"

    locations: list[Location] = []
    names: list[ListItem] = []
    diff: FileContent | None = None
    side: Literal["new", "old"] | None = None
    stamps: list[LocateStamp] = []
    at: Revision | None = None

    @model_validator(mode="after")
    def _something_to_locate(self) -> "Locate":
        if not (self.locations or self.names or self.diff or self.stamps):
            raise ValueError("give locations, names, a diff or stamps")
        return self

    def arguments(self, scratch: Path) -> list[str]:
        diff = _scratch_file(scratch, "change.diff", self.diff) if self.diff else None
        stamps = None
        if self.stamps:
            stamps = _scratch_file(scratch, "stamps.jsonl", _stamp_lines(self.stamps))
        return [
            "locate",
            "-json",
            *_flags(names=self.names, diff=diff, side=self.side, stamps=stamps, at=self.at),
            *self.locations,
        ]


class Touched(Analysis):
    """Which symbols a run of commits changed, and which callables changed most often."""

    name = "touched"
    scopes = frozenset({REPOSITORY})
    needs_history = True

    rev: RevisionOrRange | None = None
    since: Text | None = None
    until: Text | None = None
    subject: Text | None = None
    exclude: Text | None = None
    first_parent: bool = False
    grain: Literal["member", "declaration"] | None = None
    max_symbols: Annotated[int, Field(ge=0)] | None = None
    top: Annotated[int, Field(ge=0)] | None = None

    def arguments(self, scratch: Path) -> list[str]:
        return ["touched", "-json", *_flags(**self.model_dump())]


class Impact(Analysis):
    """Everything that transitively depends on a symbol, type or module, by hop depth."""

    name = "impact"

    target: Text
    include_forward: bool = False
    max_depth: Annotated[int, Field(ge=1, le=10)] | None = None
    max_nodes: Annotated[int, Field(ge=1, le=500)] | None = None

    def arguments(self, scratch: Path) -> list[str]:
        flags = _flags(**self.model_dump(exclude={"target"}))
        return ["impact", "-json", *flags, self.target]


class Plan(Analysis):
    """The constraints governing an intended change, its blast radius, and for a
    patch the verdicts it would produce, evaluated over a scratch copy."""

    name = "plan"
    scopes = frozenset({REPOSITORY})

    paths: list[RepoPath] = []
    symbols: list[ListItem] = []
    patch: FileContent | None = None
    no_radius: bool = False

    @model_validator(mode="after")
    def _something_to_plan(self) -> "Plan":
        if not (self.paths or self.symbols or self.patch):
            raise ValueError("give paths, symbols or a patch")
        return self

    def arguments(self, scratch: Path) -> list[str]:
        patch = _scratch_file(scratch, "change.diff", self.patch) if self.patch else None
        # Paths go through -paths, never as positionals: enola takes a
        # positional that names a directory or a .yaml file as its target.
        return [
            "plan",
            "-json",
            *_flags(no_radius=self.no_radius, patch=patch, paths=self.paths, symbols=self.symbols),
        ]


class Coverage(Analysis):
    """Which cross-repository edges enola resolved and which it could not, per service."""

    name = "coverage"
    scopes = frozenset({CLUSTER})

    repo: Text | None = None
    unresolved: bool = False

    def arguments(self, scratch: Path) -> list[str]:
        return ["coverage", "-json", *_flags(**self.model_dump())]


class Flows(Analysis):
    """The ways into the program ranked by what each reaches, computed on the working tree."""

    name = "flows"

    show: Text | None = None
    through: Text | None = None
    top: Annotated[int, Field(ge=1, le=500)] | None = None

    def arguments(self, scratch: Path) -> list[str]:
        return ["flows", "-json", *_flags(**self.model_dump())]


class Endpoint(Analysis):
    """What changing an HTTP endpoint reaches: its controller, models, tables and callers."""

    name = "endpoint"

    endpoint: Text
    max_routes: Annotated[int, Field(ge=1)] | None = None

    def arguments(self, scratch: Path) -> list[str]:
        return ["endpoint", "-json", *_flags(max_routes=self.max_routes), self.endpoint]


class ConstraintsLint(Analysis):
    """Validate the declared constraints, or a draft laid over them without writing it.

    Prints text. Exit 1 means validation problems were reported.
    """

    name = "constraints_lint"
    answer_exit_codes = frozenset({1})
    json_output = False

    declaration: FileContent | None = None
    fail_empty: bool = False

    def arguments(self, scratch: Path) -> list[str]:
        declaration = None
        if self.declaration:
            declaration = _scratch_file(scratch, "declaration.yaml", self.declaration)
        return [
            "constraints",
            "lint",
            *_flags(declaration=declaration, fail_empty=self.fail_empty),
        ]


class ConstraintsMine(Analysis):
    """Candidate rules the snapshot almost follows, with their evidence and exceptions.

    Returns the records of enola's JSONL report: a ``mining-report`` header,
    then one record per candidate and per suppressed family, each with its ``type``.
    """

    name = "constraints_mine"

    min_confidence: Confidence | None = None
    min_support: Annotated[int, Field(ge=1)] | None = None
    max_exceptions: Annotated[int, Field(ge=0)] | None = None
    include_tautologies: bool = False

    def arguments(self, scratch: Path) -> list[str]:
        return [
            "constraints",
            "mine",
            f"-jsonl={scratch / 'report.jsonl'}",
            *_flags(**self.model_dump()),
        ]

    def read_output(self, stdout: str, scratch: Path) -> Any:
        report = (scratch / "report.jsonl").read_text(encoding="utf-8")
        return [json.loads(line) for line in report.splitlines() if line.strip()]


class ConstraintsExplain(Analysis):
    """For a file or a declared part: its components, edges, and what moving it would change."""

    name = "constraints_explain"
    scopes = frozenset({REPOSITORY})

    subject: Text
    no_radius: bool = False

    def arguments(self, scratch: Path) -> list[str]:
        return [
            "constraints",
            "explain",
            "-json",
            *_flags(no_radius=self.no_radius),
            self.subject,
        ]


class ConstraintsLedger(Analysis):
    """Every declared rule beside the suppressions and exemptions that excused its breaches."""

    name = "constraints_ledger"
    scopes = frozenset({REPOSITORY})

    def arguments(self, scratch: Path) -> list[str]:
        return ["constraints", "ledger", "-json"]


class BaselineShow(Analysis):
    """What the baseline pinned in the repository describes. Prints text.

    Exit 3 means ``check`` could not grade against it. cognee never pins a
    baseline, so this reports one the repository's owner pinned; without one
    enola cannot run the command.
    """

    name = "baseline_show"
    scopes = frozenset({REPOSITORY})
    answer_exit_codes = frozenset({3})
    json_output = False

    def arguments(self, scratch: Path) -> list[str]:
        return ["baseline", "show"]


class Log(Analysis):
    """The recorded revisions of the repository's architecture, one entry per snapshot."""

    name = "log"
    scopes = frozenset({REPOSITORY})

    n: Annotated[int, Field(ge=0)] | None = None
    since: Text | None = None
    all: bool = False
    stat: bool = False

    def arguments(self, scratch: Path) -> list[str]:
        return ["log", "-json", *_flags(**self.model_dump())]


class Show(Analysis):
    """What one recorded revision did to the architecture (the latest by default)."""

    name = "show"
    scopes = frozenset({REPOSITORY})

    revision: Revision | None = None
    focus: Text | None = None

    def arguments(self, scratch: Path) -> list[str]:
        revision = [self.revision] if self.revision else []
        return ["show", "-json", *_flags(focus=self.focus), *revision]


class Diff(Analysis):
    """The architecture delta between two recorded revisions.

    An omitted side is the oldest (``from_revision``) or newest (``to_revision``).
    """

    name = "diff"
    scopes = frozenset({REPOSITORY})

    from_revision: Revision | None = None
    to_revision: Revision | None = None
    focus: Text | None = None

    @model_validator(mode="after")
    def _one_side_given(self) -> "Diff":
        if not (self.from_revision or self.to_revision):
            raise ValueError("give from_revision, to_revision or both")
        return self

    def arguments(self, scratch: Path) -> list[str]:
        return [
            "diff",
            "-json",
            *_flags(focus=self.focus),
            f"{self.from_revision or ''}..{self.to_revision or ''}",
        ]


class Blame(Analysis):
    """When something entered the recorded architecture and when it left."""

    name = "blame"
    scopes = frozenset({REPOSITORY})

    pattern: Text
    findings: bool = False
    first: bool = False
    all: bool = False
    n: Annotated[int, Field(ge=0)] | None = None

    def arguments(self, scratch: Path) -> list[str]:
        flags = _flags(**self.model_dump(exclude={"pattern"}))
        return ["blame", "-json", *flags, self.pattern]


class Summary(Analysis):
    """A short plain-language summary of the repository (``--explain --summary``)."""

    name = "summary"

    def arguments(self, scratch: Path) -> list[str]:
        return ["--explain", "--summary", "--json"]


ANALYSES: dict[str, type[Analysis]] = {
    analysis.name: analysis
    for analysis in (
        Check,
        Locate,
        Touched,
        Impact,
        Plan,
        Coverage,
        Flows,
        Endpoint,
        ConstraintsLint,
        ConstraintsMine,
        ConstraintsExplain,
        ConstraintsLedger,
        BaselineShow,
        Log,
        Show,
        Diff,
        Blame,
        Summary,
    )
}


def build_analysis(name: str, params: dict | None) -> Analysis:
    """The validated analysis ``name`` with ``params``; raises CodeAnalysisError."""
    model = ANALYSES.get(name) if isinstance(name, str) else None
    if model is None:
        raise CodeAnalysisError(
            f"Unsupported code analysis {name!r}; expected one of {', '.join(sorted(ANALYSES))}.",
            code="unknown_analysis",
            param="analysis",
        )
    try:
        return model.model_validate(params or {})
    except ValidationError as error:
        first = error.errors(include_url=False, include_input=False)[0]
        field = ".".join(str(part) for part in first["loc"])
        raise CodeAnalysisError(
            f"Invalid parameters for the {name} analysis: "
            + "; ".join(
                f"{'.'.join(str(part) for part in problem['loc']) or 'params'}: {problem['msg']}"
                for problem in error.errors(include_url=False, include_input=False)
            ),
            code="invalid_argument",
            param=field or "params",
        ) from error


async def require_full_history(repo_path: Path) -> None:
    """Raise unless the repository has its git history.

    A shallow clone (every repository cognee cloned from a URL) holds one
    commit: no merge-base to grade against, no commits to walk. enola would
    answer from what is there, and the answer would mislead.
    """
    shallow = await git_output(["rev-parse", "--is-shallow-repository"], repo_path)
    if shallow.strip() == "true":
        raise CodeAnalysisError(
            f"'{repo_path.name}' is a shallow clone, which has no git history to analyse. "
            "Index a full local checkout of the repository to run this analysis.",
            code="shallow_clone",
        )


async def changed_rule_files(repo_path: Path, base: str) -> list[str]:
    """The rule files the working tree changed since it left ``base``.

    The same span ``check --base`` grades: the merge-base with ``base``
    against the working tree, untracked files included. A change to one of
    these files changes how the change itself is graded.
    """
    merge_base = (await git_output(["merge-base", base, "HEAD"], repo_path)).strip()
    changed = await git_output(["diff", "--name-only", "-z", merge_base], repo_path)
    untracked = await git_output(["ls-files", "--others", "--exclude-standard", "-z"], repo_path)
    return sorted(
        {
            path
            for path in (changed + untracked).split("\0")
            if path in RULE_FILES or path.startswith(RULE_DIRECTORY)
        }
    )


class AnalysisOutput(BaseModel):
    """What an analysis answered: enola's exit code and its parsed (or text) output."""

    exit_code: int
    output: Any


async def _run(
    analysis: Analysis,
    target: str,
    cwd: Path,
    subject: str,
    timeout: float,
    stdin_data: bytes | None = None,
) -> AnalysisOutput:
    with tempfile.TemporaryDirectory(prefix="cognee-enola-analysis-") as scratch_dir:
        scratch = Path(scratch_dir)
        result = await run_enola_command(
            [*analysis.arguments(scratch), target],
            cwd,
            timeout,
            subject,
            answer_exit_codes=analysis.answer_exit_codes,
            stdin_data=stdin_data,
        )
        try:
            output = analysis.read_output(result.stdout, scratch)
        except (OSError, ValueError) as error:
            raise EnolaCommandError(
                message=f"enola {analysis.name} on {subject} left no readable output: {error}",
                status_code=500,
            ) from error
    return AnalysisOutput(exit_code=result.returncode, output=output)


async def run_repository_analysis(
    analysis: Analysis, repo_path: Path, timeout: float = 600.0
) -> AnalysisOutput:
    """Run an analysis on one repository.

    The repository is the working directory as well as the target, as for
    ``enola --generate``, so its own ``mcp-arch.yaml`` and
    ``enola-intent.yaml`` apply and no other directory's can.
    """
    if REPOSITORY not in analysis.scopes:
        raise CodeAnalysisError(
            f"The {analysis.name} analysis needs a dataset with two or more code "
            "repositories; this dataset has one.",
            code="single_repository_dataset",
            param="analysis",
        )
    if analysis.needs_history:
        await require_full_history(repo_path)
    return await _run(analysis, str(repo_path), repo_path, f"'{repo_path}'", timeout)


async def run_cluster_analysis(
    analysis: Analysis, config_text: str, subject: str, timeout: float = 600.0
) -> AnalysisOutput:
    """Run an analysis over a dataset's cluster: the config its snapshot was generated with.

    The config reaches enola as it does for generate (``cluster_config_input``)
    and names the cluster's snapshot directory, which the analysis reads. The
    working directory is neutral, so no member's own config narrows the run.
    """
    if CLUSTER not in analysis.scopes:
        raise CodeAnalysisError(
            f"The {analysis.name} analysis is not supported for a multi-repository dataset: "
            "enola runs it on one repository only.",
            code="multi_repository_dataset",
            param="analysis",
        )
    with cluster_config_input(config_text) as (config_path, stdin_data):
        return await _run(
            analysis,
            config_path,
            Path(tempfile.gettempdir()),
            subject,
            timeout,
            stdin_data=stdin_data,
        )
