"""Per-call options for the code graph routes (CODE and CODE_REPO)."""

import warnings
from collections.abc import Mapping
from typing import TypedDict, cast

from cognee.shared.distillation import DistillationMode, validate_distillation_mode
from cognee.tasks.code_graph.resolve_repo import check_branch_name

# DataPoints per snapshot batch and edges per write when ``batch_size`` is absent.
DEFAULT_CODE_GRAPH_BATCH_SIZE = 2000


class CodeGraphConfig(TypedDict, total=False):
    """Options for code files and code repositories, passed as ``codegraph_config``.

    ``cognify()`` reads ``batch_size``, ``index_vectors`` and ``distillation_mode``; ``add()`` reads
    ``include_documents``, ``repo_credentials``, ``branch`` and ``treat_as_repository``. Each
    accepts the whole dict and takes what it reads, so one dict serves both.
    """

    # Nodes per snapshot batch and per graph write (node and edge writes alike).
    # Larger trades RAM for speed: the load holds that many DataPoints at once
    # and makes fewer writes. 2000 when absent.
    batch_size: int
    # Also embed the code facts the run writes, so completion search types can
    # reach the code. Off by default: SearchType.CODE reads the graph only. A
    # run writes new and changed facts only, so code that is already built and
    # unchanged gets no vectors from a later run.
    index_vectors: bool
    # Whether the repositories this run builds get first lessons, written from their
    # own Markdown files: "coding" writes them, "default" does not. Absent follows
    # DISTILLATION_MODE. A repository that is built and unchanged is not built again,
    # so turning this on later writes them with its next build.
    distillation_mode: DistillationMode
    # Also ingest the repository's document files (README, docs, ...) as
    # ordinary documents, alongside its code graph. On by default. False
    # indexes the code graph only: no LLM extraction or embeddings for a
    # repo's prose.
    include_documents: bool
    # Token for cloning private GitHub/GitLab repository URLs (e.g. a GitHub App
    # installation token). It reaches git only through environment config,
    # never the URL, so nothing stored or logged carries it.
    repo_credentials: str
    # Branch to clone for each GitHub/GitLab repository URL in the call's data,
    # instead of the remote's default. Each branch gets its own clone directory.
    # A local repository path rejects it: check the branch out there instead.
    branch: str
    # Every item in the call's data IS a repository spec (a local directory or a
    # git remote), not something to detect. Off by default: add() recognises a
    # GitHub/GitLab URL and a directory with a project marker on its own, which
    # is deliberately narrow because most http(s) URLs are web pages and most
    # directories are document trees. Turn it on for what detection cannot see:
    # a Bitbucket or self-hosted forge URL without ``.git``, an ssh remote
    # (``git@host:owner/repo``), or a source tree with no build manifest and no
    # ``.git``. An item that is neither a directory nor a git remote raises
    # instead of being stored as text.
    treat_as_repository: bool


CODEGRAPH_CONFIG_KEYS = frozenset(CodeGraphConfig.__annotations__)
BRANCH_ARGUMENT_DEPRECATION_MESSAGE = (
    "The branch argument is deprecated: pass codegraph_config={'branch': ...} instead. "
    "The call behaves the same."
)
_POSITIVE_INT_KEYS = ("batch_size",)
_BOOL_KEYS = ("index_vectors", "include_documents", "treat_as_repository")


def validate_codegraph_config(codegraph_config: CodeGraphConfig | None) -> CodeGraphConfig:
    """Return the config as a dict, rejecting unknown keys and mistyped values.

    A key set to ``None`` counts as absent and is dropped. A count must be a
    real int: ``True`` is an int to Python, but never a batch size. A flag must
    be a real bool: ``"false"`` is truthy, so accepting strings would invert it.
    """
    if codegraph_config is None:
        return {}
    if not isinstance(codegraph_config, dict):
        raise TypeError(f"codegraph_config must be a dict, got {type(codegraph_config).__name__}.")
    unknown = set(codegraph_config) - CODEGRAPH_CONFIG_KEYS
    if unknown:
        raise ValueError(
            f"Unknown codegraph_config keys: {', '.join(sorted(map(str, unknown)))}. "
            f"Supported: {', '.join(sorted(CODEGRAPH_CONFIG_KEYS))}."
        )
    config = {key: value for key, value in codegraph_config.items() if value is not None}
    for key in _POSITIVE_INT_KEYS:
        if key not in config:
            continue
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(
                f"codegraph_config[{key!r}] must be an int, got {type(value).__name__}."
            )
        if value < 1:
            raise ValueError(f"codegraph_config[{key!r}] must be >= 1, got {value}.")
    for key in _BOOL_KEYS:
        if key in config and not isinstance(config[key], bool):
            raise TypeError(
                f"codegraph_config[{key!r}] must be a bool, got {type(config[key]).__name__}."
            )
    credentials = config.get("repo_credentials")
    if credentials is not None:
        if not isinstance(credentials, str):
            raise TypeError(
                "codegraph_config['repo_credentials'] must be a str, "
                f"got {type(credentials).__name__}."
            )
        if not credentials.strip() or credentials != credentials.strip():
            raise ValueError(
                "codegraph_config['repo_credentials'] must be a non-blank token without "
                "surrounding whitespace."
            )
    if "distillation_mode" in config:
        try:
            validate_distillation_mode(config["distillation_mode"])
        except (TypeError, ValueError) as error:
            raise ValueError(
                "codegraph_config['distillation_mode'] must be 'default' or 'coding', "
                f"got {config['distillation_mode']!r}."
            ) from error
    if "branch" in config:
        # Rejects a non-str, a blank and anything git would read as an option.
        check_branch_name(config["branch"])
    return cast(CodeGraphConfig, config)


def apply_branch_argument(
    codegraph_config: CodeGraphConfig | dict | None, branch: str | None
) -> CodeGraphConfig | dict | None:
    """Fold the deprecated ``branch`` argument of add()/remember() into the config.

    Without the argument the config is returned as given. With it, a
    ``FutureWarning`` names the replacement and the validated config gets
    ``branch``; a config that already names one raises, so no value wins silently.
    """
    if branch is None:
        return codegraph_config
    warnings.warn(BRANCH_ARGUMENT_DEPRECATION_MESSAGE, FutureWarning, stacklevel=3)
    config = validate_codegraph_config(codegraph_config)
    if "branch" in config:
        raise ValueError("Pass the branch once: as codegraph_config['branch'], not also as branch.")
    return validate_codegraph_config({**config, "branch": branch})


def add_codegraph_options(codegraph_config: Mapping[str, object] | None) -> CodeGraphConfig:
    """The keys ``add()`` reads, where they ask for anything beyond the defaults.

    The defaults are ``include_documents=True``, no ``repo_credentials``, no
    ``branch`` and ``treat_as_repository=False``. What a remote instance is sent for an add:
    a config that only restates them, or sets only keys ``cognify()`` reads,
    is empty here, so it does not trip the check that refuses a server older
    than the field.
    """
    config = codegraph_config or {}
    options: dict[str, object] = {}
    if config.get("include_documents", True) is False:
        options["include_documents"] = False
    if config.get("repo_credentials"):
        options["repo_credentials"] = config["repo_credentials"]
    if config.get("branch"):
        options["branch"] = config["branch"]
    if config.get("treat_as_repository", False):
        options["treat_as_repository"] = True
    return cast(CodeGraphConfig, options)


def cognify_codegraph_options(codegraph_config: Mapping[str, object] | None) -> CodeGraphConfig:
    """The keys ``cognify()`` reads, where they ask for anything beyond the defaults.

    The defaults are ``batch_size=2000`` (``DEFAULT_CODE_GRAPH_BATCH_SIZE``) and
    ``index_vectors=False``. ``distillation_mode`` has none here, because its absence
    follows the server that runs the cognify, so it is sent whenever it is set. What a
    remote instance is sent for a cognify: never ``repo_credentials``, which only a clone
    uses.
    """
    config = codegraph_config or {}
    options: dict[str, object] = {}
    if config.get("index_vectors", False):
        options["index_vectors"] = True
    batch_size = config.get("batch_size", DEFAULT_CODE_GRAPH_BATCH_SIZE)
    if batch_size != DEFAULT_CODE_GRAPH_BATCH_SIZE:
        options["batch_size"] = batch_size
    if config.get("distillation_mode"):
        options["distillation_mode"] = config["distillation_mode"]
    return cast(CodeGraphConfig, options)


def requests_codegraph_options(codegraph_config: Mapping[str, object] | None) -> bool:
    """Whether the config asks ``cognify()`` for anything beyond the defaults.

    A config that only restates them, or sets only keys ``add()`` reads, changes
    nothing in a cognify and must not trip the checks that reject its options on
    other paths.
    """
    return bool(cognify_codegraph_options(codegraph_config))


def redact_codegraph_config(codegraph_config: object) -> object:
    """The config as it may be echoed back to a caller: without the clone token.

    Takes the dict, or the JSON string a form field carries it as, and returns
    the same kind. A string that is not a JSON object could hold the token
    anywhere, so it is replaced whole.
    """
    import json

    redacted = "[redacted]"
    if isinstance(codegraph_config, str):
        try:
            parsed = json.loads(codegraph_config)
        except ValueError:
            return redacted
        if not isinstance(parsed, dict):
            return redacted
        return json.dumps(redact_codegraph_config(parsed))
    if isinstance(codegraph_config, dict) and "repo_credentials" in codegraph_config:
        return {**codegraph_config, "repo_credentials": redacted}
    return codegraph_config
