"""Per-call options for the code graph routes (CODE and CODE_REPO)."""

from collections.abc import Mapping
from typing import TypedDict, cast

# DataPoints per snapshot batch and edges per write when ``batch_size`` is absent.
DEFAULT_CODE_GRAPH_BATCH_SIZE = 2000


class CodeGraphConfig(TypedDict, total=False):
    """Options for code files and code repositories, passed as ``codegraph_config``.

    ``cognify()`` reads ``batch_size`` and ``index_vectors``; ``add()`` reads
    ``include_documents``, ``repo_credentials`` and ``treat_as_repository``. Each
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
    # Also ingest the repository's document files (README, docs, ...) as
    # ordinary documents, alongside its code graph. On by default. False
    # indexes the code graph only: no LLM extraction or embeddings for a
    # repo's prose.
    include_documents: bool
    # Token for cloning private GitHub/GitLab repository URLs (e.g. a GitHub App
    # installation token). It reaches git only through environment config,
    # never the URL, so nothing stored or logged carries it.
    repo_credentials: str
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
    return cast(CodeGraphConfig, config)


def requests_codegraph_options(codegraph_config: Mapping[str, object] | None) -> bool:
    """Whether the config asks ``cognify()`` for anything beyond the defaults.

    The defaults are ``batch_size=2000`` (``DEFAULT_CODE_GRAPH_BATCH_SIZE``) and
    ``index_vectors=False``, so a config that only restates them, or sets only
    keys ``add()`` reads, changes nothing in a cognify and must not trip the
    checks that reject its options on other paths.
    """
    config = codegraph_config or {}
    return bool(config.get("index_vectors", False)) or (
        config.get("batch_size", DEFAULT_CODE_GRAPH_BATCH_SIZE) != DEFAULT_CODE_GRAPH_BATCH_SIZE
    )
