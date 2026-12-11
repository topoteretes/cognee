"""Per-call options for the code graph routes (CODE and CODE_REPO)."""

from collections.abc import Mapping
from typing import TypedDict, cast

# DataPoints per snapshot batch and edges per write when ``batch_size`` is absent.
DEFAULT_CODE_GRAPH_BATCH_SIZE = 2000


class CodeGraphConfig(TypedDict, total=False):
    """Options for code files and code repositories, passed as ``codegraph_config``.

    ``cognify()`` reads ``batch_size``; ``add()`` reads ``include_documents`` and
    ``repo_credentials``.
    """

    # Nodes per snapshot batch and per graph write (node and edge writes alike).
    # Larger trades RAM for speed: the load holds that many DataPoints at once
    # and makes fewer writes. 2000 when absent.
    batch_size: int
    # Also ingest the repository's document files (README, docs, ...) as
    # ordinary documents, alongside its code graph. On by default. False
    # indexes the code graph only: no LLM extraction or embeddings for a
    # repo's prose.
    include_documents: bool
    # Token for cloning private GitHub/GitLab repository URLs (e.g. a GitHub App
    # installation token). It reaches git only through environment config,
    # never the URL, so nothing stored or logged carries it.
    repo_credentials: str


CODEGRAPH_CONFIG_KEYS = frozenset(CodeGraphConfig.__annotations__)
_POSITIVE_INT_KEYS = ("batch_size",)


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
    if "include_documents" in config and not isinstance(config["include_documents"], bool):
        raise TypeError(
            "codegraph_config['include_documents'] must be a bool, "
            f"got {type(config['include_documents']).__name__}."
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

    The default is ``batch_size=2000`` (``DEFAULT_CODE_GRAPH_BATCH_SIZE``),
    so a config that only restates it changes nothing and must not trip the
    checks that reject codegraph options on other paths.
    """
    config = codegraph_config or {}
    return config.get("batch_size", DEFAULT_CODE_GRAPH_BATCH_SIZE) != (
        DEFAULT_CODE_GRAPH_BATCH_SIZE
    )
