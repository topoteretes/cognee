"""Chunkers a deployment adds by name, so ``DEFAULT_CHUNKER`` can select one.

``cognify(chunker=...)`` takes a class, which only Python callers can pass. A server
picks its default by name instead. Only registered names resolve: a name is never
treated as an import path.

Every call that names no chunker uses the default (``resolve_chunker``): ``cognify()``,
``remember()``, ``update()``, the CLI, the API, the task-list builders and cognee's own
pipelines. Register the chunker in every process that reads ``DEFAULT_CHUNKER``; an
unregistered name fails every write. A document cut by a registered chunker is also
updated by it.

For ``update()`` to replace only the chunks an edit touched, the chunker has to:

* declare its own ``chunker_id``. cognee stamps it on every chunk the chunker yields
  without one (``stamp_chunk``); a chunk yielded with another id fails the run.
  ``update()`` compares it with the id on the stored chunks, and rebuilds a document
  another chunker cut;
* cut without overlap or loss: its chunk texts, joined in order, are the document's
  text. A document whose chunks do not join back to its text is rebuilt in full on
  every update (``chunks_not_tiling``).

``update()`` runs the chunker over the edited region alone, from one chunk boundary
to another, with the ``max_chunk_tokens`` recorded on the chunks it replaces (the
current limit when none is recorded), so a cut should depend only on the text given.

A chunker can also be picked per document, by the source file's mime type: a rule
says "documents uploaded as ``text/markdown`` are cut by the chunker registered as
``MarkdownChunker``". Rules come from ``register_chunker(..., for_types=[...])`` and
from ``CHUNKER_BY_TYPE`` (a JSON object of mime type to registered name), which wins
for a type both set. A rule applies only where a call uses the deployment's default
chunker (``chunker_for_document``): a call that names another chunker cuts every
document with it, and naming the default itself is the same as naming none. A
document no rule matches keeps the default, so adding a rule never re-cuts it.

Example: ``examples/guides/custom_chunker.py``.
"""

import json
from collections.abc import Iterable

from cognee.exceptions import CogneeConfigurationError
from cognee.modules.chunking.Chunker import Chunker
from cognee.modules.chunking.TextChunker import TextChunker

registered_chunkers: dict[str, type[Chunker]] = {"TextChunker": TextChunker}
# Source mime type -> registered name, from register_chunker(for_types=...).
chunkers_by_type: dict[str, str] = {}


def register_chunker(name: str, chunker: type[Chunker], for_types: Iterable[str] = ()) -> None:
    """Make ``chunker`` selectable as ``name`` in ``DEFAULT_CHUNKER``.

    ``for_types`` also makes it the chunker for documents whose source file has one
    of these mime types (``"text/markdown"``), wherever a call uses the default
    chunker. A type another name already claims raises: two rules for one type
    would leave the cut to registration order.

    The class needs a ``chunker_id`` that no other class uses, registered under any
    name or built into cognee: it is how ``update()`` tells which chunker cut a stored
    document. A subclass that cuts differently from its parent declares a new one.
    Never reuse an id, not even that of a chunker no longer registered: documents it
    cut still carry it, and only ids registered now or built in are checked here.
    Registering a class again under its name changes nothing; "TextChunker" always
    names TextChunker.
    """
    if not (isinstance(chunker, type) and issubclass(chunker, Chunker)):
        raise TypeError("A registered chunker must be a subclass of Chunker.")
    if not chunker.chunker_id:
        raise ValueError(f"{chunker.__name__} declares no chunker_id.")
    if name == "TextChunker" and chunker is not TextChunker:
        raise ValueError(
            '"TextChunker" names the built-in TextChunker; register under another name.'
        )
    for other in [*_builtin_chunkers(), *registered_chunkers.values()]:
        if other is not chunker and other.chunker_id == chunker.chunker_id:
            raise ValueError(
                f"{chunker.__name__} has the chunker_id of {other.__name__} "
                f"({chunker.chunker_id!r}); declare its own."
            )
    # The code-docs pipeline stamps its chunks with an id it has no chunker class for.
    from cognee.tasks.code_docs.extract_code_docs import CHUNKER_ID as CODE_DOCS_ID

    if chunker.chunker_id == CODE_DOCS_ID:
        raise ValueError(
            f"{chunker.__name__} has the chunker_id of the code-docs pipeline "
            f"({CODE_DOCS_ID!r}); declare its own."
        )
    # A str is an Iterable[str] too: iterated, it would claim one type per character.
    if isinstance(for_types, str):
        raise TypeError('for_types takes a list of mime types, e.g. ["text/markdown"].')
    mime_types = [mime_type.lower() for mime_type in for_types]
    for mime_type in mime_types:
        claimed_by = chunkers_by_type.get(mime_type)
        if claimed_by not in (None, name):
            raise ValueError(
                f"Documents of type {mime_type!r} are already cut by {claimed_by!r}; "
                f"{name!r} cannot claim them too."
            )
    registered_chunkers[name] = chunker
    for mime_type in mime_types:
        chunkers_by_type[mime_type] = name


def _builtin_chunkers() -> list[type[Chunker]]:
    """The chunkers cognee ships, whose ids stored documents may carry."""
    from cognee.modules.chunking.CsvChunker import CsvChunker
    from cognee.modules.chunking.JsonListChunker import JsonListChunker
    from cognee.modules.chunking.text_chunker_with_overlap import TextChunkerWithOverlap

    chunkers = [TextChunker, CsvChunker, JsonListChunker, TextChunkerWithOverlap]
    try:
        from cognee.modules.chunking.LangchainChunker import LangchainChunker
    except ImportError:
        # Without langchain installed nothing in this process can subclass it.
        return chunkers
    return [*chunkers, LangchainChunker]


def resolve_chunker(chunker: type[Chunker] | None) -> type[Chunker]:
    """``chunker``, or the deployment's default (``get_default_chunker``) when None.

    Every public entry point that takes a chunker defaults to None and resolves it
    here, once, so a caller that names none gets the same chunker on every path. The
    helpers below an entry point take the resolved class and have no default.

    Where the resolved chunker is the default, named or not, the per-type rules
    apply (``chunker_for_document``), so they are checked here (``chunker_rules``):
    a ``CHUNKER_BY_TYPE`` naming an unregistered chunker fails before any work
    starts, as an unregistered ``DEFAULT_CHUNKER`` does.
    """
    if chunker is None:
        chunker = get_default_chunker()
    if _is_default_chunker(chunker):
        chunker_rules()
    return chunker


def _is_default_chunker(chunker: type[Chunker]) -> bool:
    """Whether ``chunker`` is the class registered under ``DEFAULT_CHUNKER``.

    Compared by name, not get_default_chunker(): a call that named its own chunker
    must not fail on an unregistered ``DEFAULT_CHUNKER`` it never uses.
    """
    return registered_chunkers.get(_default_chunker_name()) is chunker


def _default_chunker_name() -> str:
    """The name ``DEFAULT_CHUNKER`` gives; a blank setting counts as unset."""
    from cognee.modules.cognify.config import get_cognify_config

    return get_cognify_config().default_chunker or "TextChunker"


def chunker_rules() -> dict[str, type[Chunker]]:
    """Source mime type -> chunker class, from ``register_chunker(for_types=...)`` and
    ``CHUNKER_BY_TYPE``; the setting wins for a type both name."""
    from cognee.modules.cognify.config import get_cognify_config

    names = dict(chunkers_by_type)
    # A blank CHUNKER_BY_TYPE= counts as unset.
    setting = get_cognify_config().chunker_by_type.strip()
    if setting:
        try:
            configured = json.loads(setting)
        except json.JSONDecodeError as error:
            raise CogneeConfigurationError(
                message=f"CHUNKER_BY_TYPE is not valid JSON: {error}.",
                remediation='Set it to an object, e.g. {"text/markdown": "MarkdownChunker"}.',
            ) from error
        if not isinstance(configured, dict) or not all(
            isinstance(key, str) and isinstance(value, str) for key, value in configured.items()
        ):
            raise CogneeConfigurationError(
                message="CHUNKER_BY_TYPE must map mime types to chunker names.",
                remediation='Set it to an object, e.g. {"text/markdown": "MarkdownChunker"}.',
            )
        names.update({mime_type.lower(): name for mime_type, name in configured.items()})

    unknown = sorted({name for name in names.values() if name not in registered_chunkers})
    if unknown:
        raise CogneeConfigurationError(
            message=f"CHUNKER_BY_TYPE names unknown chunkers: {', '.join(unknown)}.",
            remediation="Register them with register_chunker() before the first cognify call, "
            f"or use one of: {', '.join(sorted(registered_chunkers))}.",
        )
    return {mime_type: registered_chunkers[name] for mime_type, name in names.items()}


def chunker_for_document(document, chunker: type[Chunker]) -> type[Chunker]:
    """The chunker that cuts ``document`` in a call that resolved ``chunker``.

    Where ``chunker`` is the deployment's default, a rule for the document's source
    mime type (``Document.source_mime_type``) picks another one. Any other chunker
    was named by the caller and cuts every document as given. Every place that
    reads a document's chunks (cognify's chunk task, ``update()``, the dry-run
    estimator) asks here, so a document is always cut, stamped and updated by one
    chunker.
    """
    if not _is_default_chunker(chunker):
        return chunker
    source_mime_type = (getattr(document, "source_mime_type", None) or "").lower()
    return chunker_rules().get(source_mime_type, chunker)


def stamps_every_chunk(chunker: type[Chunker]) -> bool:
    """Whether every chunk ``chunker`` cut is known to carry its ``chunker_id``.

    True for any chunker with an id, registered or passed per call: ``stamp_chunk``
    gives every chunk it cuts that id. Not for TextChunker: chunks carry an id since
    cognee 1.5.4, so documents it cut before then have none, and it keeps updating
    them.
    """
    return chunker is not TextChunker and bool(getattr(chunker, "chunker_id", ""))


def stamp_chunk(chunker: type[Chunker], chunk) -> None:
    """Give a chunk being cut the id of the chunker that cut it.

    A chunk the chunker left without an id gets ``chunker.chunker_id``, so a chunker
    need not stamp its chunks itself. A chunk carrying another id raises: stored
    with it, the document would later be updated as if that chunker cut it. Only
    chunks being cut are stamped, never stored ones.
    """
    own_id = getattr(chunker, "chunker_id", "") or None
    if not chunk.chunker_id:
        chunk.chunker_id = own_id
    elif chunk.chunker_id != own_id:
        raise CogneeConfigurationError(
            message=f"{chunker.__name__} yielded a chunk with chunker_id "
            f"{chunk.chunker_id!r}, not its own ({own_id!r}).",
            remediation="Build every chunk with chunker_id=self.chunker_id, or leave it unset.",
        )


def get_default_chunker() -> type[Chunker]:
    """The chunker a call uses when it names none (``DEFAULT_CHUNKER``, else TextChunker)."""
    name = _default_chunker_name()
    if name not in registered_chunkers:
        raise CogneeConfigurationError(
            message=f"DEFAULT_CHUNKER names an unknown chunker {name!r}.",
            remediation="Register it with register_chunker() before the first cognify call, "
            f"or use one of: {', '.join(sorted(registered_chunkers))}.",
        )
    return registered_chunkers[name]
