"""The store side: configuration, the DataPoint types, and the graph and vector store (docmem.kb).

One database directory holds everything (``--db``): the graph and vector tables under ``store/``
(Lance, written by nanolance), the keyword index under ``system/``, and ``docmem.json``, which pins the
embedding model the index was built with (questions must be embedded with the same one). No API key is
ever written there.

What is stored, per document: a DocFile node (URI, SHA-256, size, title), a DocSection node per
heading (heading path, byte offset and length, line) and a DocPassage node per passage (byte offset
and length, lines, SHA-256 of the bytes), with edges passage -> section -> file. The vector tables hold
one vector per passage (the embedding of "heading path + passage text") and per section (its heading
path). Passage text is in neither store: DocPassage's embedded field is excluded from the graph node,
and vector rows hold only an id and a vector.
"""
import json
import sys
from pathlib import Path
from urllib.parse import unquote, urlparse

PASSAGES = "DocPassage_embed_text"
SECTIONS = "DocSection_path"
STORE_FORMAT = "kb1"  # docmem.kb tables; an index without it was built through cognee and Ladybug


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def embed_dims(spec: str, dims: int | None) -> int:
    """The vector size of ``spec``: "fastembed:<model>" (local, no key) or "openai:<model>" (the
    OpenAI-compatible server at --api-base, which needs --embed-dims)."""
    kind, _, model = spec.partition(":")
    if kind == "fastembed":
        if dims is None:
            from fastembed import TextEmbedding

            dims = next(m["dim"] for m in TextEmbedding.list_supported_models() if m["model"] == model)
        return dims
    if kind == "openai":
        if dims is None:
            raise SystemExit("docmem: an openai: embedding model needs --embed-dims (e.g. 1536)")
        return dims
    raise SystemExit(f"docmem: unknown embedding model {spec!r}: use fastembed:<model> or openai:<model>")


_kb = None


def configure(db: Path, embed: str | None = None, embed_dims_: int | None = None, api_base: str | None = None,
              api_key: str | None = None, create: bool = False) -> dict:
    """Open the index at ``db`` (creating it with ``create``) with its pinned embedding model."""
    global _kb
    from . import kb

    db = db.resolve()
    cfg_path = db / "docmem.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text())
        if cfg.get("store") != STORE_FORMAT:
            raise SystemExit(f"docmem: {db} was built through cognee (Ladybug graph); this docmem reads only "
                             f"its own store: index into a new --db")
        if embed and (embed != cfg["embed"] or (embed_dims_ and embed_dims_ != cfg["dims"])):
            raise SystemExit(f"docmem: {db} was built with {cfg['embed']} ({cfg['dims']} dims); "
                             f"a different model needs a new --db")
    elif create:
        embed = embed or "fastembed:BAAI/bge-small-en-v1.5"
        cfg = {"protocol": 1, "store": STORE_FORMAT, "embed": embed, "dims": embed_dims(embed, embed_dims_)}
        db.mkdir(parents=True, exist_ok=True)
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")
    else:
        raise SystemExit(f"docmem: no index at {db} (run docmem index first)")
    _kb = kb.KB(db, kb.Embedder(cfg["embed"], cfg["dims"], api_base, api_key))
    return cfg


def kb_():
    """The store ``configure`` opened."""
    if _kb is None:
        raise RuntimeError("docmem.store.configure has not run")
    return _kb


_models = None


def models():
    """The DataPoint types (DocFile, DocSection, DocPassage, DocEntity, DocSummary, DocTopic, DocGap,
    DocTarget)."""
    global _models
    if _models is None:
        from pydantic import Field

        from .kb import DataPoint

        class DocTopic(DataPoint):
            name: str  # LLM-derived; one node per normalized name, shared by documents
            key: str
            metadata: dict = {"index_fields": ["name"], "identity_fields": ["key"]}

        class DocTarget(DataPoint):
            """What a link points at: a wiki title, a URL, a file, an ID (REQ-123) or a category. One
            node per target, shared by every passage that links to it; a document that IS the target
            has an "is_target" edge to it. No LLM involved."""
            name: str
            key: str
            kind: str
            metadata: dict = {"index_fields": [], "identity_fields": ["key"]}

        class DocFile(DataPoint):
            name: str  # the source URI (file:// or a pinned web revision)
            key: str
            title: str
            sha256: str
            size: int
            mtime: float
            url: str = ""  # the page to show a person (web sources)
            enriched_by: str = ""
            topics: list[DocTopic] = []
            metadata: dict = {"index_fields": ["title"], "identity_fields": ["key"]}

        class DocSection(DataPoint):
            name: str
            key: str
            path: str  # "Title › Chapter › Section"
            level: int
            offset: int
            length: int
            line: int
            doc: DocFile
            metadata: dict = {"index_fields": ["path"], "identity_fields": ["key"]}

        class DocEntity(DataPoint):
            """An entity as one document describes it (LLM-derived). ``improve`` links the same
            entity across documents; nothing merges them at ingest."""
            name: str
            key: str
            kind: str
            description: str
            doc_uri: str
            metadata: dict = {"index_fields": [], "identity_fields": ["key"]}

        class DocPassage(DataPoint):
            name: str
            key: str
            path: str
            offset: int
            length: int
            line: int
            end_line: int
            sha256: str
            section_offset: int  # the enclosing section's byte range, for --context section
            section_length: int
            # how to get the bytes back: offsets are into the file itself (extractor "") or into the
            # text the extractor makes from the source whose hash is doc_sha256 (a wiki revision)
            extractor: str = ""
            doc_sha256: str = ""
            # embedded, then dropped: not in the graph node (exclude); vector rows never hold text
            embed_text: str = Field(default="", exclude=True)
            section: DocSection
            mentions: list[DocEntity] = []
            metadata: dict = {"index_fields": ["embed_text"], "identity_fields": ["key"]}

        class DocSummary(DataPoint):
            name: str
            key: str
            text: str  # LLM-written, stored and embedded (searchable)
            part: int
            section: DocSection
            metadata: dict = {"index_fields": ["text"], "identity_fields": ["key"]}

        class DocGap(DataPoint):
            """Work the one read could not do (enrichment over budget or failed): closed on a later
            read of the source, all of a document's gaps at once."""
            name: str
            key: str
            kind: str
            reason: str
            path: str  # the section's heading path
            part: int
            section: DocSection
            metadata: dict = {"index_fields": [], "identity_fields": ["key"]}

        _models = (DocFile, DocSection, DocPassage, DocEntity, DocSummary, DocTopic, DocGap, DocTarget)
    return _models


def target(kind: str, name: str):
    """The DocTarget node for a link target (a wiki title, a URL, a file:// URI, an ID, a category)."""
    DocTarget = models()[7]
    return DocTarget(name=name, key=key("target", kind, name), kind=kind)


def self_target(doc: dict):
    """The DocTarget a document itself answers to: its wiki title, its Confluence space and title, else its
    URI."""
    if str(doc.get("extractor", "")).startswith("wikiplain/"):
        return target("wiki", doc["title"])
    if str(doc.get("extractor", "")).startswith("confluence/"):
        return target("confluence", f"{doc['space']}:{doc['title']}")
    return target("file", doc["uri"])


def key(*parts) -> str:
    """Identity value: a hash of the parts, so keys are fixed-length whatever the URI or text."""
    import hashlib

    return hashlib.sha256("\0".join(map(str, parts)).encode()).hexdigest()


def uri_path(uri: str) -> Path:
    u = urlparse(uri)
    if u.scheme != "file":
        raise ValueError(f"not a file:// URI: {uri}")
    return Path(unquote(u.path))


def read_span(uri: str, offset: int, length: int, sha256: str | None = None):
    """(text, status): the bytes [offset, offset+length) of the file, and "ok", "changed" (the bytes'
    hash differs from the indexed one) or "missing"."""
    import hashlib

    try:
        with open(uri_path(uri), "rb") as f:
            f.seek(offset)
            data = f.read(length)
    except FileNotFoundError:
        return "", "missing"
    status = "ok" if sha256 is None or hashlib.sha256(data).hexdigest() == sha256 else "changed"
    return data.decode("utf-8", "replace"), status


async def engines():
    """(graph, vector): the one store, in both roles."""
    return kb_(), kb_()


def node_props(node: dict) -> dict:
    """A node's fields as one dict (get_nodes returns them flat; filtered queries nest "properties")."""
    if "properties" not in node:
        return dict(node)
    props = node.get("properties") or {}
    if isinstance(props, str):
        props = json.loads(props)
    return {**props, "id": node.get("id"), "name": node.get("name"), "type": node.get("type")}


async def nodes_of(graph, type_name: str, uris: list[str]) -> list[dict]:
    """Every node of ``type_name`` whose name (URI) is in ``uris``."""
    nodes, _ = await graph.get_filtered_graph_data([{"type": [type_name], "name": uris}], include_edges=False)
    out = []
    for n in nodes:
        if isinstance(n, (tuple, list)):
            nid, props = n[0], n[1]
            out.append(node_props({"id": nid, **props}) if isinstance(props, dict) else {"id": nid})
        else:
            out.append(node_props(n))
    return out
