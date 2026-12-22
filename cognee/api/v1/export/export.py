"""SDK entry point: export a dataset's memory to a portable format."""

from pathlib import Path
from typing import Literal, overload
from uuid import UUID

from cognee.modules.data.constants import DEFAULT_DATASET_NAME
from cognee.modules.migration.export import ExportResult, export_dataset
from cognee.modules.migration.snapshot import GraphSnapshot
from cognee.modules.observability import COGNEE_DATASET_NAME, new_span

_FileFormat = Literal["cogx", "cogx_inline", "json", "graphml", "cypher"]


@overload
async def export(
    dataset: str | UUID = DEFAULT_DATASET_NAME,
    format: Literal["pydantic"] = "pydantic",
    destination: str | Path | None = None,
    user=None,
    link_relations: bool = False,
    include_permissions: bool = False,
) -> GraphSnapshot: ...


@overload
async def export(
    dataset: str | UUID,
    format: _FileFormat,
    destination: str | Path | None = None,
    user=None,
    link_relations: bool = False,
    include_permissions: bool = False,
) -> ExportResult: ...


@overload
async def export(
    dataset: str | UUID = DEFAULT_DATASET_NAME,
    *,
    format: _FileFormat,
    destination: str | Path | None = None,
    user=None,
    link_relations: bool = False,
    include_permissions: bool = False,
) -> ExportResult: ...


async def export(
    dataset: str | UUID = DEFAULT_DATASET_NAME,
    format: str = "pydantic",
    destination: str | Path | None = None,
    user=None,
    link_relations: bool = False,
    include_permissions: bool = False,
) -> ExportResult | GraphSnapshot:
    """Export a dataset's knowledge graph, or with ``format="cogx"`` its whole memory.

    Except for ``cogx_inline``, reads the graph that ``cognify``/``remember``
    built for the dataset. The graph is read inside the dataset's database
    context: with backend access control on, that is the dataset's own graph
    database; with it off, it is the process-wide graph store. Use the result
    to work with memory as Python objects, to back up or move a dataset
    between Cognee instances (``cogx``), or to hand the graph to other tools
    (``json``, ``graphml``, ``cypher``).

    Args:
        dataset: Dataset name or id. Requires read permission.
        format: One of:
            - ``"pydantic"`` (default) — return a :class:`GraphSnapshot` of
              typed DataPoint instances (real ``Entity``/``DocumentChunk``/
              custom-model objects). Losslessly serializable:
              ``snapshot.model_dump_json()`` /
              ``GraphSnapshot.model_validate_json()``.
            - ``"cogx"`` — re-importable COGX 1.0 bundle directory: the
              dataset's memories and forget tombstones as an Open Memory
              Protocol export, with the graph beside them
              (``cognee.remember(open_archive_source(path))`` restores it)
            - ``"cogx_inline"`` — the same memories and tombstones as one
              JSON file, the inline form of an Open Memory Protocol export,
              without the graph (``cognee.remember(OMPSource(path))``)
            - ``"json"`` / ``"graphml"`` / ``"cypher"`` — file exports:
              nodes/edges JSON, GraphML for Gephi/yEd/NetworkX, and a
              ``MERGE`` script for Neo4j-compatible databases.
        destination: Output path. Optional for ``pydantic`` (saves JSON when
            given); a directory for ``cogx``; a file otherwise. File formats
            default to ``<dataset>_export.<ext>`` in the working directory;
            ``cogx`` defaults to the directory ``<dataset>_cogx`` and
            ``cogx_inline`` to the file ``<dataset>_cogx.json``.
        user: User context; defaults to the default user.
        link_relations: ``pydantic`` only — re-attach edges as object
            references on declared relation fields (e.g. ``entity.is_a``),
            turning the snapshot into a traversable object graph.
        include_permissions: ``cogx`` only — also write the dataset's owner
            and ACL grants, including user emails and password hashes, to
            ``permissions.json``. A restore through
            ``OMPSource(path, apply_permissions=True)`` then recreates working
            accounts and grants on the target instance; applying them requires
            a superuser importer. Other restores ignore the file. Treat the
            archive as a secret.

    Returns:
        GraphSnapshot for ``format="pydantic"``, ExportResult otherwise.
        ExportResult reports the destination and the node and edge counts,
        and for ``cogx``/``cogx_inline`` the memory, tombstone and withdrawal
        counts.

    Raises:
        ValueError: ``format`` is not a supported export format, or
            ``include_permissions`` is set with ``cogx_inline``.
        DatasetNotFoundError: No dataset with that name is owned by ``user``.
        PermissionDeniedError: ``user`` lacks read permission on the dataset.

    Example::

        snapshot = await cognee.export("main_dataset")          # typed objects
        people = snapshot.find(Entity)                           # isinstance-real
        alice = snapshot.find(name="Alice")[0]
        snapshot.save("memory.json")                             # lossless dump

        result = await cognee.export("main_dataset", format="graphml")
    """
    from cognee.shared.utils import send_telemetry

    with new_span("cognee.api.export") as span:
        span.set_attribute(COGNEE_DATASET_NAME, str(dataset))
        send_telemetry(
            "cognee.export",
            user or "sdk",
            additional_properties={"format": format, "dataset": str(dataset)},
        )
        return await export_dataset(
            dataset=dataset,
            format=format,
            destination=destination,
            user=user,
            link_relations=link_relations,
            include_permissions=include_permissions,
        )
