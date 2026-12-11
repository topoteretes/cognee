"""Read and write Open Memory Protocol export payloads (SPEC.md 4.1).

An export is a manifest, then tombstones, then memories, in one of two forms:

- **bundle**: a directory holding ``manifest.json`` and the JSON Lines record
  files its ``files`` list names;
- **inline**: one JSON file. Either the manifest with ``tombstones`` and
  ``memories`` beside its own fields (SPEC.md 4.1, the form written here), or
  an object with the three keys ``manifest``, ``memories`` and ``tombstones``
  (the RUNTIME.md example).

A packed bundle (``.tar`` or ``.zip``) is unpacked first with
:func:`cognee.modules.migration.archive.unpack_archive`.

Withdrawal records travel like tombstones but erase nothing (RUNTIME.md 5.2
rule 4), so the reader never yields one as a tombstone. It reads them from the
tombstone list and from a list of their own (``withdrawals``); the writers
use the separate list, so a reader that does not know withdrawals ignores
them instead of executing them as forgets.

A bundle written by Cognee may also hold the dataset's graph under
``cognee/graph/``, as COGX entity, fact and raw-node record files. It is a
Cognee extension outside the protocol: the manifest's ``files`` do not list it
and another store ignores it.

A problem with the envelope (no manifest, a record list that is not a list)
raises ``ValueError``. A problem with one record does not: the record
iterators yield an :class:`InvalidRecord` in its place.
"""

import hashlib
import json
import tempfile
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from pydantic import ValidationError

from cognee.modules.migration.cogx import (
    MANIFEST_FILE,
    COGXEntity,
    COGXFact,
    COGXRawNode,
    _archive_file,
    read_archive,
)
from cognee.modules.migration.omp import (
    CHECKSUM_ALGORITHM,
    OMPFileEntry,
    OMPManifest,
    OMPMemory,
    OMPModel,
    OMPTombstone,
    OMPWithdrawal,
)

MEMORIES_KIND = "memories"
TOMBSTONES_KIND = "tombstones"
WITHDRAWALS_KIND = "withdrawals"
MEMORIES_FILE = "memories.jsonl"
TOMBSTONES_FILE = "tombstones.jsonl"
WITHDRAWALS_FILE = "withdrawals.jsonl"
# Record kinds in the order an export carries them.
_RECORD_FILES = (
    (TOMBSTONES_FILE, TOMBSTONES_KIND),
    (WITHDRAWALS_FILE, WITHDRAWALS_KIND),
    (MEMORIES_FILE, MEMORIES_KIND),
)
# Where a Cognee bundle keeps its graph extension, relative to the bundle.
GRAPH_DIRECTORY = "cognee/graph"

_HASH_CHUNK_BYTES = 1024 * 1024


def _file_checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(_HASH_CHUNK_BYTES):
            digest.update(chunk)
    return f"{CHECKSUM_ALGORITHM}:{digest.hexdigest()}"


def _is_withdrawal(record: Any) -> bool:
    """True for any record with a ``withdrawal`` key, whatever its value.

    A record that marks itself a withdrawal in a malformed way is an invalid
    withdrawal, never a tombstone: a forget cannot be undone.
    """
    return isinstance(record, dict) and "withdrawal" in record


@dataclass
class InvalidRecord:
    """A record of the payload that is not a well-formed OMP record.

    Yielded in the record's place, so one bad record gets a receipt entry and
    the records around it are still read.
    """

    kind: str  # MEMORIES_KIND, TOMBSTONES_KIND or WITHDRAWALS_KIND
    record: Any  # the parsed JSON value, or the raw line when it is not JSON
    detail: str


Model = TypeVar("Model", bound=OMPModel)


def _parse(model: type[Model], kind: str, record: Any) -> Model | InvalidRecord:
    if isinstance(record, InvalidRecord):
        return record
    if not isinstance(record, dict):
        return InvalidRecord(kind, record, "not a JSON object")
    try:
        return model.model_validate(record)
    except ValidationError as error:
        detail = "; ".join(
            f"{'.'.join(map(str, problem['loc']))}: {problem['msg']}" for problem in error.errors()
        )
        return InvalidRecord(kind, record, detail)


class OMPPayload:
    """One export, opened for reading. Record iterators can be run repeatedly."""

    def __init__(
        self,
        manifest: OMPManifest,
        *,
        directory: Path | None = None,
        memories: list[Any] | None = None,
        tombstones: list[Any] | None = None,
        withdrawals: list[Any] | None = None,
    ):
        self.manifest = manifest
        self._directory = directory
        self._inline = {
            MEMORIES_KIND: memories or [],
            TOMBSTONES_KIND: tombstones or [],
            WITHDRAWALS_KIND: withdrawals or [],
        }

    def _file(self, entry: OMPFileEntry) -> Path:
        path = _archive_file(self._directory, entry.path)
        if path is None:
            raise ValueError(f"OMP manifest lists {entry.path!r}, which is not in the bundle.")
        return path

    def _records(self, kind: str) -> Iterator[Any]:
        """Every record of one kind: its JSON value, or an ``InvalidRecord`` for a bad line."""
        if self._directory is None:
            yield from self._inline[kind]
            return
        for entry in self.manifest.files or []:
            if entry.kind != kind:
                continue
            with open(self._file(entry), "r", encoding="utf-8", newline="") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError as error:
                        yield InvalidRecord(kind, line, f"not JSON: {error}")

    def verify_files(self) -> None:
        """Check every listed record file's count and checksum (bundle form).

        Raises ``ValueError`` on the first mismatch. Reads every file once, so
        call it off the event loop.
        """
        if self._directory is None:
            return
        for entry in self.manifest.files or []:
            if entry.kind not in (MEMORIES_KIND, TOMBSTONES_KIND, WITHDRAWALS_KIND):
                continue
            path = self._file(entry)
            with open(path, "r", encoding="utf-8", newline="") as handle:
                count = sum(1 for line in handle if line.strip())
            if count != entry.count:
                raise ValueError(
                    f"OMP file {entry.path!r} holds {count} records, manifest says {entry.count}."
                )
            if (
                entry.checksum is not None
                and entry.checksum.startswith(f"{CHECKSUM_ALGORITHM}:")
                and _file_checksum(path) != entry.checksum
            ):
                raise ValueError(f"OMP file {entry.path!r} does not match its checksum.")

    @property
    def graph_directory(self) -> Path | None:
        """The bundle's graph extension directory; None for a payload without one."""
        if self._directory is None:
            return None
        base = self._directory.resolve()
        directory = (base / GRAPH_DIRECTORY).resolve()
        if not directory.is_relative_to(base) or not directory.is_dir():
            return None
        return directory

    def graph_records(self) -> Iterator[COGXEntity | COGXFact | COGXRawNode]:
        """The entity, fact and raw-node records of the graph extension."""
        directory = self.graph_directory
        if directory is None:
            return
        for record in read_archive(directory):
            if isinstance(record, (COGXEntity, COGXFact, COGXRawNode)):
                yield record

    def tombstones(self) -> Iterator[OMPTombstone | InvalidRecord]:
        for record in self._records(TOMBSTONES_KIND):
            if not _is_withdrawal(record):
                yield _parse(OMPTombstone, TOMBSTONES_KIND, record)

    def withdrawals(self) -> Iterator[OMPWithdrawal | InvalidRecord]:
        """Withdrawal records: those among the tombstones, then the list of their own."""
        for record in self._records(TOMBSTONES_KIND):
            if _is_withdrawal(record):
                yield _parse(OMPWithdrawal, TOMBSTONES_KIND, record)
        for record in self._records(WITHDRAWALS_KIND):
            yield _parse(OMPWithdrawal, WITHDRAWALS_KIND, record)

    def memories(self) -> Iterator[OMPMemory | InvalidRecord]:
        for record in self._records(MEMORIES_KIND):
            yield _parse(OMPMemory, MEMORIES_KIND, record)


def _record_list(container: dict[str, Any], key: str) -> list[Any]:
    value = container.get(key, [])
    if not isinstance(value, list):
        raise ValueError(f"OMP payload field {key!r} is not a list.")
    return value


def _read_json(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"OMP file {path.name!r} is not a JSON object.")
    return data


def read_payload(source: str | Path) -> OMPPayload:
    """Open an OMP export: a bundle directory or an inline ``.json`` file.

    Raises ``ValueError`` when the manifest is missing or malformed, and
    ``FileNotFoundError`` when ``source`` does not exist.
    """
    source = Path(source)
    if source.is_dir():
        manifest_path = _archive_file(source, MANIFEST_FILE)
        if manifest_path is None:
            raise ValueError(f"No OMP {MANIFEST_FILE} found in {source}.")
        return OMPPayload(OMPManifest.model_validate(_read_json(manifest_path)), directory=source)
    if not source.is_file():
        raise FileNotFoundError(f"OMP export not found: {source}")

    data = _read_json(source)
    if "manifest" in data:
        manifest_fields = data["manifest"]
        if not isinstance(manifest_fields, dict):
            raise ValueError("OMP payload field 'manifest' is not a JSON object.")
    else:
        manifest_fields = {
            key: value
            for key, value in data.items()
            if key not in (MEMORIES_KIND, TOMBSTONES_KIND, WITHDRAWALS_KIND)
        }
    return OMPPayload(
        OMPManifest.model_validate(manifest_fields),
        memories=_record_list(data, MEMORIES_KIND),
        tombstones=_record_list(data, TOMBSTONES_KIND),
        withdrawals=_record_list(data, WITHDRAWALS_KIND),
    )


class OMPBundleWriter:
    """Write a bundle directory a batch of records at a time.

    Tombstones, withdrawals and memories each go to a record file of their
    own; ``close`` writes the manifest, with one ``files`` entry per record
    file carrying its count and checksum. The withdrawal file and its entry
    exist only when there are withdrawals. Blocking file I/O: call every
    method off the event loop.
    """

    def __init__(self, directory: str | Path):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._counts = {file_name: 0 for file_name, _ in _RECORD_FILES}
        for file_name in (TOMBSTONES_FILE, MEMORIES_FILE):
            (self.directory / file_name).write_bytes(b"")
        (self.directory / WITHDRAWALS_FILE).unlink(missing_ok=True)

    def _append(self, file_name: str, records: Iterable[OMPModel]) -> None:
        with open(self.directory / file_name, "a", encoding="utf-8", newline="") as handle:
            for record in records:
                handle.write(json.dumps(record.to_wire(), ensure_ascii=False) + "\n")
                self._counts[file_name] += 1

    def write_tombstones(self, tombstones: Iterable[OMPTombstone | OMPWithdrawal]) -> None:
        self._append(TOMBSTONES_FILE, tombstones)

    def write_withdrawals(self, withdrawals: list[OMPWithdrawal]) -> None:
        if withdrawals:  # no file without withdrawals
            self._append(WITHDRAWALS_FILE, withdrawals)

    def write_memories(self, memories: Iterable[OMPMemory]) -> None:
        self._append(MEMORIES_FILE, memories)

    def _written(self) -> list[tuple[str, str]]:
        """``(file name, kind)`` of every record file that exists, in export order."""
        return [
            (file_name, kind)
            for file_name, kind in _RECORD_FILES
            if kind != WITHDRAWALS_KIND or self._counts[file_name]
        ]

    def close(self, manifest: OMPManifest) -> OMPManifest:
        """Write ``manifest.json`` and return the manifest as written."""
        files = [
            OMPFileEntry(
                path=file_name,
                kind=kind,
                count=self._counts[file_name],
                checksum=_file_checksum(self.directory / file_name),
            )
            for file_name, kind in self._written()
        ]
        written = manifest.model_copy(update={"files": files})
        (self.directory / MANIFEST_FILE).write_text(
            json.dumps(written.to_wire(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return written


class OMPInlineWriter(OMPBundleWriter):
    """Write an inline export: one JSON object in one file (SPEC.md 4.1).

    Takes records a batch at a time like the bundle writer and keeps them in
    a temporary directory; ``close`` writes the file: the manifest's fields,
    then ``tombstones``, then ``withdrawals`` when there are any, then
    ``memories``. Blocking file I/O: call every method off the event loop.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._spool = tempfile.TemporaryDirectory()
        super().__init__(self._spool.name)

    def close(self, manifest: OMPManifest) -> OMPManifest:
        """Write the inline file and return the manifest as written (no ``files``)."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._spool, open(self.path, "w", encoding="utf-8", newline="") as inline:
            # The manifest object, left open for the record lists.
            inline.write(json.dumps(manifest.to_wire(), ensure_ascii=False).rstrip()[:-1])
            for file_name, kind in self._written():
                inline.write(f", {json.dumps(kind)}: [")
                with open(self.directory / file_name, encoding="utf-8", newline="") as records:
                    inline.writelines(
                        (",\n" if index else "\n") + line.rstrip("\n")
                        for index, line in enumerate(records)
                    )
                inline.write("]")
            inline.write("}\n")
        return manifest


def write_bundle(
    directory: str | Path,
    manifest: OMPManifest,
    memories: Iterable[OMPMemory],
    tombstones: Iterable[OMPTombstone | OMPWithdrawal],
) -> OMPManifest:
    """Write a bundle directory and return the manifest as written.

    Tombstones are written before memories, and the manifest last, with one
    ``files`` entry per record file carrying its count and checksum. Blocking
    file I/O: call it off the event loop.
    """
    writer = OMPBundleWriter(directory)
    writer.write_tombstones(tombstones)
    writer.write_memories(memories)
    return writer.close(manifest)
