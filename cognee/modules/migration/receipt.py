"""The receipt of an import: what happened to every record of the payload.

One outcome per memory and per tombstone, never a sample or a total alone, so
the importer can tell which records landed and why the others did not.
"""

from collections import Counter
from typing import Any, Literal

from pydantic import BaseModel, Field

from cognee.modules.migration.omp import ChecksumStatus

RecordKind = Literal["memory", "tombstone"]
# accepted: stored, and for a memory the sole head. branched: stored, other
# heads remain. unchanged: already held. stale: a held head supersedes it.
Outcome = Literal["accepted", "branched", "unchanged", "stale", "rejected"]
# invalid: malformed, unsupported or failing its checksum. forgotten: a
# tombstone covers it. forbidden: the importer may not erase what it replaces.
RejectReason = Literal["invalid", "forgotten", "forbidden"]


class RecordOutcome(BaseModel):
    """What the receiving rule decided for one record."""

    kind: RecordKind
    origin: str
    identifier: str | None = None  # None: the record names none
    rev: str | None = None  # the rev received or, for a memory, minted here
    outcome: Outcome
    reason: RejectReason | None = None  # on rejected
    detail: str | None = None
    checksum: ChecksumStatus | None = None  # memories that reached the check
    heads: list[str] | None = None  # on branched: every current head
    conflict_id: str | None = None  # on branched


class ImportReceipt(BaseModel):
    """Every record's outcome, in the order the records were received."""

    records: list[RecordOutcome] = Field(default_factory=list)
    # The manifest's grant lists, as received. They are reported, never applied.
    grants_seen: dict[str, Any] | list[Any] | None = None
    # Scopes and principals the stored memories name. They belong to the
    # exporting origin: none is matched to a local one by name or email, and
    # every memory lands in the target dataset only.
    unmapped_principals: list[str] = Field(default_factory=list)
    # Well-formed withdrawal records of the payload. They erase nothing; each
    # is kept as received and sent on with the next export of the dataset.
    withdrawals_stored: int = 0
    # Withdrawal records that are not well-formed. They are not kept.
    withdrawals_ignored: int = 0

    def add(self, outcome: RecordOutcome) -> None:
        self.records.append(outcome)

    def counts(self) -> dict[str, int]:
        """Records per ``<kind>.<outcome>``, with the reason on rejected ones."""
        return dict(
            Counter(
                f"{record.kind}.{record.outcome}" + (f".{record.reason}" if record.reason else "")
                for record in self.records
            )
        )
