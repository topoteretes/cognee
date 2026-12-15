"""Tables for local-folder sources (FR-0032).

One connection row per (root, dataset) lives in ``integration_credentials``
(provider ``local_folder``); these tables hold what only a folder source
needs: which ``Data`` rows a source owns, and the record of every sync run.

Membership is server-maintained and is the only authority on what a source
may forget — a row's origin metadata can be claimed by any caller, so it is
never read for ownership (FR-0032 E9).
"""

from datetime import datetime, timezone
from uuid import UUID, uuid4

from sqlalchemy import JSON, Boolean, DateTime, Index, Integer, String, UniqueConstraint, Uuid
from sqlalchemy.orm import Mapped, mapped_column

from cognee.infrastructure.databases.relational.ModelBase import Base


class LocalFolderSourceMember(Base):
    """One ``Data`` row a folder source owns, at one relative path under its root."""

    __tablename__ = "local_folder_source_members"
    __table_args__ = (
        UniqueConstraint("source_id", "relative_path", name="uq_local_folder_members_path"),
        UniqueConstraint("data_id", name="uq_local_folder_members_data"),
        Index("ix_local_folder_members_source", "source_id"),
    )

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    # The source's id: the connection's ``provider_account_id`` as a UUID (FR-0032 E13).
    source_id: Mapped[UUID] = mapped_column(Uuid, nullable=False, index=True)
    data_id: Mapped[UUID] = mapped_column(Uuid, nullable=False)
    dataset_id: Mapped[UUID] = mapped_column(Uuid, nullable=False, index=True)
    relative_path: Mapped[str] = mapped_column(String, nullable=False)
    # Content hash (cognee's md5 file hash) at the last apply.
    content_hash: Mapped[str] = mapped_column(String, nullable=False)
    # Hash of the bytes the preflight hook scanned; equal to content_hash on a staged apply.
    scan_hash: Mapped[str | None] = mapped_column(String, nullable=True)
    # Whether the document has a cognify completion stamp the sync has observed.
    processed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc)
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )


class LocalFolderSyncRun(Base):
    """One preview or apply of a folder source. Rows are never deleted (FR-0032 D7)."""

    __tablename__ = "local_folder_sync_runs"
    __table_args__ = (Index("ix_local_folder_runs_source_started", "source_id", "started_at"),)

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    connection_id: Mapped[UUID] = mapped_column(Uuid, nullable=False, index=True)
    source_id: Mapped[UUID] = mapped_column(Uuid, nullable=False, index=True)
    dataset_id: Mapped[UUID] = mapped_column(Uuid, nullable=False, index=True)
    mode: Mapped[str] = mapped_column(String, nullable=False)  # "preview" | "apply"
    trigger: Mapped[str] = mapped_column(String, nullable=False)  # ui|cli|schedule|api
    actor_user_id: Mapped[UUID | None] = mapped_column(Uuid, nullable=True)
    state: Mapped[str] = mapped_column(String, nullable=False, default="queued")
    phase: Mapped[str | None] = mapped_column(String, nullable=True)
    effective_options: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    preview_generation: Mapped[int | None] = mapped_column(Integer, nullable=True)
    baseline_preview_run_id: Mapped[UUID | None] = mapped_column(Uuid, nullable=True)
    scan_status: Mapped[str | None] = mapped_column(String, nullable=True)
    scan_finding_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    scan_report_ref: Mapped[str | None] = mapped_column(String, nullable=True)
    counts: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    applied_counts: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    error_class: Mapped[str | None] = mapped_column(String, nullable=True)
    error_message: Mapped[str | None] = mapped_column(String, nullable=True)
    pipeline_run_ids: Mapped[list | None] = mapped_column(JSON, nullable=True)
    stop_requested: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc)
    )
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class LocalFolderSyncRunFile(Base):
    """Per-file row of a sync run: its class, planned action and outcome."""

    __tablename__ = "local_folder_sync_run_files"
    __table_args__ = (Index("ix_local_folder_run_files_run", "run_id", "relative_path"),)

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    run_id: Mapped[UUID] = mapped_column(Uuid, nullable=False, index=True)
    relative_path: Mapped[str] = mapped_column(String, nullable=False)
    file_class: Mapped[str] = mapped_column(String, nullable=False)
    planned_action: Mapped[str] = mapped_column(String, nullable=False)
    outcome: Mapped[str] = mapped_column(String, nullable=False, default="not_run")
    data_id: Mapped[UUID | None] = mapped_column(Uuid, nullable=True)
    error_class: Mapped[str | None] = mapped_column(String, nullable=True)
    skip_reason: Mapped[str | None] = mapped_column(String, nullable=True)
