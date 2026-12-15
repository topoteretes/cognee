"""Add local-folder source membership, sync runs and run files (FR-0032)

Revision ID: b7c9d2e4f013
Revises: 3cb1c5e71f26
Create Date: 2026-12-14 00:00:00.000000

A folder source owns member rows (which ``Data`` rows came from its root, at
which relative path, with which content hash) and records every preview and
apply run with per-file rows. Membership is the only authority on what a
source may forget.

Idempotent: every table is inspector-guarded, so an upgrade or downgrade
interrupted between statements finishes on rerun. Fresh databases built by
``create_all`` already carry these tables at the model columns.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "b7c9d2e4f013"
down_revision: str | None = "3cb1c5e71f26"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

MEMBERS = "local_folder_source_members"
RUNS = "local_folder_sync_runs"
RUN_FILES = "local_folder_sync_run_files"
TABLES = (RUN_FILES, RUNS, MEMBERS)


def _inspector():
    return sa.inspect(op.get_bind())


def _ts(name: str) -> sa.Column:
    return sa.Column(name, sa.DateTime(timezone=True), nullable=False)


def upgrade() -> None:
    if not _inspector().has_table(MEMBERS):
        op.create_table(
            MEMBERS,
            sa.Column("id", sa.Uuid(), nullable=False),
            sa.Column("source_id", sa.Uuid(), nullable=False),
            sa.Column("data_id", sa.Uuid(), nullable=False),
            sa.Column("dataset_id", sa.Uuid(), nullable=False),
            sa.Column("relative_path", sa.String(), nullable=False),
            sa.Column("content_hash", sa.String(), nullable=False),
            sa.Column("scan_hash", sa.String(), nullable=True),
            sa.Column("processed", sa.Boolean(), nullable=False),
            _ts("created_at"),
            _ts("updated_at"),
            sa.PrimaryKeyConstraint("id"),
            sa.UniqueConstraint("source_id", "relative_path", name="uq_local_folder_members_path"),
            sa.UniqueConstraint("data_id", name="uq_local_folder_members_data"),
        )
        op.create_index("ix_local_folder_members_source", MEMBERS, ["source_id"])

    if not _inspector().has_table(RUNS):
        op.create_table(
            RUNS,
            sa.Column("id", sa.Uuid(), nullable=False),
            sa.Column("connection_id", sa.Uuid(), nullable=False),
            sa.Column("source_id", sa.Uuid(), nullable=False),
            sa.Column("dataset_id", sa.Uuid(), nullable=False),
            sa.Column("mode", sa.String(), nullable=False),
            sa.Column("trigger", sa.String(), nullable=False),
            sa.Column("actor_user_id", sa.Uuid(), nullable=True),
            sa.Column("state", sa.String(), nullable=False),
            sa.Column("phase", sa.String(), nullable=True),
            sa.Column("effective_options", sa.JSON(), nullable=True),
            sa.Column("preview_generation", sa.Integer(), nullable=True),
            sa.Column("baseline_preview_run_id", sa.Uuid(), nullable=True),
            sa.Column("scan_status", sa.String(), nullable=True),
            sa.Column("scan_finding_count", sa.Integer(), nullable=False),
            sa.Column("scan_report_ref", sa.String(), nullable=True),
            sa.Column("counts", sa.JSON(), nullable=True),
            sa.Column("applied_counts", sa.JSON(), nullable=True),
            sa.Column("error_class", sa.String(), nullable=True),
            sa.Column("error_message", sa.String(), nullable=True),
            sa.Column("pipeline_run_ids", sa.JSON(), nullable=True),
            sa.Column("stop_requested", sa.Boolean(), nullable=False),
            _ts("started_at"),
            sa.Column("ended_at", sa.DateTime(timezone=True), nullable=True),
            sa.PrimaryKeyConstraint("id"),
        )
        op.create_index("ix_local_folder_runs_source_started", RUNS, ["source_id", "started_at"])

    if not _inspector().has_table(RUN_FILES):
        op.create_table(
            RUN_FILES,
            sa.Column("id", sa.Uuid(), nullable=False),
            sa.Column("run_id", sa.Uuid(), nullable=False),
            sa.Column("relative_path", sa.String(), nullable=False),
            sa.Column("file_class", sa.String(), nullable=False),
            sa.Column("planned_action", sa.String(), nullable=False),
            sa.Column("outcome", sa.String(), nullable=False),
            sa.Column("data_id", sa.Uuid(), nullable=True),
            sa.Column("error_class", sa.String(), nullable=True),
            sa.Column("skip_reason", sa.String(), nullable=True),
            sa.PrimaryKeyConstraint("id"),
        )
        op.create_index("ix_local_folder_run_files_run", RUN_FILES, ["run_id", "relative_path"])


def downgrade() -> None:
    for table in TABLES:
        if _inspector().has_table(table):
            op.drop_table(table)
