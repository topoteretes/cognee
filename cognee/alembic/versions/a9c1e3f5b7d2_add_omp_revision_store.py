"""Add the OMP revision store

Revision ID: a9c1e3f5b7d2
Revises: dc20c253a525
Create Date: 2026-12-08 00:00:00.000000

What the Open Memory Protocol payload (COGX 1.0) needs beside the ``data``
table (models in ``cognee/modules/memory_revisions/models.py``):

- ``omp_store``: one row holding this store's origin.
- ``memory_revisions``: the revision graph of every memory of a dataset.
  Unique on ``(dataset_id, origin, identifier, rev)`` and on
  ``(dataset_id, data_id)``; NULL data ids are distinct in the second.
- ``memory_tombstones``: forget tombstones. No foreign key, so they outlive
  their dataset.
- ``datasets.acl_version``: the version of a dataset's grant list.

Idempotent: each table and the column are created or dropped only when the
inspector says so.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "a9c1e3f5b7d2"
down_revision: str | None = "dc20c253a525"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

STORE_TABLE = "omp_store"
REVISIONS_TABLE = "memory_revisions"
TOMBSTONES_TABLE = "memory_tombstones"
DATASETS_TABLE = "datasets"
ACL_VERSION_COLUMN = "acl_version"
REVISIONS_DATA_INDEX = "uq_memory_revisions_data"
TOMBSTONES_MEMORY_INDEX = "ix_memory_tombstones_memory"


def upgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    existing = set(inspector.get_table_names())

    if STORE_TABLE not in existing:
        op.create_table(
            STORE_TABLE,
            sa.Column("id", sa.Integer(), primary_key=True, autoincrement=False),
            sa.Column("origin", sa.String(), nullable=False),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        )

    if REVISIONS_TABLE not in existing:
        op.create_table(
            REVISIONS_TABLE,
            sa.Column("id", sa.UUID(), primary_key=True),
            sa.Column("dataset_id", sa.UUID(), nullable=False),
            sa.Column("origin", sa.String(), nullable=False),
            sa.Column("identifier", sa.String(), nullable=False),
            sa.Column("rev", sa.String(), nullable=False),
            sa.Column("parents", sa.JSON(), nullable=False),
            sa.Column("ancestors", sa.JSON(), nullable=True),
            sa.Column("data_id", sa.UUID(), nullable=True),
            sa.Column("is_head", sa.Boolean(), nullable=False),
            sa.Column("emptied", sa.Boolean(), nullable=False),
            sa.Column("landed", sa.Boolean(), nullable=False),
            sa.Column("conflict_id", sa.String(), nullable=True),
            sa.Column("fingerprint", sa.String(), nullable=True),
            sa.Column("checksum", sa.String(), nullable=True),
            sa.Column("envelope", sa.JSON(), nullable=True),
            sa.Column("minted_access", sa.JSON(), nullable=True),
            sa.Column("consent", sa.String(), nullable=True),
            sa.Column("risk", sa.String(), nullable=True),
            sa.Column("imported_at", sa.DateTime(timezone=True), nullable=True),
            sa.UniqueConstraint(
                "dataset_id", "origin", "identifier", "rev", name="uq_memory_revisions_revision"
            ),
        )
        op.create_index(
            REVISIONS_DATA_INDEX, REVISIONS_TABLE, ["dataset_id", "data_id"], unique=True
        )

    if TOMBSTONES_TABLE not in existing:
        op.create_table(
            TOMBSTONES_TABLE,
            sa.Column("id", sa.UUID(), primary_key=True),
            sa.Column("dataset_id", sa.UUID(), nullable=False),
            sa.Column("origin", sa.String(), nullable=False),
            sa.Column("identifier", sa.String(), nullable=False),
            sa.Column("rev", sa.String(), nullable=True),
            sa.Column("checksum", sa.String(), nullable=True),
            sa.Column("forgotten_at", sa.String(), nullable=True),
            sa.Column("reason", sa.String(), nullable=True),
            sa.Column("provenance", sa.JSON(), nullable=True),
            sa.Column("extensions", sa.JSON(), nullable=True),
        )
        op.create_index(
            TOMBSTONES_MEMORY_INDEX, TOMBSTONES_TABLE, ["dataset_id", "origin", "identifier"]
        )

    if DATASETS_TABLE in existing:
        columns = {column["name"] for column in inspector.get_columns(DATASETS_TABLE)}
        if ACL_VERSION_COLUMN not in columns:
            op.add_column(
                DATASETS_TABLE,
                sa.Column(ACL_VERSION_COLUMN, sa.Integer(), nullable=False, server_default="0"),
            )


def downgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    existing = set(inspector.get_table_names())

    if DATASETS_TABLE in existing:
        columns = {column["name"] for column in inspector.get_columns(DATASETS_TABLE)}
        if ACL_VERSION_COLUMN in columns:
            op.drop_column(DATASETS_TABLE, ACL_VERSION_COLUMN)

    if TOMBSTONES_TABLE in existing:
        op.drop_index(TOMBSTONES_MEMORY_INDEX, table_name=TOMBSTONES_TABLE)
        op.drop_table(TOMBSTONES_TABLE)

    if REVISIONS_TABLE in existing:
        op.drop_index(REVISIONS_DATA_INDEX, table_name=REVISIONS_TABLE)
        op.drop_table(REVISIONS_TABLE)

    if STORE_TABLE in existing:
        op.drop_table(STORE_TABLE)
