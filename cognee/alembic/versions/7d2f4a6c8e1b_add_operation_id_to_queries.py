"""add_operation_id_to_queries

Revision ID: 7d2f4a6c8e1b
Revises: 5c66d4335e22
Create Date: 2026-12-20 00:00:00.000000

Adds the recall or search operation a question was asked in (its
``pipeline_run_id``), so search history can be joined to the operation's
recorded outcome. Nullable: rows written before this migration, and questions
asked outside a recall or search operation, keep NULL.

Idempotent: the column and its index are added or dropped only when the
inspector says so.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "7d2f4a6c8e1b"
down_revision: str | None = "5c66d4335e22"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

QUERIES_TABLE = "queries"
OPERATION_COLUMN = "operation_id"
OPERATION_INDEX = "ix_queries_operation_id"


def upgrade() -> None:
    insp = sa.inspect(op.get_bind())
    if QUERIES_TABLE not in insp.get_table_names():
        return

    if OPERATION_COLUMN not in {col["name"] for col in insp.get_columns(QUERIES_TABLE)}:
        op.add_column(QUERIES_TABLE, sa.Column(OPERATION_COLUMN, sa.UUID(), nullable=True))

    if OPERATION_INDEX not in {idx["name"] for idx in insp.get_indexes(QUERIES_TABLE)}:
        op.create_index(OPERATION_INDEX, QUERIES_TABLE, [OPERATION_COLUMN])


def downgrade() -> None:
    insp = sa.inspect(op.get_bind())
    if QUERIES_TABLE not in insp.get_table_names():
        return

    if OPERATION_INDEX in {idx["name"] for idx in insp.get_indexes(QUERIES_TABLE)}:
        op.drop_index(OPERATION_INDEX, table_name=QUERIES_TABLE)

    if OPERATION_COLUMN in {col["name"] for col in insp.get_columns(QUERIES_TABLE)}:
        op.drop_column(QUERIES_TABLE, OPERATION_COLUMN)
