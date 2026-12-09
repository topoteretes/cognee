"""Add the OMP withdrawal store

Revision ID: 5c66d4335e22
Revises: a9c1e3f5b7d2
Create Date: 2026-12-08 00:00:01.000000

``memory_withdrawals`` holds the withdrawal records an Open Memory Protocol
import carried (model in ``cognee/modules/memory_revisions/models.py``), so
the next export sends them on. No foreign key: like forget tombstones they
outlive their dataset.

Idempotent: the table is created or dropped only when the inspector says so.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "5c66d4335e22"
down_revision: str | None = "a9c1e3f5b7d2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

WITHDRAWALS_TABLE = "memory_withdrawals"
WITHDRAWALS_DATASET_INDEX = "ix_memory_withdrawals_dataset"


def upgrade() -> None:
    if WITHDRAWALS_TABLE in sa.inspect(op.get_bind()).get_table_names():
        return
    op.create_table(
        WITHDRAWALS_TABLE,
        sa.Column("id", sa.UUID(), primary_key=True),
        sa.Column("dataset_id", sa.UUID(), nullable=False),
        sa.Column("record", sa.JSON(), nullable=False),
    )
    op.create_index(WITHDRAWALS_DATASET_INDEX, WITHDRAWALS_TABLE, ["dataset_id"])


def downgrade() -> None:
    if WITHDRAWALS_TABLE not in sa.inspect(op.get_bind()).get_table_names():
        return
    op.drop_index(WITHDRAWALS_DATASET_INDEX, table_name=WITHDRAWALS_TABLE)
    op.drop_table(WITHDRAWALS_TABLE)
