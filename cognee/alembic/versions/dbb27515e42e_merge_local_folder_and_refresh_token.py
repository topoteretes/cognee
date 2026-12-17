"""Merge the local-folder branch with the upstream refresh-token revision

Revision ID: dbb27515e42e
Revises: b7c9d2e4f013, dc20c253a525
Create Date: 2026-12-16 00:00:00.000000

The fork's local-folder migration (``b7c9d2e4f013``, FR-0032) and upstream
v1.6.13's refresh-token migration (``dc20c253a525``) both descend from
``3cb1c5e71f26``, leaving two heads. This merge joins them with no schema
change of its own: a database stamped at either parent upgrades through the
other branch, so an existing deployment at ``b7c9d2e4f013`` still receives
the refresh-token table, and a fresh database runs both branches. Rewriting
``b7c9d2e4f013``'s parent instead would strand such a database at head with
the refresh-token table silently skipped.
"""

from collections.abc import Sequence

from alembic import op

revision: str = "dbb27515e42e"
down_revision: str | Sequence[str] | None = ("b7c9d2e4f013", "dc20c253a525")
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
