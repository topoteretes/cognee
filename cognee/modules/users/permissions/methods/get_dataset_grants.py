from uuid import UUID

from sqlalchemy import select

from cognee.infrastructure.databases.relational import get_relational_engine

from ...models import ACL, Permission, User
from ...models.Principal import Principal

# Principal type -> the kind of space it reads, by which a grant names it.
_PRINCIPAL_KINDS = {"role": "team", "tenant": "org"}


def principal_name(principal_type: str, principal_id: UUID, is_agent: bool = False) -> str:
    """A principal as ``user:<id>``, ``agent:<id>``, ``team:<role id>`` or
    ``org:<tenant id>``. An agent is a user with a parent user."""
    if principal_type == "user":
        return f"{'agent' if is_agent else 'user'}:{principal_id}"
    return f"{_PRINCIPAL_KINDS[principal_type]}:{principal_id}"


async def get_dataset_grants(dataset_id: UUID) -> list[tuple[str, str]]:
    """Every grant on a dataset as ``(principal name, permission)`` pairs.

    Principals are named by :func:`principal_name`: ids only, never an email
    or a display name. Authorization is the caller's: check ``share`` before
    showing a dataset's grants to a user.
    """
    principals, users = Principal.__table__, User.__table__
    async with get_relational_engine().get_async_session() as session:
        rows = (
            await session.execute(
                select(principals.c.id, principals.c.type, users.c.parent_user_id, Permission.name)
                .select_from(ACL)
                .join(principals, principals.c.id == ACL.principal_id)
                .join(Permission, Permission.id == ACL.permission_id)
                .outerjoin(users, users.c.id == principals.c.id)
                .where(ACL.dataset_id == dataset_id)
            )
        ).all()
    return sorted(
        (principal_name(principal_type, principal_id, parent_id is not None), permission)
        for principal_id, principal_type, parent_id, permission in rows
    )
