from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import select

from cognee.infrastructure.databases.relational import get_relational_engine
from cognee.modules.data.exceptions.exceptions import DatasetNotFoundError
from cognee.modules.data.models.Dataset import Dataset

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


@dataclass(frozen=True)
class DatasetGrants:
    """A dataset's grant list as ``(principal name, permission)`` pairs, with
    the ``acl_version`` it had: both read by one statement, so they match."""

    version: int
    grants: list[tuple[str, str]]


async def get_dataset_grants(dataset_id: UUID) -> DatasetGrants:
    """Every grant on a dataset, with the ``acl_version`` of that list.

    One statement reads both: a grant or revoke commits the rows and the
    version together, so the pair is never a mix of two lists.

    Principals are named by :func:`principal_name`: ids only, never an email
    or a display name. Authorization is the caller's: check ``share`` before
    showing a dataset's grants to a user.
    """
    principals, users = Principal.__table__, User.__table__
    async with get_relational_engine().get_async_session() as session:
        rows = (
            await session.execute(
                select(
                    Dataset.acl_version,
                    principals.c.id,
                    principals.c.type,
                    users.c.parent_user_id,
                    Permission.name,
                )
                .select_from(Dataset)
                .outerjoin(ACL, ACL.dataset_id == Dataset.id)
                .outerjoin(principals, principals.c.id == ACL.principal_id)
                .outerjoin(Permission, Permission.id == ACL.permission_id)
                .outerjoin(users, users.c.id == principals.c.id)
                .where(Dataset.id == dataset_id)
            )
        ).all()
    if not rows:
        raise DatasetNotFoundError(message=f"Dataset {dataset_id} not found.")
    grants = sorted(
        (principal_name(principal_type, principal_id, parent_id is not None), permission)
        for _, principal_id, principal_type, parent_id, permission in rows
        if principal_id is not None and permission is not None
    )
    return DatasetGrants(version=rows[0][0], grants=grants)
