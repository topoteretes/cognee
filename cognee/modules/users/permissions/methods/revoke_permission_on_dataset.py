from uuid import UUID

from sqlalchemy import delete, update
from sqlalchemy.future import select

from cognee.infrastructure.databases.relational import get_relational_engine
from cognee.modules.data.models.Dataset import Dataset
from cognee.modules.users.exceptions import PermissionNotFoundError
from cognee.modules.users.permissions import PERMISSION_TYPES

from ...models import ACL, Permission, Principal


async def revoke_permission_on_dataset(
    principal: Principal,
    dataset_id: UUID,
    permission_name: str,
):
    """
    Revoke a specific permission on a dataset from a principal.

    A grant that was removed raises the dataset's ``acl_version`` in the same
    transaction: the version an OMP export states for the grant list, by which
    a receiver tells the copies made before the revoke.

    Args:
        principal: Principal whose permission is being revoked
        dataset_id: Id of the dataset
        permission_name: Name of permission to revoke
    """
    if permission_name not in PERMISSION_TYPES:
        raise PermissionNotFoundError(
            message=f"{permission_name} not found or not in allowed permission types"
        )

    db_engine = get_relational_engine()

    async with db_engine.get_async_session() as session:
        permission = (
            (await session.execute(select(Permission).filter(Permission.name == permission_name)))
            .scalars()
            .first()
        )

        if permission is None:
            return  # Permission type doesn't exist yet, nothing to revoke

        revoked = await session.execute(
            delete(ACL).where(
                ACL.principal_id == principal.id,
                ACL.dataset_id == dataset_id,
                ACL.permission_id == permission.id,
            )
        )
        if revoked.rowcount:
            await session.execute(
                update(Dataset)
                .where(Dataset.id == dataset_id)
                .values(acl_version=Dataset.acl_version + 1)
            )
        await session.commit()
