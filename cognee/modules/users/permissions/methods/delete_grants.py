from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from cognee.modules.data.models.Dataset import Dataset

from ...models import ACL


async def delete_grants(session: AsyncSession, *conditions) -> int:
    """Delete the ACL rows matching ``conditions``, raising each affected dataset's version.

    ``acl_version`` is the version an OMP export states for a dataset's grant
    list, by which a receiver tells the copies made before a revoke. Only a
    removal raises it: a grant only widens access. Runs in the caller's
    transaction and returns the number of grants deleted.
    """
    await session.execute(
        update(Dataset)
        .where(Dataset.id.in_(select(ACL.dataset_id).where(*conditions)))
        .values(acl_version=Dataset.acl_version + 1)
    )
    deleted = await session.execute(delete(ACL).where(*conditions))
    return deleted.rowcount
