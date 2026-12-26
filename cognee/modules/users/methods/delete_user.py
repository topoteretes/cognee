from fastapi_users.exceptions import UserNotExists

from cognee.infrastructure.databases.relational import get_relational_engine
from cognee.modules.users.models.ACL import ACL
from cognee.modules.users.permissions.methods.delete_grants import delete_grants

from ..get_user_db import get_user_db_context
from ..get_user_manager import get_user_manager_context


async def delete_user(email: str):
    try:
        relational_engine = get_relational_engine()

        async with (
            relational_engine.get_async_session() as session,
            get_user_db_context(session) as user_db,
            get_user_manager_context(user_db) as user_manager,
        ):
            user = await user_manager.get_by_email(email)
            # The ORM cascade would also delete the user's grants, but without
            # raising the version of the datasets they reached; the delete
            # below commits both.
            await delete_grants(session, ACL.principal_id == user.id)
            await user_manager.delete(user)
    except UserNotExists:
        print(f"User {email} doesn't exist")
        raise
