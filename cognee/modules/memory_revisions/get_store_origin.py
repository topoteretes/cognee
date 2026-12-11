from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from cognee.infrastructure.databases.relational import get_relational_engine

from .models import OMP_STORE_ROW_ID, OMPStore


async def get_store_origin() -> str:
    """This store's OMP origin, ``store:<uuid4>``, generated on the first call.

    The row has a constant primary key: of several first callers one insert
    wins, and all of them read that row back.
    """
    engine = get_relational_engine()
    stored = select(OMPStore.origin).where(OMPStore.id == OMP_STORE_ROW_ID)
    async with engine.get_async_session() as session:
        origin = await session.scalar(stored)
        if origin is not None:
            return origin
        session.add(OMPStore(id=OMP_STORE_ROW_ID, origin=f"store:{uuid4()}"))
        try:
            await session.commit()
        except IntegrityError:
            await session.rollback()
        return await session.scalar(stored)
