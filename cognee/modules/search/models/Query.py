from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy import Column, DateTime, String, Uuid

from cognee.infrastructure.databases.relational import Base


class Query(Base):
    __tablename__ = "queries"

    id = Column(Uuid, primary_key=True, default=uuid4)

    text = Column(String)
    query_type = Column(String)
    user_id = Column(Uuid, index=True)

    # Dataset the search was scoped to, recorded only when it resolved to
    # exactly one. A search can fan out over several datasets (or every
    # dataset the user can read), and those have no single dataset to
    # attribute the query to, so they stay NULL.
    dataset_id = Column(Uuid, index=True, nullable=True)

    # pipeline_run_id of the recall or search operation the question was asked in, NULL outside one.
    operation_id = Column(Uuid, index=True, nullable=True)

    created_at = Column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), index=True
    )
    updated_at = Column(DateTime(timezone=True), onupdate=lambda: datetime.now(timezone.utc))
