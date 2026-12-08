"""Pending-only reads match the SDK status predicate without materializing the corpus."""

from uuid import uuid4

import pytest
from sqlalchemy import create_engine, select

from cognee.modules.data.methods.get_dataset_data import pending_data_condition
from cognee.modules.data.models import Data
from cognee.modules.pipelines.models.DataItemStatus import is_data_item_completed


@pytest.mark.parametrize("count", [6000, 12000])
def test_only_changed_failed_and_interrupted_rows_are_returned(count):
    dataset, other = uuid4(), uuid4()
    complete = "DATA_ITEM_PROCESSING_COMPLETED"
    slots = [None, "failed", {}, {"status": "failed"}, complete, {"status": complete}]
    engine = create_engine("sqlite://")
    Data.__table__.create(engine)
    with engine.begin() as connection:
        connection.execute(
            Data.__table__.insert(),
            [
                {
                    "id": uuid4(),
                    "dataset_id": dataset,
                    "pipeline_status": {"cognify_pipeline": {str(dataset): complete}},
                }
                for _ in range(count)
            ],
        )
        expected = set()
        for slot in slots:
            data_id = uuid4()
            if not is_data_item_completed(slot):
                expected.add(data_id)
            connection.execute(
                Data.__table__.insert().values(
                    id=data_id,
                    dataset_id=dataset,
                    pipeline_status={"cognify_pipeline": {str(dataset): slot}},
                )
            )
        missing = uuid4()
        expected.add(missing)
        connection.execute(
            Data.__table__.insert().values(id=missing, dataset_id=dataset, pipeline_status=None)
        )
        connection.execute(
            Data.__table__.insert().values(id=uuid4(), dataset_id=other, pipeline_status={})
        )
        returned = set(
            connection.scalars(
                select(Data.id).where(
                    Data.dataset_id == dataset, pending_data_condition(dataset, "cognify_pipeline")
                )
            )
        )
        assert returned == expected
    engine.dispose()
