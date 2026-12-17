"""cognify(data=...) processes only the selected rows of a dataset, given as rows or by id.

Runs on the default local stack (sqlite) with a mocked LLM, no API keys.
"""

import asyncio

import pytest


@pytest.fixture(scope="module")
def cognee_with_mocked_llm(local_env):
    import cognee
    from cognee.infrastructure.llm.LLMGateway import LLMGateway
    from cognee.shared.data_models import KnowledgeGraph, SummarizedContent

    @staticmethod
    async def _mock_acreate(text_input, system_prompt, response_model, **kwargs):
        if isinstance(response_model, type) and issubclass(response_model, KnowledgeGraph):
            return KnowledgeGraph(nodes=[], edges=[])
        if isinstance(response_model, type) and issubclass(response_model, SummarizedContent):
            return SummarizedContent(summary="Mock summary.", description="")
        if response_model is str:
            return "mock answer"
        return response_model()

    original = LLMGateway.acreate_structured_output
    LLMGateway.acreate_structured_output = _mock_acreate

    yield cognee

    LLMGateway.acreate_structured_output = original


async def _dataset(name):
    from cognee.modules.data.methods import get_datasets
    from cognee.modules.users.methods import get_default_user

    user = await get_default_user()
    return next(d for d in await get_datasets(user.id) if d.name == name)


def test_cognify_processes_only_the_selected_rows(cognee_with_mocked_llm):
    cognee = cognee_with_mocked_llm

    async def scenario():
        from cognee.modules.data.methods.get_dataset_data import get_dataset_data

        await cognee.add("Alice maintains the billing service.", dataset_name="selected")
        await cognee.add("Bob owns the deployment pipeline.", dataset_name="selected")
        dataset = await _dataset("selected")
        selected, other = await get_dataset_data(dataset.id)

        await cognee.cognify(datasets=dataset.id, data=[selected])

        status = {row.id: row.pipeline_status for row in await get_dataset_data(dataset.id)}
        assert "cognify_pipeline" in status[selected.id]
        assert "indexing_pipeline" in status[selected.id]
        assert "cognify_pipeline" not in (status[other.id] or {})
        assert "indexing_pipeline" not in (status[other.id] or {})

    asyncio.run(scenario())


def test_cognify_selects_rows_by_id_and_processes_each_once(cognee_with_mocked_llm):
    cognee = cognee_with_mocked_llm

    async def scenario():
        from cognee.modules.data.methods.get_dataset_data import get_dataset_data

        added = await cognee.add("Erin plans the release train.", dataset_name="by_id")
        await cognee.add("Frank audits the access logs.", dataset_name="by_id")
        dataset = await _dataset("by_id")
        (selected_id,) = [item["data_id"] for item in added.data_ingestion_info]

        runs = await cognee.cognify(datasets=dataset.id, data=[selected_id, selected_id])

        assert [item["data_id"] for item in runs[dataset.id].data_ingestion_info] == [selected_id]
        status = {row.id: row.pipeline_status for row in await get_dataset_data(dataset.id)}
        (other_id,) = [row_id for row_id in status if row_id != selected_id]
        assert "cognify_pipeline" in status[selected_id]
        assert "cognify_pipeline" not in (status[other_id] or {})

    asyncio.run(scenario())


def test_cognify_rejects_a_row_of_another_dataset(cognee_with_mocked_llm):
    cognee = cognee_with_mocked_llm

    async def scenario():
        from cognee.exceptions import CogneeValidationError
        from cognee.modules.data.methods.get_dataset_data import get_dataset_data

        await cognee.add("Carol runs the support rota.", dataset_name="foreign")
        await cognee.add("Dave reviews the security audits.", dataset_name="target")
        (foreign,) = await get_dataset_data((await _dataset("foreign")).id)
        target = await _dataset("target")

        with pytest.raises(CogneeValidationError, match="do not belong to dataset"):
            await cognee.cognify(datasets=target.id, data=[foreign], raise_on_error=False)

        (row,) = await get_dataset_data((await _dataset("foreign")).id)
        assert "cognify_pipeline" not in (row.pipeline_status or {})

    asyncio.run(scenario())
