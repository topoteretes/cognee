"""Saved dataset extraction settings are applied, and a change re-extracts (SDK-1952).

A dataset's saved prompt used to be read by nothing. Now cognify() and update()
resolve what the call leaves out from it, every extracted document records the
fingerprint of the model and prompt that built it, and a document whose
fingerprint is no longer the one in force is extracted again: by cognify() for
the dataset, by update() for its own document only. Runs on the mocked-LLM
incremental fixture, no keys needed.
"""

import asyncio
import contextvars
from uuid import uuid4

import pytest

from cognee.tests.e2e.incremental_update.backend_env import reset_backend_state
from cognee.tests.e2e.incremental_update.test_incremental_update import (
    CHUNK_TOKENS,
    _paragraph,
    _stored_text,
)
from cognee.tests.e2e.incremental_update.test_incremental_update import (
    incremental_env as _incremental_env,
)

# Reuse the module-scoped fixture (scratch roots, env, LLM mock) under its own name.
incremental_env = _incremental_env

SAVED_PROMPT = "Extract only the markers."
CALL_PROMPT = "Extract the markers, this call only."


async def _fingerprints(dataset_id, *data_ids):
    """The extraction fingerprint each document's completion stamp records."""
    from cognee.infrastructure.databases.relational import get_relational_engine
    from cognee.modules.cognify.extraction_settings import EXTRACTION_FINGERPRINT
    from cognee.modules.data.models import Data
    from cognee.modules.pipelines.models.DataItemStatus import stamp_field
    from cognee.shared.pipeline_names import COGNIFY_PIPELINE_NAME

    async with get_relational_engine().get_async_session() as session:
        return [
            stamp_field(
                await session.get(Data, data_id),
                COGNIFY_PIPELINE_NAME,
                dataset_id,
                EXTRACTION_FINGERPRINT,
            )
            for data_id in data_ids
        ]


async def _strip_fingerprints(dataset_id, *data_ids):
    """Put the bare completion stamp older releases wrote back on the documents."""
    from sqlalchemy.orm.attributes import flag_modified

    from cognee.infrastructure.databases.relational import get_relational_engine
    from cognee.modules.data.models import Data
    from cognee.modules.pipelines.models.DataItemStatus import DataItemStatus
    from cognee.shared.pipeline_names import COGNIFY_PIPELINE_NAME

    async with get_relational_engine().get_async_session() as session:
        for data_id in data_ids:
            row = await session.get(Data, data_id)
            row.pipeline_status[COGNIFY_PIPELINE_NAME][str(dataset_id)] = (
                DataItemStatus.DATA_ITEM_PROCESSING_COMPLETED.value
            )
            flag_modified(row, "pipeline_status")
        await session.commit()


@pytest.mark.asyncio
async def test_saved_prompt_is_applied_and_a_change_reextracts(incremental_env, monkeypatch):
    await reset_backend_state()
    import cognee
    from cognee.api.v1.datasets.routers.get_datasets_router import _store_dataset_schema
    from cognee.api.v1.update.incremental import RefusalReason
    from cognee.exceptions import CogneeValidationError
    from cognee.infrastructure.llm.LLMGateway import LLMGateway
    from cognee.modules.cognify.extraction_settings import extraction_fingerprint
    from cognee.modules.data.methods import get_datasets
    from cognee.modules.data.methods.get_dataset_data import get_dataset_data
    from cognee.modules.users.methods import get_default_user
    from cognee.shared.data_models import KnowledgeGraph

    # Record what each extraction call was given: (system prompt, text).
    extractions = []
    mocked = LLMGateway.acreate_structured_output

    @staticmethod
    async def _recording(text_input, system_prompt, response_model, **kwargs):
        if isinstance(response_model, type) and issubclass(response_model, KnowledgeGraph):
            extractions.append((system_prompt, str(text_input)))
        return await mocked(text_input, system_prompt, response_model, **kwargs)

    monkeypatch.setattr(LLMGateway, "acreate_structured_output", _recording)

    pristine = contextvars.copy_context()

    async def fresh(call):
        # Like an API request: a fresh context per call, so dataset context vars
        # set by one call never leak into the next.
        return await asyncio.get_running_loop().create_task(call, context=pristine.copy())

    def extracted():
        """(prompts, texts) of the extraction calls since the last look."""
        prompts = {prompt for prompt, _ in extractions}
        texts = " ".join(text for _, text in extractions)
        extractions.clear()
        return prompts, texts

    first_v1 = "".join(_paragraph(i) for i in range(4))
    second = "".join(_paragraph(i) for i in range(10, 14))
    await cognee.add([first_v1, second], dataset_name="saved_settings")
    user = await get_default_user()
    dataset = next(d for d in await get_datasets(user.id) if d.name == "saved_settings")
    await fresh(cognee.cognify(datasets=[dataset.id], chunk_size=CHUNK_TOKENS))
    texts_by_id = {
        row.id: await _stored_text(user, row.id) for row in await get_dataset_data(dataset.id)
    }
    first_id = next(data_id for data_id, text in texts_by_id.items() if text == first_v1)
    second_id = next(data_id for data_id, text in texts_by_id.items() if text == second)

    default = extraction_fingerprint(KnowledgeGraph, None)
    saved = extraction_fingerprint(KnowledgeGraph, SAVED_PROMPT)
    assert await _fingerprints(dataset.id, first_id, second_id) == [default, default]
    extracted()

    # Nothing changed: an incremental run extracts nothing.
    await fresh(cognee.cognify(datasets=[dataset.id], chunk_size=CHUNK_TOKENS))
    assert extracted() == (set(), "")

    await _store_dataset_schema(dataset.id, None, SAVED_PROMPT)

    # --- update(): its own document is rebuilt with the saved prompt, no other --- #
    first_v2 = first_v1.replace("ENTP1", "ENTEDITED")
    result = await fresh(cognee.update(first_id, first_v2, dataset.id, user))
    assert result["status"] == "full_rebuild", result
    assert result["fallback"]["reason"] == RefusalReason.CUSTOM_EXTRACTION_CONFIG
    prompts, texts = extracted()
    assert prompts == {SAVED_PROMPT}
    assert "ENTEDITED" in texts and "ENTP10" not in texts
    assert await _fingerprints(dataset.id, first_id, second_id) == [saved, default]

    # The document now records the saved prompt: the next edit is chunk-level.
    first_v3 = first_v2.replace("ENTP2", "ENTAGAIN")
    result = await fresh(cognee.update(first_id, first_v3, dataset.id, user))
    assert result["status"] == "incremental", result
    assert extracted()[0] == {SAVED_PROMPT}
    assert await _fingerprints(dataset.id, first_id, second_id) == [saved, default]

    # --- cognify(): the document still on the old prompt is extracted again --- #
    await fresh(cognee.cognify(datasets=[dataset.id], chunk_size=CHUNK_TOKENS))
    prompts, texts = extracted()
    assert prompts == {SAVED_PROMPT}
    assert "ENTP10" in texts and "ENTAGAIN" not in texts
    assert await _fingerprints(dataset.id, first_id, second_id) == [saved, saved]

    await fresh(cognee.cognify(datasets=[dataset.id], chunk_size=CHUNK_TOKENS))
    assert extracted() == (set(), "")

    # --- A prompt passed on the call wins over the saved one --- #
    await fresh(
        cognee.cognify(datasets=[dataset.id], chunk_size=CHUNK_TOKENS, custom_prompt=CALL_PROMPT)
    )
    prompts, texts = extracted()
    assert prompts == {CALL_PROMPT}
    assert "ENTAGAIN" in texts and "ENTP10" in texts
    passed = extraction_fingerprint(KnowledgeGraph, CALL_PROMPT)
    assert await _fingerprints(dataset.id, first_id, second_id) == [passed, passed]

    # --- A selection the run refuses drops nothing --- #
    # The saved prompt is not the one the documents record, so the first one would
    # be extracted again, but the selection also names a row that does not exist.
    with pytest.raises(CogneeValidationError):
        await fresh(
            cognee.cognify(datasets=[dataset.id], data=[first_id, uuid4()], chunk_size=CHUNK_TOKENS)
        )
    assert extracted() == (set(), "")
    assert await _fingerprints(dataset.id, first_id, second_id) == [passed, passed]

    # --- A run that reprocesses everything records what it extracted with --- #
    await fresh(
        cognee.cognify(
            datasets=[dataset.id],
            chunk_size=CHUNK_TOKENS,
            incremental_loading=False,
            data_cache=False,
        )
    )
    assert extracted()[0] == {SAVED_PROMPT}
    assert await _fingerprints(dataset.id, first_id, second_id) == [saved, saved]
    await fresh(cognee.cognify(datasets=[dataset.id], chunk_size=CHUNK_TOKENS))
    assert extracted() == (set(), "")

    # --- Documents stamped before fingerprints were recorded --- #
    # What built them is unknown. cognify() leaves them, whatever is in force.
    await _strip_fingerprints(dataset.id, first_id, second_id)
    await _store_dataset_schema(dataset.id, None, "")  # no prompt saved any more
    await fresh(cognee.cognify(datasets=[dataset.id], chunk_size=CHUNK_TOKENS))
    assert extracted() == (set(), "")
    await _store_dataset_schema(dataset.id, None, SAVED_PROMPT)
    await fresh(cognee.cognify(datasets=[dataset.id], chunk_size=CHUNK_TOKENS))
    assert extracted() == (set(), "")
    assert await _fingerprints(dataset.id, first_id, second_id) == [None, None]

    # update() rebuilds its own document once, which records a fingerprint.
    first_v4 = first_v3.replace("ENTP3", "ENTLEGACY")
    result = await fresh(cognee.update(first_id, first_v4, dataset.id, user))
    assert result["status"] == "full_rebuild", result
    assert result["fallback"]["reason"] == RefusalReason.CUSTOM_EXTRACTION_CONFIG
    prompts, texts = extracted()
    assert prompts == {SAVED_PROMPT}
    assert "ENTLEGACY" in texts and "ENTP10" not in texts
    assert await _fingerprints(dataset.id, first_id, second_id) == [saved, None]

    first_v5 = first_v4.replace("ENTP0", "ENTLATER")
    result = await fresh(cognee.update(first_id, first_v5, dataset.id, user))
    assert result["status"] == "incremental", result
    assert await _fingerprints(dataset.id, first_id, second_id) == [saved, None]
