"""Fakes for the memory-file import: a row store behind add / delete / find, datasets
with permissions, the code graph and the model."""

import json
import re
from contextlib import asynccontextmanager
from types import SimpleNamespace
from uuid import uuid4

from cognee.modules.memory_files import import_memory_files as import_module
from cognee.modules.memory_files import judge as judge_module
from cognee.modules.memory_files.judge import MemoryFileJudgement, StatementJudgement
from cognee.modules.session_distillation.lesson_store import lessons_in_scope
from cognee.tests.unit.modules.memory_files.shop_graph import shop_snapshot

USER = SimpleNamespace(id=uuid4())
DATASET = SimpleNamespace(id=uuid4(), name="memory", owner_id=USER.id)
CODE_DATASET = SimpleNamespace(id=uuid4(), name="code", owner_id=USER.id)

_BLOCK = re.compile(r"^\[(\d+)\] FILE: ", re.MULTILINE)


def judged_blocks(text_input: str) -> list[tuple[int, str, list[str]]]:
    """``(number, statement, candidate lines)`` of each statement of a judge input."""
    starts = [(match.start(), int(match.group(1))) for match in _BLOCK.finditer(text_input)]
    blocks = []
    for position, (start, number) in enumerate(starts):
        end = starts[position + 1][0] if position + 1 < len(starts) else len(text_input)
        block = text_input[start:end]
        statement = re.search(r"^STATEMENT: (.*)$", block, re.MULTILINE).group(1)
        blocks.append((number, statement, re.findall(r"^  (c\d+ \| .*)$", block, re.MULTILINE)))
    return blocks


def pick_top_candidate(number: int, statement: str, candidates: list[str]) -> StatementJudgement:
    """The default model: every statement is a convention about its first candidate."""
    return StatementJudgement(
        number=number,
        usable=True,
        about_codebase=bool(candidates),
        lesson_type="convention",
        anchors=["c1"] if candidates else [],
    )


def install(monkeypatch, snapshot=None):
    """Patch the import's seams; returns what the fakes saw and hold."""
    env = SimpleNamespace(
        rows={},
        added=[],
        deleted=[],
        cognified=0,
        llm_inputs=[],
        judge=pick_top_candidate,
        permissions={
            DATASET.id: {"read", "write", "delete"},
            CODE_DATASET.id: {"read"},
        },
        snapshot=snapshot if snapshot is not None else shop_snapshot(),
    )
    known = {dataset.id: dataset for dataset in (DATASET, CODE_DATASET)}
    known.update({dataset.name: dataset for dataset in (DATASET, CODE_DATASET)})

    async def fake_datasets(datasets, permission, user):
        return [
            known[key]
            for key in datasets
            if key in known and permission in env.permissions[known[key].id]
        ]

    async def fake_add(items, **kwargs):
        env.added.append([item.data_id for item in items])
        env.add_kwargs = kwargs
        for item in items:
            # Metadata comes back from the row as JSON does: tuples are lists.
            env.rows[item.data_id] = SimpleNamespace(
                id=item.data_id,
                text=item.data,
                node_set=json.dumps(kwargs["node_set"]),
                external_metadata=json.loads(json.dumps(item.external_metadata)),
                system_metadata=json.loads(json.dumps(item.system_metadata)),
            )

    async def fake_cognify(**kwargs):
        env.cognified += 1

    async def fake_delete(*, dataset_id, data_id, user, delete_dataset_if_empty):
        env.deleted.append(data_id)
        del env.rows[data_id]
        return {"status": "success"}

    async def fake_find(dataset_id, node_set):
        rows = [
            row
            for row in env.rows.values()
            if (row.system_metadata or {}).get("source") == "memory_file"
        ]
        return lessons_in_scope(rows, node_set)

    async def fake_snapshot():
        return env.snapshot

    @asynccontextmanager
    async def fake_context(dataset_id, owner_id):
        env.graph_context = dataset_id
        yield

    async def fake_llm(text_input, system_prompt, response_model):
        env.llm_inputs.append(text_input)
        return MemoryFileJudgement(
            statements=[env.judge(*block) for block in judged_blocks(text_input)]
        )

    import cognee.api.v1.add as add_module
    import cognee.api.v1.cognify as cognify_module
    from cognee.api.v1.datasets.datasets import datasets as datasets_api

    monkeypatch.setattr(add_module, "add", fake_add)
    monkeypatch.setattr(cognify_module, "cognify", fake_cognify)
    monkeypatch.setattr(datasets_api, "delete_data", staticmethod(fake_delete))
    monkeypatch.setattr(import_module, "get_authorized_existing_datasets", fake_datasets)
    monkeypatch.setattr(import_module, "find_memory_file_lessons", fake_find)
    monkeypatch.setattr(import_module, "code_graph_snapshot", fake_snapshot)
    monkeypatch.setattr(import_module, "set_database_global_context_variables", fake_context)
    monkeypatch.setattr(judge_module.LLMGateway, "acreate_structured_output", fake_llm)
    return env
