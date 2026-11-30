# Docstring pilot — the selected files

This file is the **allowlist**, not a suggestion. `tools/check_docstring_pilot_path.py`
parses the table below and rejects any `path` that is not in it, so
`.github/workflows/docstring_pilot.yml` cannot be pointed at a file the pilot did not
choose. The `docstring-author` skill beside it reads the same table, so the allowlist and
the author's instructions cannot drift apart. Adding a row is a human decision made in a
reviewed PR — the automation never extends this list.

It lives under `docstring-author` rather than somewhere neutral because the author is the
only agent that reads it: the reasons below say what each file was picked to demonstrate,
which is the expected answer, so `docstring-critic` is deliberately kept away from them.

Selection principle: files a developer or a coding agent is likely to open while
*evaluating or integrating* cognee — package entrypoints, public SDK functions, core
abstractions, extension points, and the enum whose members users pass as arguments.
Five files have weak or missing docstrings; five are already documented. Both groups test
whether supported caller benefits are explicit, including what each capability unlocks
and which conditions apply. The critic checks truthfulness and tone; existing coverage
alone does not show that the value is clear.

The first two tables are the original ten-file pilot (RES-28). The third adds Run 1 of
the first circle (RES-106, RES-114): the main path through what `cognee/__init__.py`
exports. `add.py`, `remember.py`, `pipeline.py`, and `SearchType.py` belong to Run 1 too,
but are listed once, in the pilot tables.

Docstring counts below were measured on `dev` (pilot at `3645f2b`, Run 1 at `c796c71`)
and will drift as the repo moves. They record why each file was picked, not a contract.

## Weak or incomplete surfaces

| File | Why it is a high-value docstring surface |
|---|---|
| `cognee/context_global_variables.py` | Imported by 75 modules and the place that decides whether a call runs against an isolated per-dataset graph and vector database, yet it has no module docstring and its two access-control gates (`multi_user_support_possible`, `backend_access_control_enabled`) are undocumented. The inline comment beside the gate says an unsupported backend disables access control, while the code raises `OSError` — a file where paraphrasing a comment instead of reading the code produces a false docstring. |
| `cognee/modules/search/types/SearchType.py` | The enum whose twenty-one members are the `query_type` value users pass to `search()` and `recall()`, with no module, class, or member documentation — so choosing between `HYBRID_COMPLETION` and `GRAPH_COMPLETION` today means reading the retriever implementations. |
| `cognee/shared/data_models.py` | Holds `KnowledgeGraph`, `Node`, and `Edge`, the shapes every LLM extraction call fills in and the baseline a custom `graph_model` is written against, yet 28 of its 41 public models are undocumented and several that are documented are tautological (`"""Knowledge graph."""`). |
| `cognee/infrastructure/llm/LLMGateway.py` | The single seam every LLM call in cognee passes through and the place a new provider is wired in, with all three public gateway methods (`acreate_structured_output`, `create_transcript`, `transcribe_image`) undocumented. |
| `cognee/modules/pipelines/operations/pipeline.py` | The orchestrator that `add`, `cognify`, and `memify` all funnel into; it has no module docstring and its public `run_pipeline_per_dataset` is undocumented, leaving the per-dataset locking and concurrency contract invisible to anyone writing a custom pipeline. |

## Already-documented surfaces

| File | Why it is a high-value docstring surface |
|---|---|
| `cognee/api/v1/add/add.py` | Public ingestion entrypoint: clarify the loading, storage, and permission work it handles for callers, and where further processing is needed. |
| `cognee/api/v1/remember/remember.py` | Primary memory entrypoint: explain which processing steps it combines and when to use dataset or session memory. |
| `cognee/infrastructure/databases/graph/graph_db_interface.py` | Graph backend extension point: explain what an adapter lets callers reuse and which operations and capabilities it must provide. |
| `cognee/infrastructure/engine/models/DataPoint.py` | Graph-node base class: explain how identity, indexing, and versioning choices affect the custom models callers build. |
| `cognee/modules/retrieval/base_retriever.py` | Retrieval extension point: show what the shared retrieval flow handles and what a custom retriever must supply. |

## First circle, Run 1: the main path

| File | Why it is a high-value docstring surface |
|---|---|
| `cognee/api/v1/recall/recall.py` | Memory API read path and the call users and agents make first to get answers back; `recall` and `RecallKwargs` are documented, but the module has no docstring. |
| `cognee/api/v1/improve/improve.py` | Memory API enrichment step after `remember`; it is where callers learn what improving a dataset or session adds and when to run it. |
| `cognee/api/v1/forget/forget.py` | Memory API deletion path; callers need to know exactly what each `ForgetTarget` removes before they call it. No module docstring. |
| `cognee/memory/entries.py` | The entry types (`QAEntry`, `TraceEntry`, `FeedbackEntry`, and others) callers construct to write structured memory; their fields are the contract of the memory API. |
| `cognee/api/v1/cognify/cognify.py` | Low-level graph-building operation under `remember`, with 13 public names; no module docstring and `get_default_tasks` undocumented, so it is unclear which builders are for callers and which are internal. |
| `cognee/api/v1/search/search.py` | Low-level query operation under `recall`, where callers go to pick a `SearchType` directly; no module docstring. |
| `cognee/api/v1/update/update.py` | Low-level operation for replacing data already in a dataset; callers need to know what it reprocesses. No module docstring. |
| `cognee/api/v1/delete/delete.py` | Deprecated low-level delete that forwards to `datasets.delete_data`; the docstring should send callers to the replacement. |
| `cognee/api/v1/prune/prune.py` | Low-level reset of stored data and system state; `prune` is undocumented, and callers must know what it wipes before they run it. |
| `cognee/api/v1/session/session.py` | Session read, feedback, and delete functions behind `cognee.session`; the agent-facing view of session memory. No module docstring. |
| `cognee/modules/session_distillation/distill.py` | Defines `distill_session`, exposed as `cognee.session.distill_session`, which turns a session into lessons; 44 public names, five undocumented, so the caller entrypoint is hard to find. |
| `cognee/infrastructure/session/session_node_set.py` | Pins a session to a node set and defines `SessionNodeSetConflictError`, exported from `cognee`; callers need to know when the conflict is raised. |
| `cognee/modules/session_lifecycle/models.py` | `SessionRecord` and `SessionModelUsage`, exported from `cognee`, are what callers read back about a session and its model usage. |
| `cognee/modules/agent_memory/decorator.py` | The `@agent_memory` decorator, the one-line way to give an agent function memory; no module docstring. |
| `cognee/modules/pipelines/operations/run_tasks.py` | `run_tasks`, the runner custom pipelines call directly; no module docstring, and its helpers sit beside the public entrypoint. |
| `cognee/modules/pipelines/operations/run_parallel.py` | `run_tasks_parallel`, exported for running task lists side by side, is undocumented. |
| `cognee/modules/pipelines/tasks/task.py` | `Task`, the unit every custom pipeline step is wrapped in, is undocumented, though its options (`batch_size`, `enriches`, `needs_llm`) change how the runner treats a step. |
| `cognee/modules/run_custom_pipeline/run_custom_pipeline.py` | `run_custom_pipeline`, the public way to run your own tasks over a dataset; the main extension point. No module docstring. |
| `cognee/pipelines/types.py` | Defines `Drop`, the sentinel a task returns to filter an item out of a pipeline. |
| `cognee/infrastructure/background_tasks.py` | `wait_for_background_tasks`, which callers must await before exit so background `remember` and improve work is not lost. |
| `cognee/api/v1/config/config.py` | `cognee.config`, the setup surface nearly every integration touches before its first call. |
| `cognee/api/v1/datasets/datasets.py` | `cognee.datasets`, the dataset listing, inspection, and deletion surface nearly every integration uses; no module docstring. |
