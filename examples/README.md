# Cognee Examples

Runnable example scripts demonstrating cognee end-to-end — 78 scripts across five folders.
They double as the smoke-test corpus the team uses to verify behaviour across the SDK.

> **New here?** Start with [`guides/simple_cognee_example.py`](guides/simple_cognee_example.py)
> (the canonical `remember → recall` flow), then follow the quickstart map below.

## 🚀 Quickstart map (5 examples to start with)

| Example | What you'll learn |
|---|---|
| [`guides/simple_cognee_example.py`](guides/simple_cognee_example.py) | Canonical `remember → recall` pipeline |
| [`advanced_guides/remember_recall_improve_example.py`](advanced_guides/remember_recall_improve_example.py) | The v1.0 memory API (`remember`, `recall`, `improve`, `forget`) |
| [`guides/agent_memory_quickstart.py`](guides/agent_memory_quickstart.py) | Wrap an LLM agent with cognee memory |
| [`guides/graph_visualization.py`](guides/graph_visualization.py) | Render the resulting knowledge graph |
| [`guides/sessions.py`](guides/sessions.py) | Session-scoped memory via `session_id` |

## 📁 Top-level layout

| Folder | What lives there | Count |
|---|---|---|
| [`guides/`](guides/) | One feature per script: concise, self-contained how-tos | 44 |
| [`advanced_guides/`](advanced_guides/) | Deeper takes on topics a guide already covers | 8 |
| [`demos/`](demos/) | Multiple features stitched into use cases, grouped by topic | 28 |
| [`cookbooks/`](cookbooks/) | Applications you build and keep running: ingest, graph model, UI, live sync, an agent | 6 |
| [`integrations/`](integrations/) | Connector packages and deployment kits that pair cognee with other systems | 2 |

One line each: **guides teach a feature, advanced guides deepen a feature, demos combine
features, cookbooks build an application.** See [Contributing](#-contributing-a-new-example) for the precise category rules.

## 📘 `guides/` — one feature per script

### Getting started
| Script | Demonstrates |
|---|---|
| [`simple_cognee_example.py`](guides/simple_cognee_example.py) | Canonical `remember → recall` flow (start here) |
| [`recall_core.py`](guides/recall_core.py) | `recall` semantics and parameters |
| [`improve_quickstart.py`](guides/improve_quickstart.py) | Graph enrichment before/after `improve()` |
| [`agent_memory_quickstart.py`](guides/agent_memory_quickstart.py) | Wrap an LLM agent with `@cognee.agent_memory` |
| [`no_llm_remember_recall.py`](guides/no_llm_remember_recall.py) | `remember → recall` with no LLM key at all: GLiNER graph + `HYBRID_COMPLETION` recall with `only_context=True` (needs `cognee[gliner]`) |

### Sessions & self-improvement
| Script | Demonstrates |
|---|---|
| [`review_conflicts.py`](guides/review_conflicts.py) | Review dated source facts, print stored conflicts and fact status marks |
| [`resolve_conflicts.py`](guides/resolve_conflicts.py) | Settle a conflict review cannot decide with `list_conflicts` / `resolve_conflict`, and compare recall before and after |
| [`sessions.py`](guides/sessions.py) | Session-scoped memory via `session_id` |
| [`session_node_sets.py`](guides/session_node_sets.py) | Per-project session memory: pin a `node_set` on a session, bridge it with `improve()`, recall with `node_name` |
| [`session_distillation.py`](guides/session_distillation.py) | Distilling a session into durable preferences |
| [`session_project_memory.py`](guides/session_project_memory.py) | Evidence-backed project guidance, structured summaries and opt-in usage tracking |
| [`global_context_index.py`](guides/global_context_index.py) | Building the index with `improve(build_global_context_index=True)` and updating it incrementally |
| [`global_context_index_recall.py`](guides/global_context_index_recall.py) | What `include_global_context_index` adds to `GRAPH_COMPLETION` retrieval |
| [`importance_weight.py`](guides/importance_weight.py) | Boosting specific memories in retrieval ranking |
| [`portable_memory_cogx.py`](guides/portable_memory_cogx.py) | Moving a dataset as a COGX 1.0 (Open Memory Protocol) file: `export(format="cogx_inline")`, `lookup` by identifier, a forget that travels as a tombstone, and the import receipt (no LLM call) |

### Retrieval
| Script | Demonstrates |
|---|---|
| [`hybrid_decomposition.py`](guides/hybrid_decomposition.py) | Context-primed hybrid decomposition for multi-part questions, with a configurable planning prompt |
| [`truth_subspace_reranking.py`](guides/truth_subspace_reranking.py) | Teaching retrieval a preference — truth-weighted reranking on/off |
| [`temporal_recall.py`](guides/temporal_recall.py) | Time-bounded queries with `SearchType.TEMPORAL` |
| [`references_example.py`](guides/references_example.py) | `include_references` — answers with evidence |
| [`nodeset_grouping_example.py`](guides/nodeset_grouping_example.py) | `node_set` grouping for filtered retrieval |
| [`hybrid_retrieval_recall.py`](guides/hybrid_retrieval_recall.py) | `HYBRID_COMPLETION` — passage-focused vs graph-focused context for the same question |

### Graph modeling & extraction
| Script | Demonstrates |
|---|---|
| [`custom_graph_model.py`](guides/custom_graph_model.py) | `graph_model=` on `remember` |
| [`graph_model_from_json.py`](guides/graph_model_from_json.py) | Building a `graph_model` from a JSON schema spec with `graph_model_from_spec` — no model classes |
| [`gliner_demo_llm_free_cognify.py`](guides/gliner_demo_llm_free_cognify.py) | LLM-free graph + summaries with `extractor="gliner_demo"` (needs `cognee[gliner]`) |
| [`custom_data_models.py`](guides/custom_data_models.py) | Custom `DataPoint` subclasses and edges |
| [`custom_prompts.py`](guides/custom_prompts.py) | Overriding the extraction prompt |
| [`custom_chunker.py`](guides/custom_chunker.py) | Your own chunker as the deployment default (`register_chunker`, `DEFAULT_CHUNKER`), with `update()` still replacing only the edited chunks |
| [`custom_tasks_and_pipelines.py`](guides/custom_tasks_and_pipelines.py) | Authoring tasks and composing a pipeline |
| [`ontology_quickstart.py`](guides/ontology_quickstart.py) | Grounding extraction in an OWL ontology |
| [`entity_deduplication.py`](guides/entity_deduplication.py) | Merging duplicate entities (dry-run, then real) |
| [`consolidate_entity_descriptions_example.py`](guides/consolidate_entity_descriptions_example.py) | Deprecated: `review_conflicts.py` reviews facts instead and leaves descriptions as extracted |
| [`low_level_llm.py`](guides/low_level_llm.py) | Direct LLM-gateway structured output and optional scrubbed call export |

### Ingestion
| Script | Demonstrates |
|---|---|
| [`web_url_content_ingestion_example.py`](guides/web_url_content_ingestion_example.py) | Ingesting a URL with `preferred_loaders` (needs network) |
| [`multimedia_audio_image_processing_example.py`](guides/multimedia_audio_image_processing_example.py) | Audio + image ingestion (bundled assets) |
| [`image_ocr_extraction.py`](guides/image_ocr_extraction.py) | Vision transcription + OCR text for an image |
| [`code_graph_example.py`](guides/code_graph_example.py) | Code-graph pipeline + `SearchType.CODE` |
| [`coding_lessons.py`](guides/coding_lessons.py) | First lessons of a repository, read with gate and stamp status |
| [`gmail.py`](guides/gmail.py) | Ingest Gmail with the bundled SDK connector, incremental sync and delete propagation (needs `cognee[gmail]`) |
| [`dropbox.py`](guides/dropbox.py) | Sync one Dropbox folder by its folder id with the bundled SDK connector (no extra) |
| [`evernote.py`](guides/evernote.py) | Sync an Evernote account's notes with the bundled SDK connector, from a token you already hold; a note trashed or deleted at Evernote is forgotten on the next sync (needs `cognee[evernote]`) |
| [`telegram.py`](guides/telegram.py) | Ingest the messages a Telegram bot sees with the bundled SDK connector, incremental sync and forget when the bot leaves a chat (needs a bot token) |
| [`google_drive.py`](guides/google_drive.py) | Ingest a Drive folder with the bundled SDK connector (needs `cognee[google-drive]`) |
| [`google_calendar.py`](guides/google_calendar.py) | Ingest a Google Calendar with the bundled SDK connector, incremental sync through Google's sync token (needs `cognee[google-calendar]`) |
| [`slack.py`](guides/slack.py) | Ingest a Slack channel with the bundled SDK connector: a thread is one document and the messages without replies of one day are one document, a new message re-renders only its thread or day, and a deleted message is forgotten when the next sync walks the whole channel |
| [`obsidian.py`](guides/obsidian.py) | Ingest a local Obsidian vault with the bundled SDK connector: an edited note replaces its old version and a deleted note is forgotten on the next sync |
| [`vercel.py`](guides/vercel.py) | Ingest one Vercel project's deployments with the bundled SDK connector and ask which deploy failed and why; a deployment deleted at Vercel is forgotten on the next sync (needs a Vercel token) |
| [`presort_downloads.py`](guides/presort_downloads.py) | Presorting a messy folder before ingestion: `remember(dry_run="presort")`, then ingest the report |

### Visualization
| Script | Demonstrates |
|---|---|
| [`graph_visualization.py`](guides/graph_visualization.py) | Rendering the graph — all seeding modes |
| [`semantic_memory_map.py`](guides/semantic_memory_map.py) | The Semantic memory-map view |
| [`schema_inventory.py`](guides/schema_inventory.py) | Schema/entity inventory side panel |
| [`memory_provenance.py`](guides/memory_provenance.py) | The memory-provenance graph |

### Backends & deployment
| Script | Prerequisite |
|---|---|
| [`local_ollama_example.py`](guides/local_ollama_example.py) | `ollama serve` + two pulled models — fully local |
| [`turso_local_example.py`](guides/turso_local_example.py) | Relational, graph, vector and session cache all on the Turso rewrite engine (`cognee[turso]`); `ingest` / `verify` / `cleanup` phases show persistence across a restart |
| [`s3_storage.py`](guides/s3_storage.py) | Your S3 bucket + AWS credentials |

## 🎓 `advanced_guides/` — the same topic, deeper

Each script names the simpler guide it builds on and states what it adds.

| Script | Builds on | What it adds |
|---|---|---|
| [`remember_recall_improve_example.py`](advanced_guides/remember_recall_improve_example.py) | `guides/simple_cognee_example.py` + `guides/improve_quickstart.py` | Nine-step tour of the full v1.0 memory API |
| [`conversation_session_persistence_example.py`](advanced_guides/conversation_session_persistence_example.py) | `guides/sessions.py` | Recalls across two sessions, then persists both into the graph |
| [`session_distillation_demo.py`](advanced_guides/session_distillation_demo.py) | `guides/session_distillation.py` | Eight-message session, hybrid recall, post-distillation verification |
| [`global_context_index_smoke_demo.py`](advanced_guides/global_context_index_smoke_demo.py) | `guides/global_context_index.py` + `guides/global_context_index_recall.py` | 12-turn fixture, three-question sweep, pass/fail verdict |
| [`temporal_awareness_example/`](advanced_guides/temporal_awareness_example/) | `guides/temporal_recall.py` | Bundled real documents, the extracted Timestamp nodes, and TEMPORAL vs hybrid answers side by side |
| [`ontology_reference_vocabulary/`](advanced_guides/ontology_reference_vocabulary/) | `guides/ontology_quickstart.py` | Bundled OWL + texts as a constraining vocabulary |
| [`simple_document_qa/`](advanced_guides/simple_document_qa/) | `guides/simple_cognee_example.py` | Q&A over a real 150 KB document |
| [`truth_centroid_slots_demo.py`](advanced_guides/truth_centroid_slots_demo.py) | `guides/truth_subspace_reranking.py` | Centroid slots, epochs, and rebuilds behind truth-subspace reranking |

## 🍳 `cookbooks/` — applications you build and keep running

A cookbook is named after the application it builds, not the feature it uses. The newer
cookbooks share one shape: one short script that remembers your real accounts or folders
with `remember()`, then runs one agent over that memory with `recall()`.

| Cookbook | What you get |
|---|---|
| [`personalized_email/`](cookbooks/personalized_email/) | Granola + Gmail memory and a draft agent that answers an email with what you discussed, what you promised, and in your own tone |
| [`company_brain/follow_up_agent/`](cookbooks/company_brain/follow_up_agent/) | Granola + Gmail + Linear memory and an agent that turns your latest call into next steps (owner, team, deadline, tracked issue) and posts them to Slack |
| [`self_hosted_companion/`](cookbooks/self_hosted_companion/) | A chat companion that remembers your notes folder and every earlier chat |
| [`import_agent_sessions/`](cookbooks/import_agent_sessions/) | Your Claude Code and Codex session history in one memory, answered over every agent at once and over each alone |
| [`google_workspace_memory/`](cookbooks/google_workspace_memory/) | Google Calendar + Gmail + Drive memory and an agent that prepares your client meetings: which orders are late or at risk, why, and what to say |

### [`company_brain/`](cookbooks/company_brain/) — one memory for a whole company
| Script | Demonstrates |
|---|---|
| [`follow_up_agent/follow_up_agent.py`](cookbooks/company_brain/follow_up_agent/follow_up_agent.py) | The follow-up agent above ([guide](cookbooks/company_brain/follow_up_agent/README.md)) |
| [`docs_code_conversations/company_brain_demo.py`](cookbooks/company_brain/docs_code_conversations/company_brain_demo.py) | The README onboarding tour: a text fact, a code graph, and a rule stated in a session — distilled, then answered from a fresh session |
| [`company_qa/company_qa.py`](cookbooks/company_brain/company_qa/company_qa.py) | Your SQL database, ticket export and docs folder linked into one graph by a custom graph model, answered across, served in the UI and queried from Claude Code or Codex over MCP; `setup.py` adds a sample company to try it on ([guide](cookbooks/company_brain/company_qa/README.md)) |

## 🎯 `demos/` — features combined into use cases

Every demo lives in a topic folder.

### [`comprehensive_example/`](demos/comprehensive_example/) — everything at once
| Script | Demonstrates |
|---|---|
| [`cognee_comprehensive_example.py`](demos/comprehensive_example/cognee_comprehensive_example.py) | Three sources, node sets, ontology, filtered recall — stitched together |

### [`agentic/`](demos/agentic/) — agents reasoning over memory
| Script | Demonstrates |
|---|---|
| [`agentic_reasoning_procurement_example.py`](demos/agentic/agentic_reasoning_procurement_example.py) | Research-then-decide over `node_set`-categorized memory: scoped recalls per category, then an LLM decision justified by the evidence |

### [`sessions/`](demos/sessions/) — session memory in action
| Script | Demonstrates |
|---|---|
| [`session_flow_stepwise_demo.py`](demos/sessions/session_flow_stepwise_demo.py) | Narrated five-stage trace of the memory loop |
| [`live_session_context_feedback_demo.py`](demos/sessions/live_session_context_feedback_demo.py) | Learning lessons from conversation feedback, live |
| [`agentic_session_context_demo.py`](demos/sessions/agentic_session_context_demo.py) | Learning agent-profile lessons from tool/action traces |
| [`session_feedback_example.py`](demos/sessions/session_feedback_example.py) | The session feedback API surface (`get_session`, `add_feedback`, …) |
| [`session_feedback_lifecycle_demo/`](demos/sessions/session_feedback_lifecycle_demo/) | Full feedback-loop application (FastAPI backend + frontend) |

### [`feedback/`](demos/feedback/) — feedback signals and what they do to the graph/ranking
| Script | Demonstrates |
|---|---|
| [`feedback_score_shifting_example.py`](demos/feedback/feedback_score_shifting_example.py) | Feedback nudging retrieval scores, with a beta sweep |
| [`skill_feedback_loop/`](demos/feedback/skill_feedback_loop/) | Skills scored, improved, and re-applied in a loop |

### [`conflicts/`](demos/conflicts/) — dated fact review and recall
| Script | Demonstrates |
|---|---|
| [`review_conflicts_demo.py`](demos/conflicts/review_conflicts_demo.py) | Recall before and after conflict review, then restore an earlier value with newer evidence and inspect the stored marks |

### [`ingestion_and_migration/`](demos/ingestion_and_migration/) — getting external data in
| Script | Demonstrates |
|---|---|
| [`dlt_ingestion_example.py`](demos/ingestion_and_migration/dlt_ingestion_example.py) | Six [dlt](https://dlthub.com/) ingestion modes + ontology (needs `cognee[dlt]`) |
| [`simple_relational_database_migration_example/`](demos/ingestion_and_migration/simple_relational_database_migration_example/) | SQL → knowledge graph (small schema) |
| [`complex_relational_database_migration_example/`](demos/ingestion_and_migration/complex_relational_database_migration_example/) | SQL → knowledge graph (richer schema, optional ontology) |
| [`migrate_from_mem0/`](demos/ingestion_and_migration/migrate_from_mem0/) | Importing mem0 memories into cognee |
| [`migrate_from_letta_and_zep/`](demos/ingestion_and_migration/migrate_from_letta_and_zep/) | Importing Letta (MemGPT) agent files and Zep / Graphiti exports into cognee |

### [`custom_pipelines/`](demos/custom_pipelines/) — pipeline composition
| Script | Demonstrates |
|---|---|
| [`custom_cognify_pipeline_example.py`](demos/custom_pipelines/custom_cognify_pipeline_example.py) | Replacing the default `cognify` task list |
| [`custom_pipeline_single_object_example.py`](demos/custom_pipelines/custom_pipeline_single_object_example.py) | Deferred-call pipeline pattern with typed `DataPoint`s |
| [`relational_database_to_knowledge_graph_migration_example.py`](demos/custom_pipelines/relational_database_to_knowledge_graph_migration_example.py) | Migration config + tuned recalls |
| [`dynamic_steps_resume_analysis_hr_example.py`](demos/custom_pipelines/dynamic_steps_resume_analysis_hr_example.py) | Self-coded run stages toggled per run, over a CV corpus |
| [`organizational_hierarchy/`](demos/custom_pipelines/organizational_hierarchy/) | Org-chart ingestion — high-level and low-level variants |

### Standalone
| Script | Demonstrates |
|---|---|
| [`graph_completion_to_hybrid.py`](demos/graph_completion_to_hybrid.py) | `GRAPH_COMPLETION` triplets fed into `HYBRID_COMPLETION` context + answer, side by side |

### [`permissions/`](demos/permissions/) — multi-tenancy (set `ENABLE_BACKEND_ACCESS_CONTROL=True`)
| Script | Demonstrates |
|---|---|
| [`tenant_role_setup_example.py`](demos/permissions/tenant_role_setup_example.py) | Creating tenants and assigning roles |
| [`tenant_role_constraints_example.py`](demos/permissions/tenant_role_constraints_example.py) | What a role may not do |
| [`user_permissions_and_access_control_example.py`](demos/permissions/user_permissions_and_access_control_example.py) | The full ACL surface across users, roles, tenants |
| [`data_access_control_example.py`](demos/permissions/data_access_control_example.py) | Retrieval filtered by ACL, `PermissionDeniedError` paths |

## 🔌 `integrations/` — cognee alongside other systems

| Entry | What it is |
|---|---|
| [`README.md`](integrations/README.md) | Data-source connectors (Gmail, Slack, Notion, Drive, Confluence, …) — shipped as `cognee-community` packages on the DLT ingestion path |
| [`docker-sandbox-kit/`](integrations/docker-sandbox-kit/) | Supervisor ↔ worker memory handover across containers, two cognee users under ACL ([`demo/supervisor_worker_handover.py`](integrations/docker-sandbox-kit/demo/supervisor_worker_handover.py)) |
| [`daytona/`](integrations/daytona/) | The same handover on Daytona cloud sandboxes as a fork chain — host-scoped Secret, domain allow list, cognee baked into a snapshot ([`handover.py`](integrations/daytona/handover.py)) |

## ⚙️ Running an example

```bash
# Install dev environment
uv sync --dev --all-extras --reinstall

# Configure API keys (one-time)
cp .env.template .env
# edit .env: set LLM_API_KEY (your OpenAI key) at minimum

# Run any example
uv run python examples/guides/simple_cognee_example.py
```

For non-OpenAI providers (Anthropic, Bedrock, Ollama, fastembed, …) see
[the cognee docs](https://docs.cognee.ai), the [Ollama model matrix guide](../docs/ollama_models.md), and `.env.template`.

## 🤝 Contributing a new example

Pick the folder by these rules:

**`guides/`** — teaches exactly one functionality. Three criteria: **(1) single feature** —
one API surface, one lesson; **(2) concise** — one linear flow, readable top-to-bottom in one
sitting; **(3) self-contained** — runnable from the get-go, every input inline. Reading a
bundled file, a remote store, or a third-party account disqualifies it; a pip extra or a
startable local service (Neo4j, Postgres, Ollama) is fine as a documented prerequisite, and
writing output the script creates itself is always fine. *Coverage exception:* if a topic's
only possible script can't be self-contained (binary media, S3), it still becomes the topic's
basic guide.

**`advanced_guides/`** — a guide on a topic **that already has a simpler guide**, going deeper
while staying on that one topic. May be long and may read bundled files, but the docstring must
name the basic guide it builds on and state what it adds.

**`demos/`** — multiple cognee features stitched together, or a realistic scenario/use case.
Lives in a topic subfolder (`agentic/`, `sessions/`, `feedback/`, `conflicts/`, `ingestion_and_migration/`,
`custom_pipelines/`, `permissions/`) — never loose at the `demos/` root. Scenario folders keep
their own `data/`. If your demo really demonstrates one feature and its length is padding,
it's a guide that grew — trim it.

**`cookbooks/`** — an application someone would keep running, named after what it builds
("Personalized email", not "Sessions with preferences"). Each cookbook folder is
self-contained, so it can be copied out as a starting point: a `README.md` and one script
that runs on the reader's own data, using cognee's connectors where they exist. If it presents a feature rather than leaving the reader with a
tool, it's a demo.

Research-grade proofs of concept don't belong in `examples/` — keep experiment drivers on a
branch or in the issue that tracks the research.

Then: make sure it runs with `uv run python <path>` after `uv sync` and a configured `.env`,
and add a row to the matching table in this README.

See [`CONTRIBUTING.md`](../CONTRIBUTING.md) for the broader contribution flow.

---

## 🧪 Adding a Mocked Test for a New Example

Every script in `examples/guides/` has a corresponding mocked test under
`cognee/tests/examples/guides/`.  These tests run in CI with **zero real API
calls** — LLM completions and vector embeddings are fully mocked.

### Quick anatomy

| Layer | Where | What it does |
|---|---|---|
| Mock harness | [`cognee/tests/utils/mock_llm.py`](../cognee/tests/utils/mock_llm.py) | `mock_cognee_llm`, `mock_cognee_embeddings`, `clean_cognee_state` fixtures |
| conftest | [`cognee/tests/examples/conftest.py`](../cognee/tests/examples/conftest.py) | Sets lightweight backends (`lancedb`, `networkx`, `sqlite`) + re-exports fixtures |
| Test files | `cognee/tests/examples/guides/test_<name>.py` | One file per guide script |

### Step-by-step

1. **Create the test file** at `cognee/tests/examples/<folder>/test_<name>.py`.

2. **Use the shared fixtures** — they are auto-available from the `conftest.py`:

   ```python
   import importlib.util
   from pathlib import Path
   import pytest

   def _load_example(rel_path: str):
       path = Path(__file__).parents[4] / rel_path
       spec = importlib.util.spec_from_file_location("example_module", path)
       module = importlib.util.module_from_spec(spec)
       spec.loader.exec_module(module)
       return module

   @pytest.mark.asyncio
   async def test_my_example_runs_without_error(
       mock_cognee_llm, mock_cognee_embeddings, clean_cognee_state
   ):
       module = _load_example("examples/guides/my_example.py")
       await module.main()   # or module.run(), depending on the script
   ```

3. **Assert output shape** where the guide returns a value:

   ```python
   result = await module.main()
   assert isinstance(result, list)   # adapt to your example
   ```

4. **Skip expensive or credential-gated examples** rather than making them
   fail:

   ```python
   if not os.getenv("COGNEE_TEST_RUN_S3"):
       pytest.skip("Requires AWS credentials. Set COGNEE_TEST_RUN_S3=1 to enable.")
   ```

5. **Tolerate visualization side-effects** — several guides write HTML files.
   Wrap the call:

   ```python
   try:
       await module.main()
   except (OSError, FileNotFoundError):
       pass   # .artifacts/ dir may not exist in CI
   ```

### Running locally

```bash
# All mocked guide tests (fast, no API keys needed)
uv run pytest cognee/tests/examples/guides/ -v

# Single test
uv run pytest cognee/tests/examples/guides/test_recall_core.py -v

# Include the S3 test (requires real AWS creds)
COGNEE_TEST_RUN_S3=1 uv run pytest cognee/tests/examples/guides/test_s3_storage.py -v
```

### Fixture reference

| Fixture | Purpose |
|---|---|
| `mock_cognee_llm` | Replaces `get_llm_client()` — all `LLMGateway.acreate_structured_output` calls return deterministic mocked values |
| `mock_cognee_embeddings` | Replaces `get_embedding_engine()` — `embed_text()` returns `[0.1] * 1536` per chunk |
| `clean_cognee_state` | Calls `cognee.prune.prune_system(metadata=True)` before **and** after each test for isolation |
