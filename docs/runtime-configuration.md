# Runtime configuration

See [`.env.template`](../.env.template) for the settings and their documented defaults.

## Important Configuration

### Environment Setup
Copy `.env.template` to `.env` and configure. Cognee finds the file once per process, at import, searching the working directory and its parents first, then the cognee package directory and its parents (`cognee/shared/env_file.py`). Each search stops at the project root, the nearest directory with a `.git` or `pyproject.toml`, so a `.env` above a project is never loaded; with no such marker (a plain folder of scripts) it continues up to the filesystem root. `COGNEE_ENV_FILE=/path/to/file` skips the search and loads that file (a path that is not a file raises at import). Values from the file take precedence over variables already set in the shell, for settings classes and `os.getenv` reads alike, so a project `.env` is the single source of truth wherever the environment happens to be installed. The path that was loaded (or "No .env file found") is logged at info on import.

```bash
# Minimal setup (defaults to OpenAI + local file-based databases)
LLM_API_KEY="your_openai_api_key"
LLM_MODEL="openai/gpt-6-luna"  # Default model
```

**Important**: If you configure only LLM or only embeddings, the other defaults to OpenAI. Ensure you have a working OpenAI API key, or configure both to avoid unexpected defaults.

**No key at all** is also a working setup: with no LLM and no embedding credentials configured, cognify extracts the graph with the local GLiNER demo model (`pip install "cognee[gliner]"` recommended; without it the CPU runtime installs itself on first use; see [LLM-free graph extraction](memory-internals.md#llm-free-graph-extraction-gliner-demo)) and embeds with a local model through fastembed, a core dependency (`perplexity-ai/pplx-embed-v1-0.6b`: a 0.7 GB download, 1024 dimensions, chunks capped at 512 tokens unless `EMBEDDING_MAX_COMPLETION_TOKENS` is set, a few chunks per second on a laptop CPU); models download on first use (a warning names the model, its size and the cache location while that happens; both models are kept in the Hugging Face hub cache, default `~/.cache/huggingface/hub`, which `HF_HOME` moves for both, with `FASTEMBED_CACHE_PATH` overriding it for fastembed alone), and `recall()` without a `query_type` routes only to search types that run without an LLM, defaulting to `HYBRID_COMPLETION` with `only_context=True` (the assembled prompt instead of an answer). The switch is per half — `GRAPH_EXTRACTOR=auto` (default) resolves on the LLM key, embeddings resolve on "nothing configured and no LLM key" — so setting any credential or any embedding setting takes that half back to the configured provider. The env vars that disable the preflight (`COGNEE_SKIP_PREFLIGHT`, `COGNEE_SKIP_CONNECTION_TEST`, `MOCK_EMBEDDING`) also disable this rerouting (`keyless_local_defaults_apply()`): a mocked or deliberately partial config is honoured, not replaced.

Default databases (no extra setup needed):
- **Relational**: SQLite (metadata and state storage)
- **Vector**: LanceDB (embeddings for semantic search)
- **Graph**: Ladybug (knowledge graph and relationships)

LanceDB creates new vector collections with `float16` vectors. Existing collections continue serving reads and writes at their stored precision after an upgrade.

All stored in `.venv` by default. Override with `DATA_ROOT_DIRECTORY` and `SYSTEM_ROOT_DIRECTORY`.

### Switching Databases

#### Relational Databases
```bash
# PostgreSQL (requires postgres extra: pip install cognee[postgres])
DB_PROVIDER=postgres
DB_HOST=localhost
DB_PORT=5432
DB_USERNAME=cognee
DB_PASSWORD=cognee
DB_NAME=cognee_db
```

#### Vector Databases
Supported in-tree: lancedb (default), pgvector, turso.

**LanceDB payload schema migrations.** When a payload model changes (a field added or removed on `IndexSchema`, a type or nullability change), the stored `payload` struct is evolved in place by `cognee_db_workers/lancedb_schema_evolution.py` (its module docstring is the reference: Lance schema evolution on the payload column alone, vectors never read, `payload` present at every committed version, rows another process wrote during the run repaired by fragment, which is why compaction leaves a table mid-migration alone, interrupted runs finished by the next one, nothing partial). It runs proactively on every cognee version change (`run_migrations`, schema reads only, every table visited before one error names the failures) and reactively when a write hits LanceDB's schema-drift errors (`create_data_points`); in subprocess mode on the worker's handle (`OP_TABLE_EVOLVE_PAYLOAD`), with the model's required fields carried apart from the relaxed storage schema. Index collections are compared against `IndexSchema`, `TruthCentroid_vector` against its own model (`_resolve_collection_payload_schema`). A table whose vectors are not the configured width is refused with `StoredVectorWidthMismatchError` (a re-embedding, not a schema migration). Commits through pylance, so it needs the pylance line matching lancedb's Lance core, like compaction. Others (ChromaDB, Qdrant, Weaviate, Milvus, …) are community adapters — install from https://github.com/topoteretes/cognee-community and register via `use_vector_adapter` before setting `VECTOR_DB_PROVIDER`, otherwise cognee raises "Unsupported vector database provider".
**Re-embedding a dataset.** A dataset records the embedding model that built it (in its `dataset_database` row's `vector_database_connection_info`) and refuses any other (`EmbeddingDimensionMismatchError`, compared by vector width). `reembed_dataset(dataset_id)` (`cognee/modules/data/methods/reembed_dataset.py`) moves it to the deployment's configured embedding model, or to the one of an `embedding_config` passed to it, without re-ingesting: every collection of the dataset's vector store is rebuilt from the text its index rows hold (`cognee/tasks/storage/reembed_collections.py`), so the cost is one embedding per stored row and no LLM call, and the graph is not touched. Each collection is embedded into a staging collection first and replaced only once every one is staged, so a failure before that (the embedding provider, a row with no text) leaves the dataset as it was, with what was embedded so far discarded. From its start until it finishes the record carries the progress and every other entry into the dataset raises `DatasetReembedIncompleteError`; after an interrupted call, or one that failed while replacing, calling the function again with the same model continues where it stopped. An operation already inside the dataset is not stopped, so run it where nothing else uses the dataset. A dataset with a truth subspace is refused (`CogneeValidationError`): its centroids and the chunks' coordinates in the graph are computed from vectors and are not rebuilt. The dataset's routing rows are removed, and copied again (`copy_dataset_routes`) when the new model is the deployment's and the routing collection has its width; after an `EMBEDDING_MODEL` change that collection keeps the old width until it is dropped (`prune_dataset_routes`), so drop it before re-embedding the datasets. It works on LanceDB, pgvector and Turso (an adapter needs `get_collection_names` and `get_data_point_ids`), only with backend access control on (off, the datasets share one store), checks no permission, and has no SDK, CLI or HTTP surface: it is a utility for maintenance scripts.

**Shorter vectors per collection (`VECTOR_COLLECTION_DIMENSIONS`).** Off by default: every collection keeps the embedding model's full length. The setting is a JSON object from collection names to vector lengths, for example `VECTOR_COLLECTION_DIMENSIONS='{"Entity_name": 512, "EntityType_name": 512}'`. A text is still embedded once, at the model's length; a collection named here keeps the first N numbers of each vector, made unit length again, and a query is cut the same way for each collection it searches or scores, so no extra embedding call is made. Cutting a vector is only right for an embedding model trained so that the first numbers of a vector carry its meaning on their own (Matryoshka representation learning); for any other model a cut vector ranks poorly. The cost, measured on 22,805 short texts embedded with a 1,024-number model trained this way, as the share of the full-length top 10 still found: 768 numbers 0.96-0.97, 512 numbers 0.92-0.93, 384 numbers 0.89-0.92, 256 numbers 0.85-0.89; the 1-bit index with ten times the hits adds no further loss. Each name must have the form `<Class>_<field>` and each length must be between 1 and the model's length; `DatasetRoute_text` and `GlobalContextSummary_text` take the same length or are both left out (routing rows are copies of the summary vectors). LanceDB and pgvector apply it; any other vector store refuses to start while it is set. A name that is no collection's does nothing. A collection keeps the length it was created with: a setting that disagrees with a stored collection is refused on write and on search (`CollectionVectorLengthMismatchError`), and `reembed_dataset(dataset_id)` rebuilds the dataset's collections at the lengths set now. When the routing collections are explicitly set shorter, re-embedding with the deployment model also shortens the shared `DatasetRoute_text` collection before refreshing routing rows. It preserves the routes for other datasets. The collection is shortened only while it holds the model's full length; at any other length (another model wrote it, or the setting was raised) routing stays off with a warning until the collection is dropped (`prune_dataset_routes`).

**Local default embedding model change.** The local default was `BAAI/bge-small-en-v1.5` (384 dimensions) and is now `perplexity-ai/pplx-embed-v1-0.6b` (1024), which should provide better accuracy. The data migration `reembed_local_default_embedding_model` re-embeds, on upgrade, each dataset recorded as built with the previous default, and only where the local default is in force (no embedding setting, no usable LLM key). A configured model is used as it is and its datasets are left alone. To keep the previous model, set `EMBEDDING_PROVIDER=fastembed` and `EMBEDDING_MODEL=BAAI/bge-small-en-v1.5` before upgrading: the migration then has nothing to do. The migration runs with the others (server start, the first `remember()` or `cognify()`, `cognee-cli upgrade`), downloads the model on first use, and embeds on the CPU, so a large dataset takes a while and writes wait for it. A dataset it cannot re-embed (a truth subspace, a vector store other than LanceDB, pgvector and Turso, a row without text, a model that cannot be downloaded) is recorded as failed and writes to it are blocked; the error names the way out, which is that setting when the dataset is as it was and another run when it stopped while replacing collections. An interrupted re-embed is finished by the next run. If the previous model was set in between, a re-embed that had replaced nothing yet is undone, and one that had started replacing collections fails until it is finished without the setting. The migration reads the installation's settings, not a per-call `embedding_config`. An installation that kept the previous model and drops the setting later is not migrated again (the dataset is already stamped): call `reembed_dataset(dataset_id)` for each dataset then. Datasets whose record names no model (built before cognee 1.6.0) are left alone. With backend access control off the one shared store is not re-embedded: the migration raises with the same setting. `cognee-cli downgrade postgres_graph_source_ref_tables` re-embeds the datasets with the previous default, for going back to an older release. The migration runner enters a dataset without the embedding-model check for this (`runner._dataset_context`), and the re-embed it runs takes no dataset lock (`reembed_dataset_in_context`): the runner already holds the dataset's queue slot.
```bash
# PGVector (requires postgres extra)
VECTOR_DB_PROVIDER=pgvector
VECTOR_DB_URL=postgresql://cognee:cognee@localhost:5432/cognee_db
```

#### Graph Databases
Supported: ladybug (default), neo4j, ladybug-remote, turso (local file, requires the turso extra), postgres_demo (demo; `postgres` is an accepted alias)

**Amazon Neptune moved out of core.** The `neptune` and `neptune_analytics` providers and the `cognee[neptune]` extra are no longer part of cognee; setting either provider now raises "Unsupported graph database provider" / "Unsupported vector database provider". To keep using them, `pip install cognee-community-hybrid-adapter-neptune` and import its `register` module before using cognee (`from cognee_community_hybrid_adapter_neptune import register`). Provider names, the `neptune-graph://<GRAPH_ID>` endpoint and the stored data layout are unchanged, and Neptune still requires `ENABLE_BACKEND_ACCESS_CONTROL=false`. See the [package README](https://github.com/topoteretes/cognee-community/tree/main/packages/hybrid/neptune).

```bash
# Neo4j (requires neo4j extra: pip install cognee[neo4j])
GRAPH_DATABASE_PROVIDER=neo4j
GRAPH_DATABASE_URL=bolt://localhost:7687
GRAPH_DATABASE_NAME=neo4j
GRAPH_DATABASE_USERNAME=neo4j
GRAPH_DATABASE_PASSWORD=yourpassword

# Remote Ladybug
GRAPH_DATABASE_PROVIDER=ladybug-remote
GRAPH_DATABASE_URL=http://localhost:8000
GRAPH_DATABASE_USERNAME=your_username
GRAPH_DATABASE_PASSWORD=your_password

# Postgres (requires postgres extra: pip install cognee[postgres])
# DEMO, not production-ready — see the warning below.
# Does not support raw Cypher queries or natural language search.
# The legacy value `postgres` still resolves to this same adapter.
GRAPH_DATABASE_PROVIDER=postgres_demo
GRAPH_DATABASE_URL=postgresql+asyncpg://cognee:cognee@localhost:5432/cognee_db
```

> **⚠️ Warning:** Using Postgres as a graph store is currently a demo feature and is not production-ready. Use it to demo keeping relational metadata, PGVector, and graph state in a single Postgres service, but rely on a graph-native backend such as Kuzu or Neo4j for production workloads.
>
> Interested in further development or production use of Postgres as a graph database? Write to us at social@cognee.ai to explore the options.

**Upgrading a Postgres graph to the `kg_*` tables.** The Postgres graph adapter (`postgres_demo`) now keeps a graph in the `kg_*` tables (`cognee/infrastructure/databases/graph/postgres_demo/tables.py`). Earlier releases kept it in `graph_node`, `graph_edge`, `graph_node_source_ref`, `graph_edge_source_ref` and `graph_metadata`. The data migration `postgres_graph_kg_tables` converts each dataset's graph on upgrade (server start, the first `remember()` or `cognify()`, `cognee-cli upgrade`): a database per dataset, a schema per dataset with the shared handlers, and the one shared graph with access control off. With access control on, the default graph database (`GRAPH_DATABASE_NAME`) belongs to no dataset and is converted on every such run too: an earlier release created its tables there, and the health check opens it. pgvector's tables are not touched, also when they are in the same database or schema. Everything is copied inside Postgres in batches of 5,000 rows, each its own transaction that records how far it got, so memory does not grow with the dataset and a stopped run continues where it stopped. The new tables' foreign keys are checked once, after the copy, and their lookup indexes are built once at the end. The last transaction compares the row counts of old and new and drops the old tables; until then they stay complete, and a dataset that is not converted yet is refused with `PostgresGraphPreviousLayoutError`, its writes blocked, until a run converts it. A conversion fails only for something a later run can get past (the environment, another writer), never for the content of the data: a row the new tables cannot hold (an edge whose node is gone, a source ref key of no known format, and the other kinds listed in `cognee/modules/migrations/README.md`) is left out, logged at warning level with its count per kind, and kept as stored in the dataset's `kg_conversion_left_out` table, which is safe to drop once looked at; the final count check includes those rows, so a row lost any other way still fails the conversion. Plan for the disk: until the last transaction the old and the new graph tables exist side by side, so a conversion needs free space for the converted graph on top of the WAL Postgres keeps (up to `max_wal_size`). A conversion that runs out of space fails with the old tables complete and continues once space is freed. A process of an older release that writes to the dataset while it converts is caught before anything is dropped: the conversion then fails, keeps the old tables and copies again on the next run. The next two entries change the vectors where they are: `remove_edge_text_vectors` drops the edge-text collection (`EdgeType_relationship_name`) from every vector store, and `pgvector_bit_indexes` gives every pgvector collection the 1-bit index in place of the full-precision one, the default vector store's included. That index build is serial and within the server's `maintenance_work_mem`, which the migration does not raise: while a collection's index graph fits in it the index is built in memory, and once it outgrows it the build goes on on disk, much more slowly (Postgres logs "hnsw graph no longer fits into maintenance_work_mem after N tuples"), so raise it, before the upgrade, to what the server can give one maintenance operation. There is no way back from the graph conversion or the edge-text removal: both entries have no `down`, so `cognee-cli downgrade` refuses any target below them; restore a backup taken before the upgrade to return to an older release.

#### Turso

Turso supports local database files for the relational DB, graph store, vector store, and session cache. See [Turso setup](turso-local.md#setup) for provider settings, journal modes, and engine limits.

#### Session Cache
```bash
# Session/conversation cache backend: sqlite (default), turso, postgres, redis, tapes
CACHE_BACKEND=sqlite
# Optional explicit SQLAlchemy URL for sqlite/turso/postgres cache backends (overrides defaults)
CACHE_DB_URL=postgresql+asyncpg://cognee:cognee@localhost:5432/cognee_db
# Session-search execution mode: concurrent (default) or sequential
SESSION_SEARCH_MODE=concurrent
```

See [retrieval internals](retrieval-internals.md#session-search-modes) for session search modes and completion behavior.

### Memory & Performance Tuning Flags

Four flags trade memory features for speed. Know what each turns off before flipping it:

| Flag (default) | Turns off when disabled | Cost of disabling |
|---|---|---|
| `PERSONALIZATION_ENABLED=false` | Per-user preference personalization: one `UserPreference` node per user+dataset with weighted `prefers` edges, retrieval ranking multiplied by those weights, stated-preference text injected into LLM prompts, and the `improve()` stage that folds ratings into weights (the per-turn 1-5 rating question itself is part of automatic feedback analysis — gated by `AUTO_FEEDBACK`, not this flag — so the rating is produced and stored even before personalization is switched on) | Off by default, so nothing is lost until you opt in. When on, ranking strength comes from `PERSONALIZATION_INFLUENCE` (default 0.3, valid range [0, 1] — out-of-range values are rejected at startup); personalization also needs a user and a single resolved dataset in context, so multi-dataset searches never personalize |
| `CACHING=true` | The entire session-memory layer: `remember(session_id=...)` raises, `recall()` loses session history and the session-cache short-circuit, `agent_memory` session options error, and `AUTO_FEEDBACK` becomes moot | You lose the fast session write path and self-improving memory — only the slower add+cognify path remains. Do not benchmark cognee with this off; that measures cognee with its memory layer removed |
| `AUTO_FEEDBACK=true` | The automatic per-turn analysis: one structured-output LLM call after each answered query that detects implicit feedback, guides later retrievals, and feeds `improve()`'s agent-context lessons | Memory stops self-tuning from conversation signals. Session store/recall itself keeps working — this is the flag to disable for low-latency reads, since the per-turn LLM call dominates default read latency |
| `DATASET_QUEUE_ENABLED=true` | The per-process cap on concurrent datasets (`DATASET_QUEUE_MAX_CONCURRENT`, default 6), subprocess-engine release on scope exit (kept warm for `SUBPROCESS_IDLE_TTL_SECONDS`, default 600; closed at once when 0), and pinning of in-use engines against cache eviction. Only engages when `ENABLE_BACKEND_ACCESS_CONTROL` is on (its default) — with access control off the flag is a no-op either way | Saves minor per-operation overhead, but embedded engines become unbounded: file-lock leaks and mid-use engine eviction under parallel multi-dataset load. Safe only for single-dataset scripts |

`AUTO_FEEDBACK` is only consulted when `CACHING=true`. If reads feel slow on defaults, set `AUTO_FEEDBACK=false` and keep `CACHING=true` — that keeps session memory while removing the per-turn LLM call.

### LLM Provider Configuration

Supported providers: OpenAI (default), Azure OpenAI, Google Gemini, Anthropic, AWS Bedrock, Ollama, LM Studio, Custom (OpenAI-compatible APIs)

#### OpenAI (Recommended - Minimal Setup)
```bash
LLM_API_KEY="your_openai_api_key"
LLM_MODEL="openai/gpt-6-luna"  # default; or gpt-5.6-terra, gpt-5-mini, gpt-4o, etc.
LLM_PROVIDER="openai"
```

#### Azure OpenAI
```bash
LLM_PROVIDER="azure"
LLM_MODEL="azure/gpt-4o-mini"
LLM_ENDPOINT="https://YOUR-RESOURCE.openai.azure.com/openai/deployments/gpt-4o-mini"
LLM_API_KEY="your_azure_api_key"
LLM_API_VERSION="2024-12-01-preview"
```

#### Google Gemini (no extra required)
```bash
LLM_PROVIDER="gemini"
LLM_MODEL="gemini/gemini-2.0-flash-exp"
LLM_API_KEY="your_gemini_api_key"
```

#### Anthropic Claude (requires anthropic extra)
```bash
LLM_PROVIDER="anthropic"
LLM_MODEL="claude-sonnet-5-5"
LLM_API_KEY="your_anthropic_api_key"
```

#### Ollama (Local - requires ollama extra)
```bash
LLM_PROVIDER="ollama"
LLM_MODEL="llama3.1:8b"
LLM_ENDPOINT="http://localhost:11434"  # bare host; /v1 only with the instructor framework
LLM_API_KEY="ollama"
EMBEDDING_PROVIDER="ollama"
EMBEDDING_MODEL="nomic-embed-text:latest"
EMBEDDING_ENDPOINT="http://localhost:11434/api/embed"
HUGGINGFACE_TOKENIZER="nomic-ai/nomic-embed-text-v1.5"
```

#### Custom / OpenRouter / vLLM
```bash
LLM_PROVIDER="custom"
LLM_MODEL="openrouter/deepseek/deepseek-r1"
LLM_ENDPOINT="https://openrouter.ai/api/v1"
LLM_API_KEY="your_api_key"
```
OpenRouter model ids change over time (the `:free` tier especially) — check `https://openrouter.ai/api/v1/models` for a current slug. Embeddings are a separate catalogue at `https://openrouter.ai/api/v1/embeddings/models` and must be configured separately; see the OpenRouter block in `.env.template`.

#### AWS Bedrock (requires aws extra)
```bash
LLM_PROVIDER="bedrock"
LLM_MODEL="anthropic.claude-3-sonnet-20240229-v1:0"
AWS_REGION="us-east-1"
AWS_ACCESS_KEY_ID="your_access_key"
AWS_SECRET_ACCESS_KEY="your_secret_key"
# Optional for temporary credentials:
# AWS_SESSION_TOKEN="your_session_token"
```

#### Embedding worker over RabbitMQ

See the [embedding worker guide](embedding-worker.md) for setup, configuration, and failure behavior.

#### LLM Rate Limiting
```bash
LLM_RATE_LIMIT_ENABLED=true
LLM_RATE_LIMIT_REQUESTS=60  # Requests per interval
LLM_RATE_LIMIT_INTERVAL=60  # Interval in seconds
LLM_MAX_CONCURRENT_REQUESTS=0  # Max requests in flight at once per model; 0 = unlimited (default)
```
The RPM limiter bounds how many requests *start* per interval; `LLM_MAX_CONCURRENT_REQUESTS` bounds how many are *running* at once, which is what a serial backend (Ollama, llama.cpp, a small vLLM server) needs. It is off for every provider until set, applies per model (stages routed to the same model share its slots) and per process.

`AUTO_RATE_LIMIT` (default `true`) throttles through the RPM limiter by itself when a provider shows overload (a rate-limit error, a timeout, or HTTP 429/503/529), with one warning each time throttling starts. Throttling lasts until no overload has been seen for 900 s for LLM calls, or 300 s for embedding calls, longer than the longest wait between two embedding retries, so a rejected request is retried while throttling still holds. Each side throttles on its own, so overload on one side never slows the other. `AUTO_RATE_LIMIT=false` turns it off for both.

#### Embedding Rate Limiting
```bash
EMBEDDING_MAX_CONCURRENT_REQUESTS=128  # Embedding requests in flight at once, per process; 0 = no cap (default 128 for hosted APIs, 16 for openai_compatible, 4 for Ollama / LM Studio / fastembed, unless set)
EMBEDDING_RATE_LIMIT_ENABLED=false  # Throttle all the time instead of only after an overload
EMBEDDING_RATE_LIMIT_REQUESTS=60  # Requests per interval while throttling (default 60)
EMBEDDING_RATE_LIMIT_INTERVAL=60  # Interval in seconds
```
`EMBEDDING_MAX_CONCURRENT_REQUESTS` is one cap for every embedding call in the process (indexing, vector migrations, query embeddings). Indexing write batches admitted at once follow the cap, as many as request slots, so a slow vector store holds back embedding; with the cap at 0 they are bounded by half of the memory free to the process (the machine's, or a container's remaining limit when smaller), so set 0 only on a machine with ample resources. Unless set, the cap comes from the provider, never from `EMBEDDING_ENDPOINT`, and its values from a benchmark (`cognee/tests/performance/embedding_concurrency_benchmark.py`). Hosted APIs get 128: against OpenAI (`text-embedding-3-large`) throughput was flat from 32 requests in flight up to no cap, and 128 was as fast as no cap with calls three times shorter (1.6 s against 4.7 s) and the event loop far less blocked, which matters when query embeddings or API requests share the process with a large ingestion. `openai_compatible` gets 16: TEI on an NVIDIA L4 ran at full speed with 16 requests of 32 texts, exactly its default queue limit of 512 texts, and from 32 it answered 429, which throttled the run four to six times slower. Set `EMBEDDING_PROVIDER=openai_compatible` for a self-hosted server so it gets this cap, and raise the cap if your server queues more. Ollama, LM Studio and fastembed get 4: Ollama with `nomic-embed-text` on a 14-core CPU served about 950 texts a minute at any cap from 1 to 64. The local cap of 4 covers Ollama's default of one request at a time (`OLLAMA_NUM_PARALLEL=1`) and LM Studio's default of 4 parallel requests (Max Concurrent Predictions); if you raise either, raise `EMBEDDING_MAX_CONCURRENT_REQUESTS` to match. Each request carries up to `EMBEDDING_BATCH_SIZE` (32) texts, so the cap × 32 texts must embed within the 60 s request timeout: at 4, Ollama has 128 texts queued at most, about 18 s at 7 texts/s, while 16 failed with timeouts. Set both values to what your provider or machine sustains. The throttled rate of 60 requests a minute fits the lowest paid tiers of OpenAI, Azure OpenAI and Gemini (1M tokens a minute, about 100 requests of 32 chunks); with a known, smaller quota set `EMBEDDING_RATE_LIMIT_REQUESTS` to it.

#### Local LLM call capture

Set `LLM_CALL_CAPTURE_ENABLED=true` to write local JSONL records to
`<DATA_ROOT_DIRECTORY>/llm_calls` or an absolute path set in `LLM_CALL_CAPTURE_DIRECTORY`.
Capture defaults to metadata only. Set `LLM_CALL_CAPTURE_INCLUDE_CONTENT=true` to include
scrubbed prompts, inputs, and outputs. Set `LLM_CALL_CAPTURE_SCRUB_CONTENT=false` to store
included content as raw text.

Scrubbing needs the `capture-scrub` extra (`pip install "cognee[capture-scrub]"`) and the local
English name detection model (`python -m spacy download en_core_web_sm`); the root Docker image
includes both. The writer uses Presidio and that model offline.
Faker gives a detected name a consistent alias within a call, and other detected identifiers
get placeholders. Each detected value is replaced wherever it appears in the call's prompt,
input, and output, in any letter case, including ids such as `first_last`. A name's single
words are replaced only when capitalized or in capitals, and never when they are common or
calendar words, so June Brown's alias leaves "June 2026" and "brown paper" alone; a lowercase
lone surname can therefore remain. Scrubbed records carry `content_scrubbed: true`. JSON retains its nesting,
and detected numeric identifiers become placeholder strings. The prompt hash and character
counts describe the original content. If the model is missing or scrubbing fails, capture
writes only metadata. Scrubbing runs on the writer thread and takes up to about two seconds
for a large extraction call; while 1000 calls wait to be scrubbed, new calls are recorded as
metadata only, with a warning at most once a minute that counts them.

Detection uses English names and a set of identifier patterns (emails, phone numbers, credit
cards, URLs, IP addresses, IBANs, US social security numbers, Italian fiscal codes, Spanish NIF
and NIE numbers) and can miss personal data. Locations are not detected, so street addresses
pass through, and neither are other national ids. Leak rates measured for the scrubber cover names only.

#### Embedding request timeouts

LiteLLM and OpenAI-compatible embeddings wait up to 600 seconds for a free connection. That wait has its own timeout, so a request that waited long is still sent with its full read timeout. On HTTP transports that support separate timeouts, `EMBEDDING_ATTEMPT_TIMEOUT` sets the connect, write and read timeouts in seconds (default `60`, finite and positive). Increase it for a slow self-hosted endpoint.

For OpenAI, Azure OpenAI and LiteLLM proxy requests, an endpoint that accepts connections but sends no data gets three attempts in about 187 seconds at the defaults, excluding queueing and connection setup. Some adapters apply their own timeouts. For example, LiteLLM 1.105 uses 300 seconds for Gemini batch embeddings. Transient errors are retried until at least three attempts and 128 seconds have elapsed. Authentication and budget errors fail immediately.

#### Proxy LLM call capture

Set `LLM_CALL_CAPTURE_ENABLED=true`, `LLM_CALL_CAPTURE_SINK=proxy`, and
`LLM_CALL_CAPTURE_PROXY_URL` to the full HTTP(S) `/capture` URL. Set
`LLM_CALL_CAPTURE_TENANT_ID` to the UUID of the customer this server belongs to. Every
record is sent with it, and without it nothing is captured. Proxy mode sends
schema-v2 records in the background and follows the product telemetry opt-out.
The content fields default to null. With `LLM_CALL_CAPTURE_INCLUDE_CONTENT=true`,
the worker scrubs the system prompt, input, and output together for each call.
`LLM_CALL_CAPTURE_SCRUB_CONTENT` controls the file sink only. If scrubbing fails,
the proxy batch carries metadata with null content fields.

#### Instructor Mode (Structured Output)
```bash
# LLM_INSTRUCTOR_MODE controls how structured data is extracted
# Each LLM has its own default (e.g., gpt-4o models use "json_schema_mode")
# Override if needed:
LLM_INSTRUCTOR_MODE="json_schema_mode"  # or "tool_call", "md_json", etc.
```

### Structured Output Framework
```bash
# litellm_native (default): plain litellm, schema-native response_format
# with prompted-JSON fallback — no instructor in the call path
STRUCTURED_OUTPUT_FRAMEWORK="litellm_native"

# Or use Instructor (legacy, via litellm; requires instructor extra: pip install cognee[instructor])
STRUCTURED_OUTPUT_FRAMEWORK="instructor"

# Or use BAML (requires baml extra: pip install cognee[baml])
STRUCTURED_OUTPUT_FRAMEWORK="baml"
BAML_LLM_PROVIDER=openai
BAML_LLM_MODEL="gpt-4o-mini"
BAML_LLM_API_KEY="your_api_key"
```

### Storage Backend

The default `STORAGE_BACKEND` is `local`.

```bash
# S3 example: pip install "cognee[aws,postgres]"
STORAGE_BACKEND="s3"
AWS_REGION="us-east-1"
AWS_ACCESS_KEY_ID="your_access_key"
AWS_SECRET_ACCESS_KEY="your_secret_key"
DATA_ROOT_DIRECTORY="s3://your-bucket/cognee/data"
SYSTEM_ROOT_DIRECTORY="s3://your-bucket/cognee/system"
```

```bash
# Azure Blob Storage example: pip install "cognee[azure,postgres]"
STORAGE_BACKEND="azure"
# Or AZURE_STORAGE_ACCOUNT_NAME with AZURE_STORAGE_ACCOUNT_KEY or AZURE_STORAGE_SAS_TOKEN
AZURE_STORAGE_CONNECTION_STRING="DefaultEndpointsProtocol=https;AccountName=...;AccountKey=...;EndpointSuffix=core.windows.net"
DATA_ROOT_DIRECTORY="az://your-container/cognee/data"
SYSTEM_ROOT_DIRECTORY="az://your-container/cognee/system"
```

For either cloud example, configure your [Postgres connection](#relational-databases) and set these database options. Vectors use the default `lancedb` provider.

```bash
DB_PROVIDER="postgres"
GRAPH_DATABASE_PROVIDER="postgres_demo"
GRAPH_DATASET_DATABASE_HANDLER="postgres_graph_shared"
```

Create the Azure container before starting the API. The API checks that it can list blobs before serving requests. To try either setup, run the [hybrid retrieval example](../examples/guides/hybrid_retrieval_recall.py) with these settings.

For session caching with a cloud system root, set `CACHE_BACKEND=postgres`. With `CACHE_DB_URL` unset, the session cache uses the same `DB_*` settings as the relational database.

Both examples use the `postgres` extra and share one Postgres database between `DB_PROVIDER=postgres` and the `postgres_demo` graph. With access control enabled, `postgres_graph_shared` gives each dataset its own graph schema in that database. See [Graph databases](#graph-databases) for the scope of Postgres graph support.

With `SYSTEM_ROOT_DIRECTORY` on an S3 bucket or an Azure container, use Postgres for relational data and LanceDB or pgvector for vectors. LanceDB keeps its tables in object storage. Server-backed graph providers, including Neo4j and `ladybug-remote` (also named `kuzu-remote`), connect to their configured server URL. SQLite and embedded `ladybug` and `kuzu` require local database paths, as does the graph backend for `turso`. To keep using the embedded defaults, set `SYSTEM_ROOT_DIRECTORY` to a local directory and keep `DATA_ROOT_DIRECTORY` on the bucket. Existing setups that kept SQLite or Ladybug files in the bucket can download those files into the new local system root, or move to Postgres and Neo4j.

## Security Considerations

Several security environment variables in `.env`:
- `MAX_USER_API_KEYS` - Maximum keys per user or plugin-agent (default: 100). Set before starting the process. Lowering it keeps existing keys usable and blocks new ones until the count is below the limit.
- `ACCEPT_LOCAL_FILE_PATH` - Allow a path in `raw_data` to be read with the server's own access: a local file or directory, cognee's own data root included, or an `s3://` object read with cognee's AWS credentials. One gate, `local_file_paths_accepted()` in `cognee/tasks/ingestion/save_data_item_to_storage.py`, applied before anything is read or listed (`resolve_data_directories` refuses a directory or S3 prefix before walking it): an explicit value is honoured on every surface; unset, a local caller (the SDK, the CLI, the MCP server over stdio) keeps the code default (True) while a network caller is refused: every API request, and every MCP tool call served over `sse` or streamable `http`, whatever the bind address. The gate reads the remote-caller signal (`cognee/modules/operations/remote_caller.py`), set by the API middleware per request and by the MCP server's `RemoteCallerMiddleware`; a task a request starts keeps it. It does not read the operation origin, which stays `api` / `mcp` for `pipeline_runs` and telemetry. With the gate closed, `add()` decides each caller string once, at its entry, by shape alone (`screen_server_paths` in `cognee/tasks/ingestion/screen_server_paths.py`, also run by the dry-run estimator and the MCP client's API-mode upload): a web URL or connection string goes on, a server path (`file://`, `s3://`, or a string that is only a path: one token that starts with a root, `~`, `./`, `../` or a drive and holds a separator after its first character, such as `/etc/passwd` or `~/x`, or a root hidden file such as `/.env`, while `/start`, `CI/CD` and `docs/../x` are text) is refused whether or not it exists, and anything else becomes literal text, so no later step can look it up and no reply reveals whether a path exists. There is no exemption for cognee's storage: a caller's path into it is refused like any other. The documents of a repository cognee cloned from a URL are the one path form that passes without the gate: `resolve_data_directories` marks them `DataItem.cognee_path`, since the caller named a URL and cognee produced the paths. Uploads, text and web URLs are unaffected: they are stored under cognee's data root first and loaded from there, and the loader (`data_item_to_text_file`) applies no policy of its own, since everything it receives is cognee's copy or already admitted by the gate. `PATCH /update` takes the new version as an upload, so a document in a dataset shared with the caller is updated by upload under the dataset's write permission alone
- `COGNEE_ALLOWED_LOCAL_FILE_ROOTS` - Optional `os.pathsep`-separated allowlist of directories local paths may be read from, applied once a path is accepted at all (over HTTP that needs `ACCEPT_LOCAL_FILE_PATH=true`). Unset (default) means any accepted local path is read, so a local repo or document tree can be ingested from anywhere; with the gate open, a path-looking string that does not exist is still ingested as text (closed, a path-only string is refused, see above). When set, paths outside the listed roots are rejected (or ingested as text on the non-strict `add()` path); cognee's own data/system/cache/logs/repos roots are always allowed. Set it when paths are accepted from untrusted callers.
- `ALLOW_HTTP_REQUESTS` - Allow outbound URL fetching and remote repository cloning. Unset: disabled for API requests, enabled for SDK/CLI/MCP calls. Set `true` in the server environment to enable URL ingestion over the API; a set value overrides the default on every surface. Only `true`, `1`, `yes` or `on` enable it; any other value (`false`, or a misspelling) disables it, and a blank value counts as unset (`opt_in_setting` in `cognee/tasks/web_scraper/ssrf_protection.py`, shared with `ALLOW_DATABASE_INGESTION`). The refusal is HTTP 403 and names the setting; `add()` and `remember()` check their inputs before any work starts (`require_http_requests_allowed_for`), so a `run_in_background=True` call is refused in its response instead of starting a run that fails later. Connectors (Slack, Notion, Google, Linear, the GitHub App) are not under the API default, since they only call their providers' fixed hosts: they work unset or blank and stop only when a set value disables it (`require_outbound_http` in `cognee/modules/integrations/outbound.py`); the GitHub App's clones of the `github.com` URLs it builds from GitHub's own repository names run as `background` work for the same reason. This does not disable LLM or embedding provider calls.
- `ALLOW_DATABASE_INGESTION` - **Database ingestion by network callers is off by default.** A `postgresql://`, `mysql://`, `sqlite:///` (any `DB_CONNECTION_PATTERNS` scheme) string posted to `POST /api/v1/add` or `POST /api/v1/remember`, or passed to an MCP tool served over `sse` or streamable `http`, is refused with 422 `DatabaseIngestionDisabled` unless the server sets `ALLOW_DATABASE_INGESTION=true` (a change from releases before 1.6.6, which accepted it); the SDK, CLI and MCP server over stdio ingest databases with the variable unset. The gate reads the same remote-caller signal as `ACCEPT_LOCAL_FILE_PATH`. The reason: the connection is made from the server, with its network position, and a network caller is whoever can reach it. `false` refuses connection-string sources on every surface, and so does any other set value that is not `true`, `1`, `yes` or `on` (a misspelling fails closed); a blank value counts as unset. Connection strings that point at cognee's own storage are refused whatever the setting: SQLite files inside its data/system/cache/logs/repos roots or configured database paths, and network databases on a server its relational, vector, graph or cache settings use, matched by server and not by database name (the per-dataset Postgres handlers keep every dataset's database on one server). A server is recognised two ways. By credentials: a string carrying one of cognee's own username/password pairs (the relational, vector and graph settings' fields and the vector, graph and cache URLs) is refused on any host, which needs no address and so holds under aliases the address check cannot know and under DNS rebinding; it cannot cover a server that admits clients without a password or another role with access to cognee's databases. By address: the host resolved and compared with cognee's servers' addresses on the same port, where every loopback address, `0.0.0.0`/`::`, an IPv4-mapped IPv6 address and whatever this machine's hostname resolves to count as this machine. The address check is best-effort: it cannot list every address of this machine (on Debian-family hosts the hostname resolves to `127.0.1.1` alone) or of the database host (the host's LAN address behind the compose default `DB_HOST=host.docker.internal`), so an operator who turns the switch on relies on the credential refusal, on cognee's databases not accepting passwordless clients, and on network egress rules. Network callers are further held to public servers: with the switch on, an API request or an MCP call over `sse` / streamable `http` is admitted only when every address the host resolves to is globally routable (`is_blocked_ip` in `cognee/tasks/web_scraper/ssrf_protection.py`, shared with URL fetching). A host that is, or resolves to, a loopback, private, link-local (the cloud metadata address `169.254.169.254` included), carrier-grade NAT (`100.64.0.0/10`), reserved, multicast or unspecified address is refused with 422 `DatabaseSourceRefused`, and so is one that does not resolve, with the same message and no address in it, so the refusal is not a probe of internal DNS names. Nothing on the server's own network is reachable through the switch alone: an internal database is ingested with the SDK, CLI or MCP over stdio, which keep `localhost` and private addresses because their caller already owns the machine, or by setting `ALLOW_PRIVATE_DATABASE_HOSTS` (next entry). For a network caller the connection is pinned to the address that was checked, so a name whose record changes between the check and the connect (DNS rebinding) leads nowhere new: Postgres takes every checked address as libpq's `hostaddr`, tried in order, and keeps the host name for TLS verification; for the other drivers the first address replaces the host in the URL (`_pin_to_addresses`). A local caller's connection string reaches the driver as written, so `mysql://…@localhost` keeps the Unix socket. Egress rules on the workers that run ingestion remain the second layer. A `sqlite:///` path must be an existing regular file (the driver would otherwise create it) and may not carry the `uri` option. A network connection string must name its server as the URL host and may carry only the `sslmode`, `connect_timeout`, `application_name` and `charset` options. Driver errors are reported by exception class only (`DatabaseSourceUnreachable`), with the full error in the server log.
- `ALLOW_PRIVATE_DATABASE_HOSTS` - **Off by default.** Lets network callers (API requests, MCP over `sse` / streamable `http`) also ingest databases on the server's own network, for a self-hosted deployment whose source databases sit on `localhost`, the docker-compose network or a private link (VPC peering, Tailscale). Read only when `ALLOW_DATABASE_INGESTION=true`; only `true`, `1`, `yes` or `on` turns it on. With it on, the public-servers rule also admits loopback (`127.0.0.0/8`, `::1`), private (`10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`, IPv6 unique-local `fc00::/7`) and carrier-grade NAT (`100.64.0.0/10`) addresses (`_PRIVATE_NETWORKS` in `cognee/tasks/ingestion/create_dlt_source.py`). Still refused: link-local addresses (the cloud metadata address `169.254.169.254` included), reserved, multicast and unspecified addresses, hosts that do not resolve, and cognee's own storage, whose checks run first. The risk it accepts: anyone who can call the server can connect to any database the server reaches on its network, so the own-storage address check being best-effort matters more (keep cognee's databases behind a password). The API server logs a warning at startup when it is on. Leave it unset on a multi-tenant deployment.
- `ALLOW_CYPHER_QUERY` - Allow raw Cypher queries, the CYPHER and NATURAL_LANGUAGE search types (default: False). Off by default because raw Cypher lets any user with read access run arbitrary queries, up to remote code execution; enable only when all users are trusted
- `FILE_ENCRYPTION_ENABLED` - Enable application-layer encryption for files under `DATA_ROOT_DIRECTORY` (default: `false`). See [File encryption](file-encryption.md) for setup and scope.
- `COGNEE_LOG_SEARCH_HISTORY` - Write every answered `search()` and `recall()` call as plaintext question and answer rows to the relational database (default: True). Read at call time. Set it to `false` when question or answer text must stay out of the history, since answers can quote source chunks. See [search history retention and deletion](memory-internals.md#search-history-retention-and-deletion).
- `ENABLE_BACKEND_ACCESS_CONTROL` - Multi-tenant isolation (default: True). When `true`, API auth is required and per-user/dataset DB isolation is enabled. When `false`, single-user mode: shared DBs and auth off unless overridden.
- `REQUIRE_AUTHENTICATION` - Explicit auth override. Unset (default): follows `ENABLE_BACKEND_ACCESS_CONTROL`. `false` is ignored when `ENABLE_BACKEND_ACCESS_CONTROL=true`. For a single-user deployment with auth off, set `ENABLE_BACKEND_ACCESS_CONTROL=false` (and optionally `REQUIRE_AUTHENTICATION=false`).
- `AUTH_TOKEN_COOKIE_SECURE` - `Secure` attribute on the auth cookie the login route writes (`true` or `false`, default false; anything else raises at import). The cookie is the session; `Secure` stops a browser sending it over plain http. Set it to `true` on any deployment served over TLS, including behind a TLS-terminating proxy, since cognee itself sees plain http there and cannot infer it. Leave it `false` only for `http://localhost`, where a browser will not store a `Secure` cookie.
- `REFRESH_TOKEN_LIFETIME_SECONDS` - How long a browser login lasts without being used (default: 604800, 7 days). An access token is valid for `JWT_LIFETIME_SECONDS` (default 3600) and cannot be extended, so the login route also sets a refresh cookie (the auth cookie's name with `_refresh` appended) that `POST /api/v1/auth/refresh` exchanges for a new access token; the web UI does this on its own when a request returns 401. Each use restarts the time. The cookie has the auth cookie's attributes except its path, which is the path of the login, refresh and logout routes (`/api/v1/auth`), so the browser sends the token to those routes only. The path is taken from the login request as the server sees it: behind a reverse proxy that serves the API under a path prefix, start the server with that prefix (`uvicorn --root-path`), or the browser will not send the cookie and logins will not be renewed. The token is stored hashed in the relational database: `POST /api/v1/auth/logout` deletes it, and a password change or an inactive user makes it unusable. It is also tied to `FASTAPI_USERS_JWT_SECRET`: changing the secret signs every browser out, and with the secret unset (a random one per process) every restart does. Bearer token and API key clients are unaffected: the refresh token is only ever sent as a cookie.
- `REFRESH_TOKEN_MAX_LIFETIME_SECONDS` - How long a browser login lasts in total, however often it is used (default: 2592000, 30 days). `REFRESH_TOKEN_LIFETIME_SECONDS` restarts with every use, so on its own a copied refresh cookie could be kept alive for good by using it once a week; this setting ends the login a fixed time after it started, and the user logs in again. Both settings have to be a positive whole number of seconds: the server does not start with any other value.
- MCP server authentication - Over `sse` and streamable `http` the MCP server serves no caller that has not authenticated, whatever `REQUIRE_AUTHENTICATION` and `ENABLE_BACKEND_ACCESS_CONTROL` say: those describe the API, and an MCP port is reachable by whoever can connect to it. A request without a valid `Authorization: Bearer` token gets 401 before any tool runs (`_build_http_app` in `cognee-mcp/src/server.py` refuses to build the app with no authentication mounted); `/health` stays open and stdio is unchanged. What the token is follows where the users live (`_network_auth`): in direct mode an access token from a sign-in with a cognee account (the server is its own OAuth authorization server, `cognee-mcp/src/oauth.py`) or one of the account's API keys; in API mode (`--api-url`) a credential of the cognee API, checked with `GET /api/v1/users/me` on every request without following redirects, the returned user id being the caller's identity (the cognee API and a Cognee Cloud tenant both serve that route and both refuse it without a valid credential, also with authentication off); connected to Cognee Cloud (`--serve-url`) the cloud API key the server itself uses, whose callers share that one account under the fixed caller name `cognee-cloud`. In API mode the one HTTP client keeps no cookies and drops `X-Api-Key` / `X-Tenant-Id` on a redirect to another origin. Each tool call, and the background work it starts, runs as that caller (`cognee-mcp/src/caller.py`): in direct mode as the cognee user, in API mode with the caller's credential and never with the server's `--api-token`, which is used over stdio only. Sign-in tokens last `JWT_LIFETIME_SECONDS` and are renewed under the same `REFRESH_TOKEN_LIFETIME_SECONDS` / `REFRESH_TOKEN_MAX_LIFETIME_SECONDS` limits as a browser login; only their SHA-256 is stored (as for codes and pending login ids), in files under `SYSTEM_ROOT_DIRECTORY/mcp_oauth`, a directory readable by the server's user only. The account has to be active at every request and renewal, not only at sign-in. A refresh token is used once, and one presented again ends the whole login; revoking either token of a login ends it. A client that names another server as the token's `resource` is refused. Expired entries are removed from disk at each sign-in; nothing else removes a registered client or a started login that was never completed, which anyone who reaches the port can create. The password check runs in a worker thread. The default user can sign in only when `DEFAULT_USER_PASSWORD` is set. In direct mode the server does not start while no active account has a password or an API key, and does not start with an active superuser whose password is the public `default_password` (every superuser is checked, and the error names the account) unless both the bind address and `MCP_BASE_URL` are loopback (then it warns); Docker containers bind `0.0.0.0`, so they never start with it. `docker-compose.yml` sets that public password for the API, publishes the API and MCP ports on loopback only, and starts the MCP service once the API is healthy; the MCP service needs `DEFAULT_USER_PASSWORD` set in `.env` before the first start. Any MCP client may register itself, so the login page names the client and the address the user is sent back to. Authentication says who a caller is, not what they may read: with `ENABLE_BACKEND_ACCESS_CONTROL=false` all users share one store, and signed-in callers can read each other's data. Sign-in state is on this server's disk, so several MCP servers share logins only if they share that directory
- `MCP_BASE_URL` - The address clients reach the MCP server at over `sse` / `http` in direct mode (e.g. `http://localhost:8001`, `https://mcp.example.com`). Sign-in redirects the browser to it and it is the issuer in the server's OAuth metadata. Unset, a loopback bind uses its own address; any other bind (the Docker image binds `0.0.0.0`) stops the server at start with an error naming the setting, since a published port or a proxy's address cannot be known from inside. It has to be https unless its host is `localhost`, `127.0.0.1` or `[::1]`; a plain-http address elsewhere stops the server at start. Its host and origin, with its own scheme, pass the Host/Origin guard without being repeated in `MCP_ALLOWED_HOSTS`
- `MCP_ALLOWED_REDIRECT_URIS` - Direct mode: the redirect addresses an MCP client may register with, as comma-separated patterns (`http://localhost:*`, `https://claude.ai/api/mcp/auth_callback`; `*` matches any port, or any path under the one given). Unset (default), any client may register, as MCP clients expect, and only addresses that carry user information or use a script or `file:` scheme are refused. Set, a client registers and is known to the server only when every one of its addresses matches, so the server redirects a browser to those addresses only (`register_client` and `get_client` in `cognee-mcp/src/oauth.py`). Set it on a server other people can reach

For production deployments, review and tighten these settings.

## Debugging & Troubleshooting

### Debug Configuration
- Set `LITELLM_LOG="DEBUG"` for verbose LLM logs (default: "ERROR")
- Enable debug mode: `ENV="development"` or `ENV="debug"`
- Disable telemetry: `TELEMETRY_DISABLED=1`. It also turns off the telemetry dlt sends to its own endpoint during dlt ingestion (connectors, database and CSV sources), by defaulting `RUNTIME__DLTHUB_TELEMETRY=false`; cognee also defaults `LOAD__DELETE_COMPLETED_JOBS=true`, so dlt keeps no copy of loaded rows in its load packages. Both are environment defaults set before cognee builds a dlt source or pipeline (`apply_dlt_runtime_defaults` in `cognee/tasks/ingestion/dlt_utils.py`) and apply to the whole process, a host application's own dlt pipelines included: a value already in the environment wins, one set only in dlt's `config.toml` does not, and a process that used dlt before cognee's first dlt call (a `@dlt.source` or `sql_database()` the caller built) has already started dlt's telemetry, so set `RUNTIME__DLTHUB_TELEMETRY=false` yourself there. A failed load keeps its package until the same pipeline runs again. `drop_dlt_dataset` (`cognee/tasks/ingestion/ingest_dlt_source.py`) deletes what dlt keeps of one dataset, its staging database and pipeline directories; `forget()` does not call it.
- Telemetry events use the existing operation-origin context: `sdk`, `cli`, `mcp`, `api`, or `background`. An explicit `TELEMETRY_ORIGIN` (e.g. `cloud`) overrides it. `TELEMETRY_ORIGIN=cloud` (set by Cognee Cloud for every tenant pod, in the `cognee-tenant-operator` Helm charts in cloud-backend) selects the cloud profile, a versioned metadata-only contract (`cognee/shared/telemetry_schema.py`, `CLOUD_SCHEMA_VERSION`; policy CLO-799; field list in `docs/cloud-telemetry-contract.md`): an event leaves only when `CLOUD_EVENT_MODELS` maps it to a strict Pydantic model (run milestones and memory/search outcomes), and only with the fields that model declares; an undeclared field or a value that fails its check is removed alone, the rest of the event still goes, and each removal is counted in `CLOUD_REJECTIONS` by event and field path, never by value. Identity and environment (`user_id`, `tenant_id`, agent fields, `schema_version`, `telemetry_origin`) are built by `send_telemetry` only (`cognee_version` stays the emitter's own value: recovery reports `unknown`), validated too (a bad one drops the event), and no event property can override them. A cloud event carries no dataset names, session ids or their fingerprints, database URLs, `anonymous_id` / `persistent_id` (`anonymous_id` is sent as `""`, a key the proxy requires), API-key hash or `connected_*`. Any failure in the contract drops the event and never reaches the caller. Every other origin keeps the full payload, unchanged.
- Events are sent in batches by one background thread (`cognee/shared/telemetry_sender.py`). Each event is encoded when queued: one that is not JSON or exceeds 16 KiB is dropped alone. The queue keeps at most 10,000 events / 1 MiB (oldest dropped first), and a request carries at most 100 events / 64 KiB. Network errors and 5xx are retried; a 4xx drops the batch, never retried or split into single events. Rate limits are the proxy's job.
- Every event carries `is_agent`, `agent_owner_id` and `agent_plugin`, read off the `User` passed to `send_telemetry` (`cognee/modules/integrations/agent_identity.py`). An agent is a child user with its own API key, such as a provisioned plugin, so its `user_id` is the agent itself; `agent_owner_id` is the owning user and `agent_plugin` the plugin key of an agent the provision route minted (its email is tagged `<key>+plugin.<parent_id>@cognee.agent`, so any plugin counts, no server list; an agent provisioned before the tag counts under one of the frozen `BUILTIN_PLUGINS` keys) or `"custom"` (an agent's free-text name is never sent; under the cloud profile below a plugin key outside `BUILTIN_PLUGINS` is sent as `"custom"` too). A bare id cannot be told apart from a human's, so emitters pass the model, not `user.id` (a unit test enforces it). API error events take the caller `get_authenticated_user` stores on `request.state.user`; a deployment that overrides `get_authenticated_user` must store it too, or its error events carry no user. The same dependency calls `bind_trace_owner(user)` (`cognee.modules.observability`), which marks the request's spans in the in-memory trace buffer as that user's; `GET /api/v1/activity/spans` returns only traces owned by the caller and their own agents, and none without an owner, so an override that skips the call leaves that endpoint empty (never shared).
- `Pipeline Run` events follow the dataset lifecycle in `run_tasks`; completion is emitted only after durable storage and the run record succeed. They carry `pipeline_event_scope=run`. `Pipeline Item` events follow individual items and add their loader, extension, size and token buckets (`data_item_telemetry_properties`). Both carry `pipeline_run_id` and the provider stack from `get_current_settings()`, including structured-output settings and cognify's already-resolved extractor. Historical item-scoped `Pipeline Run` events cannot establish whole-run completion; the aggregate reports keep them separate.
- Failed `search()`/`recall()` calls emit `ERRORED`. Pipeline, item and task failures use `telemetry_exception_properties` (`cognee/shared/utils.py`): exception class (unwrapping `first_error`), cause chain (at most four links), and the innermost HTTP status, never the message. Model settings that are filesystem paths are reported as `local_path`.
- Check logs in structured format (uses structlog)
- Use `debugpy` optional dependency for debugging: `pip install cognee[debug]`

### Common Issues

**Slow search/recall on default settings**
- Issue: Each answered query on the session path makes one structured-output LLM call for automatic feedback analysis
- Solution: Set `AUTO_FEEDBACK=false` (keep `CACHING=true` so session memory stays on); see [memory and performance tuning flags](#memory--performance-tuning-flags)

**Ollama + OpenAI Embeddings NoDataError**
- Issue: Mixing Ollama with OpenAI embeddings can cause errors
- Solution: Configure both LLM and embeddings to use the same provider, or ensure `HUGGINGFACE_TOKENIZER` is set when using Ollama

**LM Studio Structured Output**
- Issue: LM Studio requires explicit instructor mode
- Solution: Set `LLM_INSTRUCTOR_MODE="json_schema_mode"` (or appropriate mode)

**Default Provider Fallback**
- Issue: Configuring only LLM or only embeddings defaults the other to OpenAI
- Solution: Always configure both LLM and embedding providers, or ensure valid OpenAI API key

**Permission Denied on Search**
- Behavior: Without `datasets`, search covers only datasets the user can read, so with `ENABLE_BACKEND_ACCESS_CONTROL` on (default) a user without grants gets an empty list (with it off, search runs over the shared graph). An explicit dataset id the user cannot read raises `PermissionDeniedError` (HTTP 403). Dataset names resolve only among the user's own datasets, so a shared dataset's name raises `DatasetNotFoundError`; pass its id instead.
- Solution: Check dataset permissions and user access rights

**Database Connection Issues**
- Check: Verify database URLs, credentials, and that services are running
- Docker users: Use `DB_HOST=host.docker.internal` for local databases

**Rate Limiting Errors**
- With `AUTO_RATE_LIMIT=true` (default) cognee throttles itself after the first overload and logs one warning naming the setting to tune
- Enable client-side rate limiting all the time: `LLM_RATE_LIMIT_ENABLED=true` / `EMBEDDING_RATE_LIMIT_ENABLED=true`
- Adjust limits: `LLM_RATE_LIMIT_REQUESTS` and `LLM_RATE_LIMIT_INTERVAL`; for embeddings `EMBEDDING_RATE_LIMIT_REQUESTS`, `EMBEDDING_RATE_LIMIT_INTERVAL` and `EMBEDDING_MAX_CONCURRENT_REQUESTS`

**Local LLM server times out during ingestion**
- Issue: cognify sends one extraction call per chunk at once, so a serial server (Ollama, llama.cpp, a small vLLM deployment) queues them until callers time out and retry. The RPM limiter does not help: it limits how many calls start per interval, not how many are running
- Solution: set `LLM_MAX_CONCURRENT_REQUESTS` to what the server runs in parallel (Ollama's `OLLAMA_NUM_PARALLEL`), usually 1 to 4. It applies per model and per process, so N workers can send N times that

With the `postgres_graph` / `pgvector` database-per-dataset handlers, write
pipelines check their physical storage before creating a run. Neon's
`databases limit exceeded` refusal is a `DatasetDatabaseLimitError` (HTTP 409),
with guidance to reuse a dataset, remove unneeded datasets or request more
capacity. Other SQL errors keep their original types. Missing registered physical
databases raise `DatasetStorageMissingError` (HTTP 409); they are never silently
recreated as empty stores. Retrying or adding under the same dataset name still
addresses the same registry row and cannot repair it.

To recover, contact support to restore the missing storage. If you have the
original source documents and choose to rebuild instead, delete the broken
dataset (`DELETE /api/v1/datasets/{dataset_id}`), add those documents again, and
run cognify. Deletion removes the dataset and its remaining associated data;
keep the source documents before deleting. This also repairs an old registry
row whose physical database was never provisioned. Do not infer that a missing
database was empty from pipeline bookkeeping alone. Shared-schema handlers and
non-Postgres stores do not perform this extra preflight. Only first-time
provisioning takes a dataset queue slot; existing datasets reach the background
run handoff without waiting for one. A full dataset delete checks the physical
Postgres stores afresh and skips per-item graph/vector cleanup if storage is
missing. It still removes ownership records, files, registry entries and any
remaining stores. Connection and permission failures still abort deletion.

### Outbound URL and Git connections (CLO-1742)

URL fetches, robots.txt and every Playwright request connect only to an address
that was checked when the connection opened (`PublicHTTPTransport`). The default
fetch does not follow redirects. A Playwright render follows them through the
same transport, so each hop is checked, and closes each redirect without reading
its body. Service workers, workers and WebSockets are blocked in the browser. A
URL refused by the SSRF check is not retried; in a multi-URL fetch it comes back
as empty content and is logged.

Playwright renders run on their own thread and event loop. Image, media and font
requests are aborted. Every other response is read into Python before Playwright
gets it. `WEB_SCRAPER_MAX_BROWSER_RESPONSE_BYTES` caps one response at 25 MiB
(26214400 bytes) decoded by default; a larger response fails that request and is
never truncated. `browser_route_concurrency` (default: the crawler's
`concurrency`, 5) is per page: a request keeps its slot until the browser has the
body, so a page holds at most that many bodies, plus the response of a redirected
page navigation, kept until the page moves to its final URL. Concurrent pages
multiply this. Playwright base64- and JSON-encodes each body while holding the
GIL, so a large body briefly pauses the process; lower the cap if that matters
for your deployment.

GitHub and GitLab URLs are normalized before validation (`www.`, HTTP and
GitLab's missing `.git`), so they need no redirect. Every other Git redirect is
refused: HTTP-to-HTTPS and `www.` on other hosts, and renamed or transferred
repositories on any host. Supply the canonical URL. HTTP(S) Git hosts must be
ASCII; use the IDNA (punycode) form of an internationalized hostname. Git keeps
credential helpers, CA and client-certificate settings and `safe.directory` from
system and global configuration, and never copies another checkout's local
settings.

Clones live under a URL-hash parent and keep their historical directory name, so
code-graph identity is unchanged. A clone made by an older release at the old
path is moved into the new one on its next use when its origin is the same URL.
The path changes, so that repository's code graph is rebuilt once (no LLM calls).
Clones are shared by the datasets of one tenant (or of one user outside a
tenant). Other datasets that hold the same URL still record the old path; after
upgrading, re-add the repository in each of them. Nothing is deleted.
Clones of a different spelling of the URL (for example a GitLab URL without
`.git`) are cloned again, and the old directory is left alone; operators may
remove those after checking no process uses them.

`WEB_SCRAPER_PROXY_URL` hands destination enforcement to the configured proxy,
which then resolves and connects; cognee still refuses URLs it can see are
internal and logs a warning. Keep it unset, or record the proxy's policy as SSRF
evidence: a proxy deployment does not get the socket-pinning guarantee.
`HTTP_PROXY`, `HTTPS_PROXY` and `NO_PROXY` are not used. SSH repositories are not
validated or pinned; hosted callers must reject them before they reach the SDK.
