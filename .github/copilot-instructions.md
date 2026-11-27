# Copilot Instructions for `cognee`

## Build, test, and lint commands

Use `uv` for Python workflows (Python **3.10–3.14**).

```bash
# Install/update dependencies for development
uv sync --dev --all-extras --reinstall

# Run API server
uv run python -m cognee.api.client

# Lint and format
uv run ruff check .
uv run ruff format .

# Optional type-checking
uv run ty check .
```

Tests:

```bash
# Default collection scope (configured in pyproject): cognee/tests
uv run pytest

# Fast unit suite
uv run pytest cognee/tests/unit/ -v

# Integration suite
uv run pytest cognee/tests/integration/ -v

# CLI-focused suite
uv run pytest cognee/tests/cli_tests/ -v

# Run a single test file
uv run pytest cognee/tests/test_search_db.py -v

# Run a single test function
uv run pytest cognee/tests/unit/path/to/test_file.py::test_function_name -v
```

Related subprojects:

```bash
# MCP server
cd cognee-mcp && uv sync --dev --all-extras --reinstall
uv run python src/server.py

# Frontend
cd cognee-frontend && npm install
npm run dev
npm run lint
npm run build
```

## High-level architecture (big picture)

Cognee is centered on a **memory API** (`remember`, `recall`, `improve`, `forget`) exposed in SDK + CLI + FastAPI. The FastAPI app in `cognee/api/client.py` wires both memory routes and lower-level stage routes (`add`, `cognify`, `search`, `memify`, `update`, etc.).

The core flow is:

1. **Ingestion**: `remember()` (or `add()` + `cognify()`) stores content and builds graph/vector memory.
2. **Retrieval**: `recall()` resolves scope/session behavior and delegates to authorized search/retrievers.
3. **Enrichment**: `improve()` runs a staged orchestrator over graph/session signals.

Important layers:

- `cognee/api/v1/*`: request/response orchestration and route-level behavior.
- `cognee/modules/pipelines/*`: dataset-aware pipeline runner, locking, run records, and task execution model.
- `cognee/tasks/*`: concrete pipeline tasks (graph extraction, storage, code graph, scraping, etc.).
- `cognee/infrastructure/*`: adapters for graph/vector/relational DBs, LLM/embedding providers, loaders, storage.

Two execution modes matter across the architecture:

- **Permanent memory path**: `remember()` runs `add()` + `cognify()` and optionally `improve()`.
- **Session memory path**: `remember(session_id=...)` writes to session cache first, then bridges to permanent graph via debounced/background improve stages.

Critical cross-file behaviors:

- `recall()` is not just `search()`: it applies rule-based query routing (`cognee/api/v1/recall/query_router.py`), supports multi-source scopes (graph/session/trace/tools/code/skills), and has fallback behavior when routed lanes are empty.
- Search behavior is registry-driven (`cognee/modules/search/methods/get_search_type_retriever_instance.py`): add/modify retrievers there rather than branching logic across callers.
- `improve()` (`cognee/api/v1/improve/improve.py`) is a lock-aware stage orchestrator over `DEFAULT_STAGES` (`cognee/modules/improve/registry.py`), with explicit stage gating and non-fatal vs fatal stage policy.
- Pipeline execution semantics are defined in `cognee/modules/pipelines/__init__.py`: downstream tasks stream over upstream output, and batching applies to **previous task output**, not task input.

## Key repository conventions

- Prefer the **memory API** (`remember`, `recall`, `improve`, `forget`) for product behavior; use low-level operations (`add`, `cognify`, `search`, `memify`) when a change is explicitly stage-specific.

- `remember()` has a strict kwargs allowlist (`_ADD_ONLY`, `_COGNIFY_ONLY`, `_SHARED` in `cognee/api/v1/remember/remember.py`); unexpected kwargs intentionally raise `TypeError`.

- `recall()` is **multi-source aware** (`graph`, `session`, `trace`, `tools`, `code`, `skills`), and auto-routing behavior depends on `query_type`, `scope`, and `session_id`. Do not assume it is a thin alias for `/search`.

- Search type to retriever mapping is centralized in `cognee/modules/search/methods/get_search_type_retriever_instance.py`. Add new search behavior by extending this registry and corresponding retriever classes.

- There are two `run_pipeline` APIs with different contracts: dataset-aware orchestrator (`cognee.modules.pipelines.run_pipeline`) vs lightweight deferred runner (`cognee.pipelines.run_pipeline`). Choose intentionally.

- Pipeline semantics are non-obvious: in `cognee/modules/pipelines`, a task’s `batch_size` applies to the **previous task output**, and `enriches=True` means a task may mutate/pass through input when returning `None`.

- Keep tests under `cognee/tests/` and mirror source-tree structure for unit tests (`cognee/modules/x/y.py` → `cognee/tests/unit/modules/x/test_y.py`). Use explicit pytest paths in commands; not every folder has the same runtime prerequisites.

- `pytest` without a path collects only `cognee/tests` (configured in `pyproject.toml`). `cognee-mcp` has its own project setup and test flow.

- Auth/tenant behavior is strongly tied to `ENABLE_BACKEND_ACCESS_CONTROL`; when enabled (default), dataset authorization and per-user dataset visibility are first-class constraints in API behavior.

- Branch from `dev` for contributions (see `CONTRIBUTING.md`).
