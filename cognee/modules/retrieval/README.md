# cognee/modules/retrieval — SearchType → retriever map

Every `SearchType` (`cognee/modules/search/types/SearchType.py`) is served by one
retriever class in this package. The dispatch lives in
`cognee/modules/search/methods/get_search_type_retriever_instance.py`
(`search_core_registry`); the table below mirrors it and is checked by
`cognee/tests/unit/modules/retrieval/retriever_readme_index_test.py`, so update both
together.

| SearchType | Retriever | Module | LLM answer? | Notes |
|---|---|---|---|---|
| `HYBRID_COMPLETION` | `HybridRetriever` | `hybrid_retriever.py` | yes | Default. Chunk + entity (+ global-context) lanes. Entity bullets are each matched entity's own edges, read from the graph, type edges first; related facts are the other edges of that neighbourhood read (the entities' edges that no bullet shows, and the edges between their neighbours), so a matched entity whose edges all fit under it still has them, and no matched entity means no related facts. Both are ranked by one rule (`graph/utils/edge_distance.py`): the vectors already stored for the ends (a chunk's `contains` edge takes the chunk's distance, any other edge the mean of its endpoints') and the query's words in the relation's own text, each word weighted by how rare it is among the edges read, so a relation that carries the question's year, place or verb is not outranked by the many that share only the entity's name. Only the same word matches, not a paraphrase. A question about a time window is what `TEMPORAL` is for: plain hybrid search does not look for dated relations beyond the matched entities' own. An edge with no scored end comes after the scored ones, in graph order (an adapter without `score_by_ids` scores only the matched entities themselves). Defers to `GRAPH_COMPLETION` for a custom `node_type`, `neighborhood_depth`, `feedback_influence > 0`, or a missing chunk collection (`search/methods/hybrid_deferral.py`); `node_name` with `node_type=None` raises `QueryValidationError` like on every type (`search/methods/node_name_scope.py`) |
| `HYBRID_COMPLETION_DECOMPOSITION` | `HybridDecompositionRetriever` | `hybrid_decomposition_retriever.py` | yes | Hybrid pass for the full question, then LLM decomposition of question + that context into up to `max_subqueries` subqueries (default 7, at most 20), each retrieved through the hybrid lanes and unioned by id. Single query only. A missing decomposition prompt or a failed planning call fails the search. **Cost:** the union is not capped, so each lane can hold `1 + max_subqueries` times its top-k (8 times by default) and an entity keeps the edges of every retrieval, beyond `max_edges_per_entity`; the pass-1 context is sent to the model twice (planner, then answer); one search makes two LLM calls and up to `1 + max_subqueries` embedding calls. In a session it always runs sequentially. Never defers: on the conditions that defer `HYBRID_COMPLETION` (a custom `node_type`, `neighborhood_depth`, `feedback_influence > 0`, or a missing chunk collection) it raises `QueryValidationError` naming the reason and pointing at `GRAPH_COMPLETION_DECOMPOSITION`; `node_name` is applied as node-set tags only. A plan with no usable subquery logs a warning and searches with the original question. `retriever_specific_config`: `max_subqueries`, `decomposition_system_prompt`, `decomposition_system_prompt_path`, plus every hybrid key |
| `GRAPH_COMPLETION` | `GraphCompletionRetriever` | `graph_completion_retriever.py` | yes | Triplet search + neighbourhood expansion; base for the variants below. Edges have no vectors: each is scored with the hybrid rule (`graph/utils/edge_distance.py`), from its endpoints and the query's words in its text, weighted over every edge projected. Ranking needs stored vectors: relationship names are not embedded, so the data points of a graph need `index_fields` (`metadata = {"index_fields": ["name"]}`). An edge neither of whose ends has a vector keeps the missing-distance penalty and ranks after the scored ones, and a search with no vector result returns no triplets (outside a typed `node_type` scope) |
| `GRAPH_COMPLETION_COT` | `GraphCompletionCotRetriever` | `graph_completion_cot_retriever.py` | yes | Chain-of-thought rounds |
| `GRAPH_COMPLETION_CONTEXT_EXTENSION` | `GraphCompletionContextExtensionRetriever` | `graph_completion_context_extension_retriever.py` | yes | Iteratively widens context |
| `GRAPH_COMPLETION_DECOMPOSITION` | `GraphCompletionDecompositionRetriever` | `graph_completion_decomposition_retriever.py` | yes | Splits the query into sub-queries first |
| `GRAPH_COMPLETION_PPR` | `GraphCompletionPPRRetriever` | `graph_completion_ppr_retriever.py` | yes | Ranks triplets by Personalized PageRank seeded from the query's vector hits, blended with vector similarity (`utils/ppr_triplet_search.py`) |
| `GRAPH_SUMMARY_COMPLETION` | `GraphSummaryCompletionRetriever` | `graph_summary_completion_retriever.py` | yes | Graph context built from summaries |
| `TEMPORAL` | `TemporalHybridRetriever` | `temporal_hybrid_retriever.py` | yes | Hybrid retrieval reranked by time: the adapter returns the `Timestamp` nodes overlapping the window the LLM extracts from the question (`GraphDBInterface.get_timestamps_in_range`), the chunks and entities anchored to them move to the front of the candidate set, nothing is dropped; plain hybrid when the question carries no time or nothing overlaps (`temporal_hybrid/matching.py`) |
| `RAG_COMPLETION` | `CompletionRetriever` | `completion_retriever.py` | yes | Chunk vector search + completion |
| `BROAD` | `BroadRetriever` | `broad_retriever.py` | yes | Questions over a whole dataset (counts, totals, lists, lookups): a small dataset is shown whole; a large one is loaded into private in-memory SQLite (`broad_store.py`) and answered by one model-written query |
| `TRIPLET_COMPLETION` | `GraphCompletionRetriever` | `graph_completion_retriever.py` | yes | Deprecated, removed in the next release: triplet embeddings were removed, so `search()` / `recall()` resolve it to `GRAPH_COMPLETION` with a `FutureWarning` (`DEPRECATED_SEARCH_TYPES`) |
| `AGENTIC_COMPLETION` | `AgenticRetriever` | `agentic_retriever.py` | yes | Special-cased in the factory (not in the dict): tool loop with `skills`, `tools`, `max_iter` |
| `CHUNKS` | `ChunksRetriever` | `chunks_retriever.py` | no | Vector search over `DocumentChunk_text` |
| `CHUNKS_LEXICAL` | `BM25ChunksRetriever` | `bm25_retriever.py` | no | BM25 over chunks (`LexicalRetriever` subclass) |
| `SUMMARIES` | `SummariesRetriever` | `summaries_retriever.py` | no | Vector search over `TextSummary_text` |
| `SKILLS` | `SkillsRetriever` | `skills_retriever.py` | no | Metadata-only skill discovery; exactly one dataset |
| `CODE` | `CodeRetriever` | `code_retriever.py` | no | Deterministic code-graph operations via `code_query` |
| `CODING_RULES` | `CodingRulesRetriever` | `coding_rules_retriever.py` | no | Returns stored coding rules |
| `CYPHER` | `CypherSearchRetriever` | `cypher_search_retriever.py` | no | Raw Cypher; disabled by default, enabled by `ALLOW_CYPHER_QUERY=true` |
| `NATURAL_LANGUAGE` | `NaturalLanguageRetriever` | `natural_language_retriever.py` | yes | LLM writes Cypher, then runs it; same `ALLOW_CYPHER_QUERY` gate |
| `GRAPH_REPORT` | `GraphReportRetriever` | `graph_report_retriever.py` | partly | Hubs, cross-node-set edges, provenance split, LLM-suggested questions |
| `FEELING_LUCKY` | — | `search/operations/select_search_type.py` | — | An LLM picks one of the types above, then that retriever runs |

Not wired to any `SearchType`: `LexicalRetriever` (`lexical_retriever.py`, the base
for BM25) and `JaccardChunksRetriever` (`jaccard_retrival.py`, unused). Community
retrievers register through `register_retriever.py` and take precedence for their type.

## BROAD record storage

BROAD builds a private in-memory SQLite record store for each retrieval, including when
Cognee's relational backend is PostgreSQL. The store and SQLite temporary tables/indexes
stay in RAM; closing the connection discards the store after retrieval, including on
errors or cancellation.

Each retrieval owns a worker thread. Parsing, joining chunks, describing the store,
token counting and SQL execution run there, including creation and closure of the SQLite
connection. Graph/vector I/O and LLM calls remain on the caller's async event loop.
Cancelling a retrieval interrupts active SQLite work; any running Python stage must
finish before the queued close can release its store. Waiting for cleanup is asynchronous.

`retriever_specific_config["store_mb"]` defaults to `512` and counts megabytes of text
(million characters), the same on both sides of the threshold. A dataset holding at most
that much text is loaded whole. Above it, the parts most similar to the question are
loaded up to the same size, and the answer reports partial coverage as the text held and
an estimate of the dataset's text. The stored file sizes do not decide this: a CSV holds
more text than bytes, a PDF far less. The text is measured as it is read, so a dataset
over the threshold is read up to it once before its most similar parts are loaded. This
setting does not cap process RAM: SQLite storage, parsed rows and document batches also
consume memory, and concurrent retrievals each own a separate store. The 256 MB batching
budget and token and result-row limits are independent of this threshold.

In a query over the store, `norm()` folds case and accents, and `LIKE` and
`words()` read a space, hyphen, dash, slash or underscore between two letters or
digits as the same thing, so `'%long term%'` also finds `long-term`. A separator
anywhere else stays itself (`A-`, `-5`), and so does a pattern used with `ESCAPE`.

When a question needs the text read and the dataset is larger than
`context_tokens`, the parts most similar to the question fill one prompt of
`retriever_specific_config["reading_tokens"]`. Unset, that is half of
the input limit litellm lists for the configured model, and `12,000` when litellm
lists none (a self-hosted model, a deployment name). Set it when the model's server
runs with a smaller context than the model's own (Ollama's `num_ctx`).

## The contract

All retrievers subclass `BaseRetriever` (`base_retriever.py`) and implement three
async methods, run in order by `get_completion(query)`:

1. `get_retrieved_objects(query, query_batch)` — hit the graph/vector store.
2. `get_context_from_objects(query, query_batch, retrieved_objects)` — format for the LLM.
3. `get_completion_from_context(query, query_batch, retrieved_objects, context)` — answer.
   The "no" rows above return the context unchanged here.

Optional hooks: `extract_context_object_ids` (which nodes/edges fed a session answer),
`merge_retrieved_objects` (combine the raw-query and rewritten-query lanes of a session
turn), `append_references` / `get_context_evidence` (`include_references=True`), and the
class flags `supports_session_turn_preparation` / `supports_prompt_preview`.
`get_context_evidence` runs after the answer. Most retrievers derive it from
`retrieved_objects`; `HybridRetriever` reports the chunks its `append_references`
cited for that answer, so it is empty when no answer was generated.

### Explicit typed graph scopes

For `GRAPH_COMPLETION` with an explicit non-`NodeSet` `node_type` and `node_name`,
triplet retrieval projects that graph scope before scoring vectors. On LanceDB
(including subprocess mode), PGVector and Turso, `score_by_ids`
scores only its node vectors, without an additional candidate cutoff;
a query batch is scored with one `score_by_ids_batch` call per collection: LanceDB
fetches the scoped vectors once and takes every query's distances locally, PGVector and
Turso run one statement with a distance column per query, so a batch costs about one
query.
Unembedded graph members keep the usual missing-distance penalty. NodeSet,
unscoped, vector-seeded neighbourhood searches
and supplied memory fragments retain their existing paths. A vector adapter
without `score_by_ids` scans its collections unfiltered for such a scope and maps
the distances onto the projected scope, so it ranks the same triplets, only slower;
the vector `node_name` filter means NodeSet membership and is never applied to a
typed scope, because it would match nothing and penalise every scoped node.

### Hub entities in hybrid search

`HYBRID_COMPLETION` and its variants read each matched entity's one-hop neighbourhood
(`hybrid/entities.py`). An entity with more than `HUB_RELATIONS` relations is a hub: its
type edges are read, and only its relations to the nodes nearest the question. Which
nodes those are depends on the stores:

- **A Postgres graph and pgvector in one database** (the unified engine has
  `EngineCapability.HYBRID_SEARCH`), unscoped search: the hub's own neighbours nearest the
  question, read from the hub's edges by one statement that joins them to the stored
  vectors (`PostgresDemoAdapter.nearest_neighbors`). Of each scored type (entities,
  chunks, and the DLT ones), as many per hub as the relation candidates the search can
  show (`facts_top_k + entities_top_k * max_edges_per_entity`). Each type has its own
  places, so the chunks that mention a hub, all near a question about it, cannot take
  those of the entities it is related to. The read grows with the hub's relations, not
  with the dataset. Measured for relations to entities: 180 ms for 80,000 relations,
  865 ms for 320,000 and 1.9 s for 1 million, which is about 2 ms for every 1,000
  relations. Each further node type among the hub's neighbours adds to that, and each
  matched hub is read on its own. Postgres stops the statement after 15 s
  (`_BOUNDED_READ_TIMEOUT_MS`), and the search then shows its entities without
  relations. If it fails, the entities of that search are shown without relations;
  the read below does not take its place.
- **Every other pair of stores, and every search scoped to a node set**: the nodes nearest
  the question in each scored collection of the whole dataset, connected to the hub or
  not: twice the relation candidates the search can show, and never fewer than
  `HUB_NEAREST_NODES_FLOOR`. A search scoped to a node set takes the nearest nodes of that
  node set, so nodes outside it take none of the places.

Either way a search that asks for a larger answer reads more of a hub, and more slowly,
and a hub's relation whose other end is not among those nearest nodes is not shown. A
neighbour with no stored vector in a scored collection is not among them.

The bound is for entities only. `TEMPORAL` adds the chunks attached to the timestamps in
the question's window (`temporal_hybrid/expansion.py`) and reads every timestamp it needs
whole, however many events the day has: the time of that read grows with the day.

`CHUNKS` and `RAG_COMPLETION` take the same two steps for a typed scope
(`cognee/modules/retrieval/utils/scoped_chunk_search.py`): the graph projects the
named nodes and their one-hop neighbours, the `DocumentChunk` nodes among them are
the scope (a document's chunks, an entity's mentions), and `score_by_ids` scores
exactly those chunk ids; an adapter without it scans the chunk collection
unfiltered and the scope is kept in Python. A search type that cannot apply a
`node_name` filter raises `QueryValidationError` instead of answering unscoped
(`cognee/modules/search/methods/node_name_scope.py` lists which type honours which
scope), and `FEELING_LUCKY` picks only among the types that can.

## Adding a retriever

1. Subclass `BaseRetriever` (or `GraphCompletionRetriever` for a graph variant) in
   a new `*_retriever.py`.
2. Add the `SearchType` member, then the `search_core_registry` entry with the
   constructor kwargs it needs.
3. Add a row to the table above and a `*_test.py` in `cognee/tests/unit/modules/retrieval/`.
4. If it should be reachable from the CLI, add it to `SEARCH_TYPE_CHOICES` in
   `cognee/cli/config.py`; if `recall()` should route to it, add a regex rule to the
   ordered, first-match-wins table in `cognee/api/v1/recall/query_router.py` (`cognee/modules/recall/` is session
   recall, not the router).

Supporting folders: `hybrid/` (the hybrid lanes), `context_providers/` (triplet
context formatting), `entity_extractors/`, `utils/` (completion, evidence, ranking
helpers), `only_context_prompt.py` (the full LLM input an `only_context` search returns), and
`session_aware_completion.py` (the concurrent/sequential session turn).
