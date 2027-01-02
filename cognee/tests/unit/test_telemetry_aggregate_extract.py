"""Exercise the telemetry Action's SQL and privacy guard without warehouse access.

Run directly with the Action's DuckDB dependency; no Cognee runtime is needed.
"""

import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import duckdb
except ImportError:
    duckdb = None


@unittest.skipIf(duckdb is None, "Requires the telemetry Action's DuckDB dependency")
class TelemetryAggregateExtractTest(unittest.TestCase):
    def setUp(self):
        script = (
            Path(__file__).resolve().parents[3] / ".github/scripts/telemetry_aggregate_extract.py"
        )
        spec = importlib.util.spec_from_file_location("telemetry_aggregate_extract", script)
        self.extract = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.extract)
        self.connection = duckdb.connect()
        self.addCleanup(self.connection.close)
        self.connection.execute("ATTACH ':memory:' AS analytics")
        self.connection.execute("""
            CREATE TABLE analytics.main.pipeline_events (
                ingestion_date DATE, tracking_event VARCHAR, cognee_version VARCHAR,
                properties JSON, user_id VARCHAR, endpoint VARCHAR, search_type VARCHAR,
                event_timestamp TIMESTAMP, task_name VARCHAR
            )
        """)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.out_dir = Path(directory.name)

    def _insert(self, model="openai/gpt-5-mini", user="deployment-a", **providers):
        properties = {
            "llm": {"provider": "openai", "model": model},
            "graph": {"provider": "kuzu"},
            "vector": {"provider": "lancedb"},
            "relational": {"provider": "sqlite"},
        }
        for provider, value in providers.items():
            properties[provider]["provider"] = value
        self._insert_event("Pipeline Run Completed", "0.5.0-local", properties, user)

    def _provider_rows(self):
        return self._rows("provider_stack_daily")

    def _rows(self, query_name):
        result = self.connection.execute(self.extract.QUERIES[query_name])
        columns = [column[0] for column in result.description]
        return [dict(zip(columns, row)) for row in result.fetchall()]

    def _insert_event(
        self,
        tracking_event,
        version,
        properties,
        user="deployment-a",
        endpoint=None,
        event_timestamp=None,
        task_name=None,
    ):
        self.connection.execute(
            """INSERT INTO analytics.main.pipeline_events
               (ingestion_date, tracking_event, cognee_version, properties, user_id,
                endpoint, event_timestamp, task_name)
               VALUES (current_date, ?, ?, ?, ?, ?, ?, ?)""",
            [
                tracking_event,
                version,
                json.dumps(properties),
                user,
                endpoint,
                event_timestamp,
                task_name,
            ],
        )

    def test_a_follow_on_close_is_not_a_second_run_error(self):
        def event(name, run_id, **extra):
            properties = {"pipeline_run_id": run_id, "pipeline_event_scope": "run", **extra}
            self._insert_event(f"Pipeline Run {name}", "1.6.22", properties)

        # One failed build: the indexing run fails, then the cognify run is closed with it.
        event("Started", "indexing")
        event("Errored", "indexing")
        event("Started", "cognify")
        event("Errored", "cognify", closed_with_cause=True)

        for query, errored, follow_on in (
            ("pipeline_runs_daily", "runs_errored", "runs_follow_on"),
            ("pipeline_runs_by_stack_daily", "runs_errored", "runs_follow_on"),
            ("pipeline_outcomes_daily", "errored", "follow_on"),
            ("provider_stack_daily", "errored_runs", "follow_on_runs"),
        ):
            rows = self._rows(query)
            self.assertEqual(sum(row[errored] for row in rows), 1, query)
            self.assertEqual(sum(row[follow_on] for row in rows), 1, query)

        rows = self._rows("pipeline_error_types_daily")
        self.assertEqual({row["follow_on"]: row["errors"] for row in rows}, {False: 1, True: 1})

    def test_error_types_are_class_names_or_buckets(self):
        self._insert_event("Pipeline Run Errored", "1.6.0", {"exception_type": "ValueError"})
        self._insert_event("Pipeline Run Errored", "1.6.0", {"exception_type": "ValueError"}, "b")
        self._insert_event("Pipeline Run Errored", "1.6.0", {})
        self._insert_event(
            "Pipeline Run Errored", "1.6.0", {"exception_type": "person@example.com"}
        )
        self._insert_event("Pipeline Run Completed", "1.6.0", {"exception_type": "ValueError"})
        rows = {row["exception_type"]: row for row in self._rows("pipeline_error_types_daily")}
        self.assertEqual(set(rows), {"ValueError", "unknown", "redacted"})
        self.assertEqual(rows["ValueError"]["errors"], 2)
        self.assertEqual(rows["ValueError"]["distinct_identities"], 2)
        self.assertEqual(rows["unknown"]["errors"], 1)
        self.assertEqual(rows["redacted"]["errors"], 1)

    def test_embedding_and_extractor_dimensions_are_redacted_like_the_llm_ones(self):
        self._insert_event(
            "Pipeline Run Completed",
            "1.6.0",
            {
                "llm": {"provider": "openai", "model": "gpt"},
                "embedding": {"provider": "fastembed", "model": "BAAI/bge-small-en-v1.5"},
                "graph_extractor": "gliner_demo",
                "graph": {"provider": "kuzu"},
                "vector": {"provider": "lancedb"},
                "relational": {"provider": "sqlite"},
            },
        )
        self._insert_event(
            "Pipeline Run Completed",
            "1.6.0",
            {
                "llm": {"provider": "openai", "model": "gpt"},
                "embedding": {"provider": "custom", "model": "custom/person@example.com"},
                "graph_extractor": "llm",
                "graph": {"provider": "kuzu"},
                "vector": {"provider": "lancedb"},
                "relational": {"provider": "sqlite"},
            },
            "b",
        )
        rows = {row["graph_extractor"]: row for row in self._provider_rows()}
        self.assertEqual(rows["gliner_demo"]["embedding_provider"], "fastembed")
        self.assertEqual(rows["gliner_demo"]["embedding_model"], "baai/bge-small-en-v1.5")
        self.assertEqual(rows["llm"]["embedding_model"], "redacted")

    def test_runs_are_classified_only_from_authoritative_terminal_events(self):
        def run(run_id, *events, scope="run"):
            for event in events:
                self._insert_event(
                    f"Pipeline Run {event}",
                    "1.6.3",
                    {
                        "pipeline_run_id": run_id,
                        "pipeline_event_scope": scope,
                    },
                )

        run("completed", "Started", "Completed")
        run("errored", "Started", "Errored")
        run("silent", "Started")
        run("legacy-partial", "Started", "Started", "Completed", scope=None)
        run("legacy-balanced", "Started", "Completed", scope=None)
        run("no-start", "Completed")
        # Item completion must not finish the containing run.
        self._insert_event("Pipeline Item Completed", "1.6.3", {"pipeline_run_id": "silent"})
        (row,) = self._rows("pipeline_runs_daily")
        self.assertEqual(row["runs_started"], 5)
        self.assertEqual(row["runs_completed"], 1)
        self.assertEqual(row["runs_errored"], 1)
        self.assertEqual(row["runs_silent"], 1)
        self.assertEqual(row["runs_unclassified"], 2)

    def test_run_outcomes_are_split_by_stack_and_show_how_many_installs_are_silent(self):
        def run(run_id, user, *events, vector="lancedb", relational="sqlite", scope="run"):
            for event in events:
                self._insert_event(
                    f"Pipeline Run {event}",
                    "1.6.12",
                    {
                        "pipeline_run_id": run_id,
                        "pipeline_event_scope": scope,
                        "graph": {"provider": "kuzu"},
                        "vector": {"provider": vector},
                        "relational": {"provider": relational},
                    },
                    user,
                )

        for number in range(3):
            run(f"hosted-{number}", "hosted", "Started", "Completed", vector="pgvector",
                relational="postgres")  # fmt: skip
        for number in range(4):
            run(f"stuck-{number}", "a", "Started")
        run("a-done", "a", "Started", "Completed")
        run("b-silent", "b", "Started")
        run("b-failed", "b", "Started", "Errored")
        run("c-done", "c", "Started", "Completed")
        # Item-scoped runs cannot be silent, so they stay out of the denominators.
        run("legacy", "d", "Started", scope=None)

        rows = {row["vector_provider"]: row for row in self._rows("pipeline_runs_by_stack_daily")}
        self.assertEqual(set(rows), {"pgvector", "lancedb"})
        self.assertEqual(rows["pgvector"]["runs_started"], 3)
        self.assertEqual(rows["pgvector"]["runs_silent"], 0)
        self.assertEqual(rows["pgvector"]["identities_with_silent"], 0)
        local = rows["lancedb"]
        self.assertEqual(local["relational_provider"], "sqlite")
        self.assertEqual(local["runs_started"], 8)
        self.assertEqual(local["runs_completed"], 2)
        self.assertEqual(local["runs_errored"], 1)
        self.assertEqual(local["runs_silent"], 5)
        self.assertEqual(local["distinct_identities"], 3)
        self.assertEqual(local["identities_with_silent"], 2)
        self.assertEqual(local["max_silent_runs_one_identity"], 4)
        self.assertNotIn("identity", local)

    def test_recovery_closes_legacy_runs_without_inventing_a_duration(self):
        self._insert_event(
            "Pipeline Run Started",
            "1.6.2",
            {"pipeline_run_id": "legacy"},
            event_timestamp="2026-10-01 10:00:00",
        )
        self._insert_event(
            "Pipeline Run Errored",
            "unknown",
            {
                "pipeline_run_id": "legacy",
                "recovered_at_startup": True,
                "pipeline_event_scope": "run",
            },
            event_timestamp="2026-10-05 10:00:00",
        )
        (row,) = self._rows("pipeline_runs_daily")
        self.assertEqual(row["version"], "1.6.2")
        self.assertEqual(row["runs_errored"], 1)
        self.assertEqual(row["runs_unclassified"], 0)
        self.assertEqual(self._rows("pipeline_run_durations_daily"), [])

    def test_item_events_and_partial_legacy_runs_are_not_timed(self):
        for event, timestamp in (
            ("Started", "10:00:00"),
            ("Started", "10:00:01"),
            ("Completed", "10:00:10"),
        ):
            self._insert_event(
                f"Pipeline Run {event}",
                "1.6.2",
                {"pipeline_run_id": "legacy"},
                event_timestamp=f"2026-10-05 {timestamp}",
            )
            self._insert_event(
                f"Pipeline Item {event}",
                "1.6.3",
                {"pipeline_run_id": "current"},
                event_timestamp=f"2026-10-05 {timestamp}",
            )
        self._insert_event(
            "Pipeline Run Started",
            "1.6.3",
            {
                "pipeline_run_id": "current",
                "pipeline_event_scope": "run",
            },
            event_timestamp="2026-10-05 10:00:00",
        )
        self.assertEqual(self._rows("pipeline_run_durations_daily"), [])

    def test_provider_stack_includes_failures_even_without_a_completion(self):
        for event in ("Started", "Errored"):
            self._insert_event(
                f"Pipeline Run {event}",
                "1.6.3",
                {
                    "pipeline_event_scope": "run",
                    "llm": {"provider": "custom"},
                },
            )
        (row,) = self._provider_rows()
        self.assertEqual(row["event_scope"], "run")
        self.assertEqual(row["llm_provider"], "custom")
        self.assertEqual(
            (row["started_runs"], row["completed_runs"], row["errored_runs"]), (1, 0, 1)
        )

    def test_error_types_count_items_and_runs_separately(self):
        for run_id in ("run-a", "run-a", "run-b"):
            self._insert_event(
                "Pipeline Run Errored",
                "1.6.0",
                {"exception_type": "ValueError", "pipeline_run_id": run_id},
            )
        (row,) = self._rows("pipeline_error_types_daily")
        self.assertEqual(row["errors"], 3)
        self.assertEqual(row["runs"], 2)

    def test_error_types_carry_the_cause_and_status_closest_to_the_failure(self):
        wrapped = {
            "exception_type": "LLMQuotaExceededError",
            "exception_cause": "RateLimitError",
            "exception_chain": ["LLMQuotaExceededError", "RateLimitError"],
            "status_code": 429,
        }
        self._insert_event("Pipeline Run Errored", "1.6.3", wrapped)
        self._insert_event("Pipeline Run Errored", "1.6.3", wrapped, "b")
        self._insert_event("Pipeline Run Errored", "1.6.3", {"exception_type": "ValueError"})
        self._insert_event(
            "Pipeline Run Errored",
            "1.6.3",
            {"exception_type": "ValueError", "exception_cause": "not a class", "status_code": "x"},
        )
        self._insert_event("Pipeline Run Errored", "1.6.0", {})  # before the fields
        self._insert_event(
            "Coroutine Task Errored", "1.6.3", wrapped, task_name="extract_graph_from_data"
        )

        rows = {
            (row["exception_type"], row["exception_cause"], row["status_code"]): row
            for row in self._rows("pipeline_error_types_daily")
        }
        self.assertEqual(
            set(rows),
            {
                ("LLMQuotaExceededError", "RateLimitError", "429"),
                ("ValueError", "none", "none"),
                ("ValueError", "redacted", "redacted"),
                ("unknown", "none", "none"),
            },
        )
        self.assertEqual(rows[("LLMQuotaExceededError", "RateLimitError", "429")]["errors"], 2)
        (task_row,) = self._rows("task_error_types_daily")
        self.assertEqual(task_row["task_name"], "extract_graph_from_data")
        self.assertEqual(task_row["exception_cause"], "RateLimitError")
        self.assertEqual(task_row["status_code"], "429")

    def test_item_outcomes_are_bucketed_by_loader_size_and_tokens(self):
        profile = {
            "item_loader": "pypdf_loader",
            "item_size_bucket": "1mb_10mb",
            "item_token_bucket": "10k_100k",
            "item_extension": "pdf",
        }
        for event in ("Started", "Started", "Completed", "Errored"):
            self._insert_event(f"Pipeline Item {event}", "1.6.3", profile)
        self._insert_event("Pipeline Run Started", "1.6.0", {})  # before the fields
        self._insert_event(
            "Pipeline Run Started", "1.6.3", {**profile, "item_loader": "Custom Loader (c) ACME"}
        )

        self._insert_event(
            "Pipeline Run Completed",
            "1.6.3",
            {
                **profile,
                "pipeline_event_scope": "run",
            },
        )
        self._insert_event("Pipeline Run Errored", "unknown", {"recovered_at_startup": True})

        rows = {
            (row["version"], row["item_loader"]): row
            for row in self._rows("pipeline_item_outcomes_daily")
        }
        self.assertEqual(
            set(rows), {("1.6.3", "pypdf_loader"), ("1.6.0", "unknown"), ("1.6.3", "redacted")}
        )
        row = rows[("1.6.3", "pypdf_loader")]
        self.assertEqual((row["started"], row["completed"], row["errored"]), (2, 1, 1))
        self.assertEqual(row["item_size_bucket"], "1mb_10mb")
        self.assertEqual(row["item_token_bucket"], "10k_100k")
        self.assertNotIn("item_extension", row)
        self.assertEqual(rows[("1.6.0", "unknown")]["item_size_bucket"], "unknown")

    def test_structured_output_path_is_a_closed_dimension(self):
        for framework, user in (("baml", "a"), ("litellm_native", "b"), (None, "c")):
            llm = {"provider": "openai", "model": "gpt"}
            if framework is not None:
                llm["structured_output"] = framework
            self._insert_event(
                "Pipeline Run Completed",
                "1.6.3",
                {
                    "llm": llm,
                    "graph": {"provider": "kuzu"},
                    "vector": {"provider": "lancedb"},
                    "relational": {"provider": "sqlite"},
                },
                user,
            )
        self.assertEqual(
            sorted(row["structured_output"] for row in self._provider_rows()),
            ["baml", "litellm_native", "unknown"],
        )

    def test_llm_configured_separates_keyless_installs(self):
        stack = {
            "embedding": {"provider": "fastembed"},
            "graph": {"provider": "kuzu"},
            "vector": {"provider": "lancedb"},
            "relational": {"provider": "sqlite"},
        }
        for configured, user in ((True, "a"), (False, "b"), (None, "c")):
            llm = {"provider": "openai", "model": "gpt"}
            if configured is not None:
                llm["configured"] = configured
            self._insert_event("Pipeline Run Completed", "1.6.0", {**stack, "llm": llm}, user)
        kinds = sorted(row["llm_configured"] for row in self._provider_rows())
        self.assertEqual(kinds, ["false", "true", "unknown"])

    def test_redacts_identifiers_in_provider_dimensions(self):
        for value in (
            "custom/person@example.com",
            "custom/12345678-1234-1234-1234-123456789abc",
            "custom/ak_0123456789abcdef",
        ):
            for dimension in ("llm_model", "llm", "graph", "vector", "relational"):
                with self.subTest(value=value, dimension=dimension):
                    self.connection.execute("DELETE FROM analytics.main.pipeline_events")
                    if dimension == "llm_model":
                        self._insert(model=value)
                        column = dimension
                    else:
                        self._insert(**{dimension: value})
                        column = f"{dimension}_provider"
                    row = self._provider_rows()[0]
                    self.assertEqual(row[column], "redacted")
                    self.assertEqual(row["completed_runs"], 1)

    def test_redacts_models_when_truncation_changes_identifier_boundaries(self):
        for model in (
            "prefix-" * 8 + "12345678-1234-1234-1234-123456789ABC",
            "prefix-" + "x" * 16 + "/12345678-1234-1234-1234-123456789abcde",
        ):
            with self.subTest(model=model):
                self.connection.execute("DELETE FROM analytics.main.pipeline_events")
                self._insert(model=model)
                self.assertEqual(self._provider_rows()[0]["llm_model"], "redacted")

    def test_groups_redacted_models_before_counting_distinct_identities(self):
        first = "custom/12345678-1234-1234-1234-123456789abc"
        second = "custom/87654321-4321-4321-4321-cba987654321"
        self._insert(model=first, user="deployment-a")
        self._insert(model=second, user="deployment-a")
        self._insert(model=second, user="deployment-b")
        rows = self._provider_rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["llm_model"], "redacted")
        self.assertEqual(rows[0]["completed_runs"], 3)
        self.assertEqual(rows[0]["distinct_identities"], 2)

    def test_preserves_normal_model_normalization_and_missing_values(self):
        for model in ("OpenAI/GPT-4o-2024-08-06", "model-" * 15, None):
            with self.subTest(model=model):
                self.connection.execute("DELETE FROM analytics.main.pipeline_events")
                self._insert(model=model)
                row = self._provider_rows()[0]
                self.assertEqual(row["llm_model"], model.lower()[:60] if model else None)
                self.assertEqual(row["llm_provider"], "openai")
                self.assertEqual(row["version"], "0.5.0")

    def test_extracts_all_csvs_with_identifier_bearing_model(self):
        self._insert(model="custom/person@example.com")
        with (
            patch.dict("os.environ", {"MOTHERDUCK_TOKEN": "test-token"}),
            patch.object(self.extract, "OUT_DIR", self.out_dir),
            patch.object(self.extract.duckdb, "connect", return_value=self.connection),
        ):
            self.extract.main()
        self.assertEqual(
            {path.stem for path in self.out_dir.glob("*.csv")}, set(self.extract.QUERIES)
        )
        for path in self.out_dir.glob("*.csv"):
            self.extract._guard(path)
            self.assertNotIn("person@example.com", path.read_text())
        self.assertTrue((self.out_dir / "WINDOW.txt").is_file())

    def test_guard_still_rejects_identifiers_without_echoing_them(self):
        for value in (
            "person@example.com",
            "12345678-1234-1234-1234-123456789abc",
            "ak_0123456789abcdef",
        ):
            with self.subTest(value=value):
                path = self.out_dir / "unsafe.csv"
                with path.open("w", newline="") as handle:
                    csv.writer(handle).writerows([["llm_model"], [value]])
                with self.assertRaisesRegex(SystemExit, "PRIVACY GUARD") as error:
                    self.extract._guard(path)
                self.assertNotIn(value, str(error.exception))

    def test_guard_still_rejects_identity_columns(self):
        path = self.out_dir / "unsafe.csv"
        path.write_text("user_id\n1\n")
        with self.assertRaisesRegex(SystemExit, "denylisted column"):
            self.extract._guard(path)

    # ---- SDK-775: the memory API, errors by class, durations, installs ----------

    def test_recall_rows_carry_closed_values_only(self):
        self._insert_event(
            "cognee.recall",
            "1.6.3",
            {"search_type": "auto", "scope": "session,graph", "auto_route": True},
        )
        self._insert_event(
            "cognee.recall",
            "1.6.3",
            {"search_type": "GRAPH_COMPLETION", "scope": "graph", "auto_route": False},
            "b",
        )
        self._insert_event(
            "cognee.recall",
            "1.6.3",
            {"search_type": "person@example.com", "scope": "graph; drop", "auto_route": "maybe"},
            "c",
        )
        rows = {row["search_type"]: row for row in self._rows("recall_daily")}
        self.assertEqual(set(rows), {"auto", "GRAPH_COMPLETION", "redacted"})
        self.assertEqual(rows["auto"]["scope"], "session,graph")
        self.assertEqual(rows["auto"]["auto_route"], "true")
        self.assertEqual(rows["redacted"]["scope"], "redacted")
        self.assertEqual(rows["redacted"]["auto_route"], "redacted")

    def test_improve_rows_bucket_session_counts(self):
        for count, user in ((0, "a"), (1, "b"), (4, "c"), (9, "d")):
            self._insert_event(
                "cognee.improve",
                "1.6.3",
                {"session_count": count, "run_in_background": False},
                user,
            )
        self._insert_event("cognee.improve", "1.6.3", {}, "e")
        buckets = {row["session_count_bucket"] for row in self._rows("improve_daily")}
        self.assertEqual(buckets, {"0", "1", "2-5", "6+", "unknown"})

    def test_sdk_error_types_cover_search_and_recall_only(self):
        self._insert_event(
            "cognee.search EXECUTION ERRORED", "1.6.3", {"exception_type": "PermissionDeniedError"}
        )
        self._insert_event(
            "cognee.recall ERRORED", "1.6.3", {"exception_type": "CancelledError"}, "b"
        )
        self._insert_event("cognee.search EXECUTION COMPLETED", "1.6.3", {}, "d")
        rows = {
            (row["tracking_event"], row["exception_type"])
            for row in self._rows("sdk_error_types_daily")
        }
        self.assertEqual(
            rows,
            {
                ("cognee.search EXECUTION ERRORED", "PermissionDeniedError"),
                ("cognee.recall ERRORED", "CancelledError"),
            },
        )

    def test_api_exceptions_group_by_route_status_and_class(self):
        for status, user in ((404, "a"), (404, "b"), (500, "c")):
            self._insert_event(
                "API Exception Raised",
                "1.6.3",
                {"status_code": status, "exception_type": "DatasetNotFoundError"},
                user,
                endpoint="GET /api/v1/datasets/{dataset_id}",
            )
        self._insert_event(
            "API Exception Raised",
            "1.6.3",
            {"status_code": "12345", "exception_type": "x y"},
            "d",
            endpoint="POST /api/v1/recall",
        )
        rows = {
            (row["endpoint"], row["status_code"], row["exception_type"]): row
            for row in self._rows("api_exceptions_daily")
        }
        self.assertEqual(
            rows[("GET /api/v1/datasets/{dataset_id}", "404", "DatasetNotFoundError")]["events"], 2
        )
        self.assertEqual(rows[("POST /api/v1/recall", "redacted", "redacted")]["events"], 1)

    def test_socket_path_in_a_stored_endpoint_is_dropped_and_the_route_kept(self):
        for socket_path in (
            "/run/cognee/api.sock",
            "/opt/cognee/api.sock",
            "/private/var/x/api.sock",
        ):
            self._insert_event(
                "API Exception Raised",
                "1.6.3",
                {"status_code": 500, "exception_type": "RuntimeError"},
                endpoint=f"POST {socket_path}:None/api/v1/cognify",
            )

        rows = self._rows("api_exceptions_daily")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["endpoint"], "POST /api/v1/cognify")
        self.assertEqual(rows[0]["events"], 3)

        unclean_path = self.out_dir / "unclean.csv"
        with unclean_path.open("w", newline="") as handle:
            csv.writer(handle).writerows(
                [
                    ["endpoint"],
                    ["POST /run/cognee/api.sock:None/api/v1/cognify"],
                    ["POST /opt/cognee/api.sock:None/api/v1/cognify"],
                    ["POST /private/var/x/api.sock:None/api/v1/cognify"],
                ]
            )
        with self.assertRaisesRegex(SystemExit, "PRIVACY GUARD"):
            self.extract._guard(unclean_path)

        route_path = self.out_dir / "route.csv"
        route_path.write_text(
            "endpoint\nPOST /api/v1/pipelines/{pipeline_id}/run/now\n", encoding="utf-8"
        )
        self.extract._guard(route_path)

    def test_gliner_install_rows_keep_platform_names_only(self):
        props = {
            "os": "Darwin",
            "arch": "arm64",
            "torch_index": "pytorch-cpu",
            "python_version": "3.12.4",
        }
        self._insert_event("GLiNER Runtime Install Started", "1.6.3", props)
        self._insert_event("GLiNER Runtime Install Completed", "1.6.3", props)
        self._insert_event(
            "GLiNER Runtime Install Failed",
            "1.6.3",
            {**props, "torch_index": "https://mirror.example.com/x"},
            "b",
        )
        rows = {row["tracking_event"]: row for row in self._rows("gliner_install_daily")}
        self.assertEqual(rows["GLiNER Runtime Install Started"]["os"], "Darwin")
        self.assertEqual(rows["GLiNER Runtime Install Completed"]["python_version"], "3.12.4")
        self.assertEqual(rows["GLiNER Runtime Install Failed"]["torch_index"], "redacted")

    def test_run_durations_are_percentiles_per_run(self):
        from datetime import datetime, timedelta, timezone

        start = datetime(2026, 10, 4, 12, 0, 0, tzinfo=timezone.utc)
        for run_id, seconds in (("r1", 10), ("r2", 30), ("r3", 110)):
            self._insert_event(
                "Pipeline Run Started",
                "1.6.3",
                {"pipeline_run_id": run_id, "pipeline_event_scope": "run"},
                event_timestamp=start,
            )
            self._insert_event(
                "Pipeline Run Started",
                "1.6.3",
                {"pipeline_run_id": run_id, "pipeline_event_scope": "run"},
                event_timestamp=start + timedelta(seconds=1),
            )
            terminal = "Pipeline Run Errored" if run_id == "r3" else "Pipeline Run Completed"
            self._insert_event(
                terminal,
                "1.6.3",
                {"pipeline_run_id": run_id, "pipeline_event_scope": "run"},
                event_timestamp=start + timedelta(seconds=seconds),
            )
        self._insert_event(
            "Pipeline Run Started", "1.6.3", {"pipeline_run_id": "silent"}, event_timestamp=start
        )
        self._insert_event("Pipeline Run Started", "1.5.4", {}, event_timestamp=start)  # no run id
        (row,) = self._rows("pipeline_run_durations_daily")
        self.assertEqual(row["runs_timed"], 3)
        self.assertEqual(row["p50_seconds"], 30.0)
        self.assertEqual(row["max_seconds"], 110.0)

    def test_task_errors_group_by_identifier_task_names(self):
        self._insert_event(
            "Coroutine Task Errored",
            "1.6.3",
            {"exception_type": "ValueError"},
            task_name="extract_graph_from_data",
        )
        self._insert_event(
            "Coroutine Task Errored",
            "1.6.3",
            {"exception_type": "ValueError"},
            "b",
            task_name="extract_graph_from_data",
        )
        self._insert_event(
            "Async Generator Task Errored", "1.6.3", {}, "c", task_name="person@example.com"
        )
        self._insert_event(
            "Coroutine Task Started", "1.6.3", {}, task_name="extract_graph_from_data"
        )
        rows = {
            (row["task_name"], row["exception_type"]): row
            for row in self._rows("task_error_types_daily")
        }
        self.assertEqual(rows[("extract_graph_from_data", "ValueError")]["errors"], 2)
        self.assertEqual(rows[("redacted", "unknown")]["errors"], 1)

    def test_raw_ids_in_endpoints_are_folded_into_a_placeholder(self):
        """Older builds send the raw path; the id is folded before grouping and
        before the guard sees the file."""
        for user in ("a", "a", "b"):
            self._insert_event(
                "Recall API Endpoint Invoked",
                "1.5.4",
                {},
                user,
                endpoint="POST /api/v1/recall/12345678-1234-1234-1234-123456789abc",
            )
        self._insert_event(
            "API Exception Raised",
            "1.5.4",
            {"status_code": 404, "exception_type": "DatasetNotFoundError"},
            endpoint="GET /api/v1/datasets/ABCDEF01-1234-1234-1234-123456789ABC/graph",
        )
        (row,) = self._rows("api_endpoint_daily")
        self.assertEqual(row["endpoint"], "POST /api/v1/recall/{id}")
        self.assertEqual(row["events"], 3)
        (row,) = self._rows("api_exceptions_daily")
        self.assertEqual(row["endpoint"], "GET /api/v1/datasets/{id}/graph")

    def test_path_like_models_are_redacted_and_rejected_by_the_guard(self):
        for model in (
            "/Users/alice/models/x.gguf",
            "C:\\Users\\alice\\x.gguf",
            "/home/alice/m",
            "/run/cognee.sock/api/v1/health",
            "/var/run/cognee.sock/api/v1/health",
            "/tmp/cognee.sock/api/v1/health",
            "/private/var/folders/xx/cognee.sock/api/v1/health",
            "/private/tmp/cognee.sock/api/v1/health",
        ):
            with self.subTest(model=model):
                self.connection.execute("DELETE FROM analytics.main.pipeline_events")
                self._insert(model=model)
                self.assertEqual(self._provider_rows()[0]["llm_model"], "redacted")
                path = self.out_dir / "unsafe.csv"
                with path.open("w", newline="") as handle:
                    csv.writer(handle).writerows([["llm_model"], [model]])
                with self.assertRaisesRegex(SystemExit, "PRIVACY GUARD"):
                    self.extract._guard(path)
        # route templates stay: lower-case segments are not account directories
        path = self.out_dir / "routes.csv"
        with path.open("w", newline="") as handle:
            csv.writer(handle).writerows(
                [["endpoint"], ["GET /api/v1/users/me"], ["GET /users/me"], ["POST /v1/add"]]
            )
        self.extract._guard(path)
        # ...while the SQL redaction, which lower-cases, still catches a macOS home dir
        self.connection.execute("DELETE FROM analytics.main.pipeline_events")
        self._insert(model="/USERS/alice/x.gguf")
        self.assertEqual(self._provider_rows()[0]["llm_model"], "redacted")


if __name__ == "__main__":
    unittest.main()
