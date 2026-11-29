"""analyze_code_repo: who may run an enola analysis, on which directory, and what is kept.

The enola runner is replaced throughout: these tests are about the entry
point (permission, the repository taken from the Data row, the path gate, the
dataset lock, the stored review) and the route in front of it. The analyses
themselves run against the real binary in
tests/unit/tasks/code_graph/test_enola_analysis_real_binary.py.
"""

import importlib
import json
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import cognee
from cognee.infrastructure.locks import held_datasets
from cognee.modules.data.exceptions import DatasetNotFoundError
from cognee.modules.ingestion.exceptions import IngestionError
from cognee.modules.operations.remote_caller import remote_caller_scope
from cognee.tasks.code_graph.analysis import AnalysisOutput, CodeAnalysisError
from cognee.tasks.code_graph.models import CodeReview
from cognee.tasks.code_graph.resolve_repo import CodeRepositoryError

entry = importlib.import_module("cognee.api.v1.analyze_code_repo.analyze_code_repo")
router_module = importlib.import_module(
    "cognee.api.v1.analyze_code_repo.routers.get_analyze_code_repo_router"
)
analysis_module = importlib.import_module("cognee.tasks.code_graph.analysis")
review_module = importlib.import_module("cognee.tasks.code_graph.review")
enola_module = importlib.import_module("cognee.tasks.code_graph.enola")
cluster_module = importlib.import_module("cognee.tasks.code_graph.cluster")
resolve_repo_module = importlib.import_module("cognee.tasks.code_graph.resolve_repo")
save_module = importlib.import_module("cognee.tasks.ingestion.save_data_item_to_storage")
data_methods = importlib.import_module("cognee.modules.data.methods")

REAL_RUN_CLUSTER_ANALYSIS = analysis_module.run_cluster_analysis

USER = SimpleNamespace(id=uuid4(), email="dev@example.com", tenant_id=None)
VERDICT = {"status": "clean", "edges_added": 1}


def _row(repo_path, **metadata):
    return SimpleNamespace(
        id=uuid4(),
        system_metadata={"source": "code_repo", "repo_path": str(repo_path), **metadata},
    )


class _Deployment:
    """A dataset with code_repo rows, and a record of what the entry point did."""

    def __init__(self, monkeypatch, tmp_path, repo_names=("shop",)):
        self.dataset = SimpleNamespace(id=uuid4(), name="code", owner_id=uuid4())
        self.rows = []
        for name in repo_names:
            repo_path = tmp_path / "checkouts" / name
            repo_path.mkdir(parents=True)
            self.rows.append(_row(repo_path))
        self.events = []
        self.repository_runs = []
        self.cluster_runs = []
        self.stored = []
        self.answer = AnalysisOutput(exit_code=0, output={"target": "pkg.Alpha"})
        self.graph_snapshot_id = "sha256:graph"

        monkeypatch.setenv("TELEMETRY_DISABLED", "1")
        monkeypatch.delenv("COGNEE_ALLOWED_LOCAL_FILE_ROOTS", raising=False)
        monkeypatch.setattr(save_module.settings, "accept_local_file_path", None)
        monkeypatch.setattr("cognee.low_level.setup", AsyncMock())
        monkeypatch.setattr(
            "cognee.modules.users.methods.get_default_user", AsyncMock(return_value=USER)
        )
        monkeypatch.setattr(resolve_repo_module, "default_clones_dir", lambda: tmp_path / "clones")
        monkeypatch.setattr(entry, "_resolve_dataset", self._resolve_dataset)
        monkeypatch.setattr(cluster_module, "dataset_code_repo_rows", self._rows)
        monkeypatch.setattr(enola_module, "enola_version", AsyncMock(return_value="0.5.4"))
        monkeypatch.setattr(analysis_module, "run_repository_analysis", self._run_repository)
        monkeypatch.setattr(analysis_module, "run_cluster_analysis", self._run_cluster)
        monkeypatch.setattr(review_module, "loaded_snapshot_id", self._loaded_snapshot_id)
        monkeypatch.setattr(review_module, "build_code_review", self._build_code_review)
        monkeypatch.setattr(review_module, "store_repository_record", self._store_record)
        monkeypatch.setattr(
            "cognee.context_global_variables.set_database_global_context_variables",
            self._database_context,
        )

    async def _resolve_dataset(self, dataset, user):
        self.events.append(("resolve", dataset, user))
        return self.dataset

    async def _rows(self, dataset_id):
        assert dataset_id == self.dataset.id
        return self.rows

    @asynccontextmanager
    async def _database_context(self, dataset_id, owner_id):
        assert (dataset_id, owner_id) == (self.dataset.id, self.dataset.owner_id)
        # The canonical order: dataset lock first, then the database context.
        assert self.dataset.id in held_datasets.get()
        self.events.append("context_enter")
        yield
        self.events.append("context_exit")

    async def _run_repository(self, analysis, repo_path, timeout=600.0):
        self.events.append("enola")
        self.repository_runs.append(
            SimpleNamespace(
                analysis=analysis,
                repo_path=repo_path,
                timeout=timeout,
                lock_held=self.dataset.id in held_datasets.get(),
            )
        )
        return self.answer

    async def _run_cluster(self, analysis, config_text, subject, timeout=600.0):
        self.events.append("enola")
        self.cluster_runs.append(
            SimpleNamespace(
                analysis=analysis,
                config_text=config_text,
                timeout=timeout,
                lock_held=self.dataset.id in held_datasets.get(),
            )
        )
        return self.answer

    async def _loaded_snapshot_id(self, repo_path):
        self.events.append("read_snapshot_id")
        if self.graph_snapshot_id is None:
            raise CodeAnalysisError("not loaded", code="not_indexed")
        return self.graph_snapshot_id

    async def _build_code_review(
        self, repo_path, base, verdict, exit_code, enola_version, graph_snapshot_id
    ):
        return CodeReview(
            name=repo_path.name,
            repo=repo_path.name,
            base=base,
            base_commit="c2fcac5e",
            reviewed_at="2026-11-26T16:19:34+00:00",
            enola_version=enola_version,
            exit_code=exit_code,
            graph_snapshot_id=graph_snapshot_id,
            rule_files_changed=["enola-intent.yaml"],
            verdict=verdict,
        )

    async def _store_record(self, record, edge_name, data, dataset, user):
        self.events.append("store")
        self.stored.append(
            SimpleNamespace(
                review=record, edge_name=edge_name, data=data, dataset=dataset, user=user
            )
        )


@pytest.fixture
def deployment(monkeypatch, tmp_path):
    return _Deployment(monkeypatch, tmp_path)


@pytest.mark.asyncio
async def test_analysis_runs_on_the_directory_of_the_data_row_under_the_dataset_lock(deployment):
    result = await cognee.analyze_code_repo(
        "impact", {"target": "Alpha"}, dataset="code", user=USER, timeout=90.0
    )

    (run,) = deployment.repository_runs
    assert run.repo_path == Path(deployment.rows[0].system_metadata["repo_path"])
    assert run.analysis.name == "impact" and run.analysis.target == "Alpha"
    assert run.timeout == 90.0
    assert run.lock_held
    assert deployment.dataset.id not in held_datasets.get()
    assert deployment.events[0] == ("resolve", "code", USER)

    assert result.model_dump() == {
        "analysis": "impact",
        "dataset_id": deployment.dataset.id,
        "data_ids": [deployment.rows[0].id],
        "enola_version": "0.5.4",
        "exit_code": 0,
        "output": {"target": "pkg.Alpha"},
        "review": None,
        "stored_as": None,
    }
    # impact stores nothing.
    assert deployment.stored == [] and "context_enter" not in deployment.events


@pytest.mark.asyncio
async def test_parameters_are_validated_before_anything_is_resolved(deployment):
    with pytest.raises(CodeAnalysisError) as exc_info:
        await cognee.analyze_code_repo("check", {"base": "--output=/x"}, dataset="code", user=USER)

    assert exc_info.value.error_code == "invalid_argument"
    assert deployment.events == []


@pytest.mark.asyncio
async def test_write_permission_is_required(monkeypatch, deployment):
    asked = []

    async def by_name(name, user, permission):
        asked.append((name, user, permission))

    async def by_id(user, dataset_id, permission):
        asked.append((dataset_id, user, permission))

    monkeypatch.undo()  # the deployment's own _resolve_dataset stub
    monkeypatch.setenv("TELEMETRY_DISABLED", "1")
    monkeypatch.setattr("cognee.low_level.setup", AsyncMock())
    monkeypatch.setattr(data_methods, "get_authorized_dataset_by_name", by_name)
    monkeypatch.setattr(
        importlib.import_module("cognee.modules.data.methods.get_authorized_dataset"),
        "get_authorized_dataset",
        by_id,
    )
    run = AsyncMock()
    monkeypatch.setattr(analysis_module, "run_repository_analysis", run)
    dataset_id = uuid4()

    for dataset in ("someone_elses", dataset_id):
        with pytest.raises(DatasetNotFoundError) as exc_info:
            await cognee.analyze_code_repo("flows", dataset=dataset, user=USER)
        assert exc_info.value.status_code == 404

    assert asked == [("someone_elses", USER, "write"), (dataset_id, USER, "write")]
    run.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_network_caller_cannot_analyse_a_server_path(deployment):
    """The row may have been stored by a local caller; the gate is asked again."""
    with remote_caller_scope(), pytest.raises(IngestionError) as exc_info:
        await cognee.analyze_code_repo("flows", dataset="code", user=USER)

    assert exc_info.value.status_code == 403
    assert "ACCEPT_LOCAL_FILE_PATH" in exc_info.value.message
    assert deployment.repository_runs == []
    assert deployment.dataset.id not in held_datasets.get()


@pytest.mark.asyncio
async def test_a_network_caller_may_analyse_a_server_path_once_the_server_admits_it(
    monkeypatch, deployment
):
    monkeypatch.setattr(save_module.settings, "accept_local_file_path", True)

    with remote_caller_scope():
        await cognee.analyze_code_repo("flows", dataset="code", user=USER)

    assert len(deployment.repository_runs) == 1


@pytest.mark.asyncio
async def test_an_explicit_refusal_of_local_paths_holds_for_local_callers_too(
    monkeypatch, deployment
):
    monkeypatch.setattr(save_module.settings, "accept_local_file_path", False)

    with pytest.raises(IngestionError):
        await cognee.analyze_code_repo("flows", dataset="code", user=USER)

    assert deployment.repository_runs == []


@pytest.mark.asyncio
async def test_a_repository_cognee_cloned_is_analysed_for_a_network_caller(deployment, tmp_path):
    clone = tmp_path / "clones" / "github.com__acme__shop"
    clone.mkdir(parents=True)
    deployment.rows[:] = [_row(clone, repo_url="https://github.com/acme/shop")]

    with remote_caller_scope():
        await cognee.analyze_code_repo("flows", dataset="code", user=USER)

    assert deployment.repository_runs[0].repo_path == clone


@pytest.mark.asyncio
async def test_a_link_out_of_the_clones_directory_is_a_server_path(deployment, tmp_path):
    (tmp_path / "clones").mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    link = tmp_path / "clones" / "linked"
    link.symlink_to(outside, target_is_directory=True)
    deployment.rows[:] = [_row(link)]

    with remote_caller_scope(), pytest.raises(IngestionError):
        await cognee.analyze_code_repo("flows", dataset="code", user=USER)

    assert deployment.repository_runs == []


@pytest.mark.asyncio
async def test_a_path_outside_the_allowed_roots_is_refused(monkeypatch, deployment, tmp_path):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    monkeypatch.setenv("COGNEE_ALLOWED_LOCAL_FILE_ROOTS", str(allowed))

    with pytest.raises(CodeRepositoryError) as exc_info:
        await cognee.analyze_code_repo("flows", dataset="code", user=USER)

    assert exc_info.value.status_code == 403
    assert "COGNEE_ALLOWED_LOCAL_FILE_ROOTS" in exc_info.value.message
    assert deployment.repository_runs == []

    inside = allowed / "shop"
    inside.mkdir()
    deployment.rows[:] = [_row(inside)]
    await cognee.analyze_code_repo("flows", dataset="code", user=USER)
    assert deployment.repository_runs[0].repo_path == inside


@pytest.mark.asyncio
async def test_a_dataset_without_a_code_repository_is_refused(deployment):
    deployment.rows[:] = []

    with pytest.raises(CodeAnalysisError) as exc_info:
        await cognee.analyze_code_repo("flows", dataset="code", user=USER)

    assert exc_info.value.error_code == "no_code_repository"
    assert exc_info.value.error_param == "dataset"


@pytest.mark.asyncio
async def test_a_data_id_that_is_no_code_repository_of_the_dataset_is_refused(deployment):
    with pytest.raises(CodeAnalysisError) as exc_info:
        await cognee.analyze_code_repo("flows", dataset="code", data_id=uuid4(), user=USER)

    assert exc_info.value.error_code == "no_code_repository"
    assert exc_info.value.error_param == "data_id"
    assert deployment.repository_runs == []

    await cognee.analyze_code_repo(
        "flows", dataset="code", data_id=deployment.rows[0].id, user=USER
    )
    assert len(deployment.repository_runs) == 1


@pytest.mark.asyncio
async def test_a_repository_whose_directory_is_gone_is_refused(deployment, tmp_path):
    deployment.rows[:] = [_row(tmp_path / "moved_away")]

    with pytest.raises(CodeAnalysisError) as exc_info:
        await cognee.analyze_code_repo("flows", dataset="code", user=USER)

    assert exc_info.value.error_code == "repository_unavailable"
    assert deployment.repository_runs == []


@pytest.mark.asyncio
async def test_check_stores_its_verdict_on_the_repository_row(deployment):
    deployment.answer = AnalysisOutput(exit_code=1, output=VERDICT)

    result = await cognee.analyze_code_repo("check", {"base": "main"}, dataset="code", user=USER)

    # The loaded graph is read before enola runs, the verdict stored after;
    # no database context (a dataset queue slot) is held while enola runs.
    assert deployment.events[1:] == [
        "context_enter",
        "read_snapshot_id",
        "context_exit",
        "enola",
        "context_enter",
        "store",
        "context_exit",
    ]
    (stored,) = deployment.stored
    assert stored.data is deployment.rows[0]
    assert stored.dataset is deployment.dataset and stored.user is USER
    assert stored.review.verdict == VERDICT
    assert stored.review.base == "main" and stored.review.exit_code == 1
    assert stored.review.enola_version == "0.5.4"
    assert stored.review.graph_snapshot_id == "sha256:graph"
    assert stored.edge_name == "reviews"

    assert result.exit_code == 1 and result.output == VERDICT
    assert result.stored_as == "review"
    assert result.review.model_dump() == {
        "repo": "shop",
        "base": "main",
        "base_commit": "c2fcac5e",
        "reviewed_at": "2026-11-26T16:19:34+00:00",
        "graph_snapshot_id": "sha256:graph",
        "rule_files_changed": ["enola-intent.yaml"],
    }


@pytest.mark.asyncio
async def test_check_on_a_repository_whose_graph_is_not_loaded_never_runs_enola(deployment):
    deployment.graph_snapshot_id = None

    with pytest.raises(CodeAnalysisError) as exc_info:
        await cognee.analyze_code_repo("check", {"base": "main"}, dataset="code", user=USER)

    assert exc_info.value.error_code == "not_indexed"
    assert deployment.repository_runs == [] and deployment.stored == []
    assert deployment.dataset.id not in held_datasets.get()


MINED = [
    {"type": "mining-report", "candidates": 1, "min_support": 10},
    {"type": "candidate", "rank": 1, "identity": "a", "yaml": "rules: []\n"},
    {"type": "suppressed", "family": "naming", "tautological": 3},
]
PLANNED = {
    "repo": "shop",
    "snapshot": {"generated_at": "2026-11-29T18:27:50Z"},
    "constraints_declared": True,
    "targets": [{"target": "app/util.py", "kind": "path", "no_rule_governs": True}],
}


@pytest.mark.asyncio
async def test_constraints_mine_stores_its_candidates_on_the_repository_row(deployment):
    deployment.answer = AnalysisOutput(exit_code=0, output=MINED)

    result = await cognee.analyze_code_repo("constraints_mine", dataset="code", user=USER)

    assert deployment.events[1:] == [
        "context_enter",
        "read_snapshot_id",
        "context_exit",
        "enola",
        "context_enter",
        "store",
        "context_exit",
    ]
    (stored,) = deployment.stored
    assert stored.data is deployment.rows[0] and stored.edge_name == "proposes_rules"
    assert type(stored.review).__name__ == "CodeRuleProposals"
    assert stored.review.repo == "shop" and stored.review.candidates == [MINED[1]]
    assert stored.review.enola_version == "0.5.4"
    assert stored.review.graph_snapshot_id == "sha256:graph"
    assert result.output == MINED and result.review is None
    assert result.stored_as == "rule_proposals"


@pytest.mark.asyncio
async def test_plan_of_paths_stores_the_rules_of_each_path(deployment):
    deployment.answer = AnalysisOutput(exit_code=0, output=PLANNED)

    result = await cognee.analyze_code_repo(
        "plan", {"paths": ["app/util.py"], "no_radius": True}, dataset="code", user=USER
    )

    (stored,) = deployment.stored
    assert stored.data is deployment.rows[0] and stored.edge_name == "plans_rules"
    assert type(stored.review).__name__ == "CodeRulePlan"
    assert stored.review.files == {"app/util.py": {"no_rule_governs": True}}
    assert stored.review.graph_snapshot_id == "sha256:graph"
    assert result.output == PLANNED and result.stored_as == "rules_for_file"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "params",
    [
        {"symbols": ["pkg.Alpha"]},
        # A patch is evaluated over a scratch copy: not the repository's state.
        {"paths": ["app/util.py"], "patch": "--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n"},
    ],
)
async def test_plan_of_symbols_or_of_a_patch_stores_nothing(deployment, params):
    deployment.answer = AnalysisOutput(exit_code=0, output=PLANNED)

    result = await cognee.analyze_code_repo("plan", params, dataset="code", user=USER)

    assert deployment.stored == [] and "read_snapshot_id" not in deployment.events
    assert result.stored_as is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "analysis, params", [("constraints_mine", None), ("plan", {"paths": ["app/util.py"]})]
)
async def test_an_answer_that_cannot_be_stored_is_not_computed(deployment, analysis, params):
    deployment.graph_snapshot_id = None

    with pytest.raises(CodeAnalysisError) as exc_info:
        await cognee.analyze_code_repo(analysis, params, dataset="code", user=USER)

    assert exc_info.value.error_code == "not_indexed"
    assert deployment.repository_runs == [] and deployment.stored == []


@pytest.mark.asyncio
async def test_constraints_mine_over_a_cluster_stores_nothing(monkeypatch, tmp_path):
    deployment = _Deployment(monkeypatch, tmp_path, repo_names=("api", "web"))
    deployment.answer = AnalysisOutput(exit_code=0, output=MINED)

    result = await cognee.analyze_code_repo("constraints_mine", dataset="code", user=USER)

    assert len(deployment.cluster_runs) == 1 and deployment.stored == []
    assert result.output == MINED and result.stored_as is None


@pytest.mark.asyncio
async def test_a_multi_repository_dataset_runs_over_its_cluster(monkeypatch, tmp_path):
    deployment = _Deployment(monkeypatch, tmp_path, repo_names=("api", "web", "worker"))
    deployment.answer = AnalysisOutput(exit_code=0, output=[])

    result = await cognee.analyze_code_repo("coverage", dataset="code", user=USER, timeout=100.0)

    assert deployment.repository_runs == []
    (run,) = deployment.cluster_runs
    assert run.lock_held
    # The config generate used: every member, the dataset's own directories.
    repo_paths = [Path(row.system_metadata["repo_path"]) for row in deployment.rows]
    assert run.config_text == enola_module.render_cluster_config(
        repo_paths,
        f".enola-{deployment.dataset.id}",
        tmp_path / "clones" / ".enola-clusters" / str(deployment.dataset.id),
    )
    # One run covers all three repositories.
    assert run.timeout == 300.0
    assert result.data_ids == [row.id for row in deployment.rows]
    assert result.review is None


@pytest.mark.asyncio
async def test_every_repository_of_a_cluster_passes_the_path_gate(monkeypatch, tmp_path):
    deployment = _Deployment(monkeypatch, tmp_path, repo_names=("api", "web"))
    clone = tmp_path / "clones" / "api"
    clone.mkdir(parents=True)
    deployment.rows[0] = _row(clone)

    with remote_caller_scope(), pytest.raises(IngestionError):
        await cognee.analyze_code_repo("coverage", dataset="code", user=USER)

    assert deployment.cluster_runs == []


@pytest.mark.asyncio
async def test_a_repository_analysis_is_refused_on_a_multi_repository_dataset(
    monkeypatch, tmp_path
):
    deployment = _Deployment(monkeypatch, tmp_path, repo_names=("api", "web"))
    # The real cluster runner, which refuses before it runs enola.
    monkeypatch.setattr(analysis_module, "run_cluster_analysis", REAL_RUN_CLUSTER_ANALYSIS)
    run_enola = AsyncMock()
    monkeypatch.setattr(analysis_module, "run_enola_command", run_enola)

    with pytest.raises(CodeAnalysisError) as exc_info:
        await cognee.analyze_code_repo(
            "check",
            {"base": "main"},
            dataset="code",
            data_id=deployment.rows[0].id,
            user=USER,
        )

    assert exc_info.value.error_code == "multi_repository_dataset"
    assert "not supported for a multi-repository dataset" in exc_info.value.message
    run_enola.assert_not_awaited()
    assert deployment.stored == []


# --- POST /api/v1/code/analyze -------------------------------------------------


@pytest.fixture
def client(monkeypatch, deployment):
    from cognee.api.client import exception_handler
    from cognee.exceptions import CogneeApiError
    from cognee.modules.users.methods import get_authenticated_user

    monkeypatch.setattr(router_module, "send_telemetry", lambda *args, **kwargs: None)
    app = FastAPI()
    app.include_router(router_module.get_analyze_code_repo_router(), prefix="/api/v1/code")
    app.add_exception_handler(CogneeApiError, exception_handler)
    app.dependency_overrides[get_authenticated_user] = lambda: USER
    return TestClient(app)


def test_route_runs_the_analysis_for_the_authenticated_user(client, deployment):
    deployment.answer = AnalysisOutput(exit_code=0, output=VERDICT)

    response = client.post(
        "/api/v1/code/analyze",
        json={
            "analysis": "check",
            "params": {"base": "main", "failOn": ["cycles"]},
            "datasetId": str(deployment.dataset.id),
            "dataId": str(deployment.rows[0].id),
        },
    )

    assert response.status_code == 200, response.text
    assert deployment.events[0] == ("resolve", deployment.dataset.id, USER)
    assert deployment.repository_runs[0].analysis.fail_on == ["cycles"]
    assert response.json() == {
        "analysis": "check",
        "dataset_id": str(deployment.dataset.id),
        "data_ids": [str(deployment.rows[0].id)],
        "enola_version": "0.5.4",
        "exit_code": 0,
        "output": VERDICT,
        "review": {
            "repo": "shop",
            "base": "main",
            "base_commit": "c2fcac5e",
            "reviewed_at": "2026-11-26T16:19:34+00:00",
            "graph_snapshot_id": "sha256:graph",
            "rule_files_changed": ["enola-intent.yaml"],
        },
        "stored_as": "review",
    }


def test_route_defaults_to_the_main_dataset_and_accepts_snake_case(client, deployment):
    response = client.post("/api/v1/code/analyze", json={"analysis": "flows"})

    assert response.status_code == 200, response.text
    assert deployment.events[0] == ("resolve", "main_dataset", USER)

    response = client.post(
        "/api/v1/code/analyze",
        json={"analysis": "flows", "dataset": "code", "data_id": str(deployment.rows[0].id)},
    )
    assert response.status_code == 200, response.text


@pytest.mark.parametrize(
    ("body", "code", "param"),
    [
        ({"analysis": "generate"}, "unknown_analysis", "analysis"),
        ({"analysis": "check", "params": {"base": "--output=/x"}}, "invalid_argument", "base"),
        ({"analysis": "plan", "params": {"paths": ["../x"]}}, "invalid_argument", "paths.0"),
        (
            {"analysis": "impact", "params": {"target": "x", "argv": ["-w"]}},
            "invalid_argument",
            "argv",
        ),
    ],
)
def test_route_answers_422_with_a_stable_code_and_param(client, deployment, body, code, param):
    response = client.post("/api/v1/code/analyze", json=body)

    assert response.status_code == 422, response.text
    payload = response.json()
    assert payload["code"] == code and payload["param"] == param
    assert "[CodeAnalysisError]" in payload["detail"]
    assert deployment.repository_runs == []


def test_route_refuses_a_request_naming_two_datasets_or_a_path(client, deployment):
    response = client.post(
        "/api/v1/code/analyze",
        json={"analysis": "flows", "dataset": "code", "datasetId": str(uuid4())},
    )
    assert response.status_code == 422

    # No field takes a repository path: the row's own is the only one used.
    response = client.post(
        "/api/v1/code/analyze",
        json={"analysis": "flows", "params": {"repo_path": "/etc"}},
    )
    assert response.status_code == 422 and response.json()["code"] == "invalid_argument"
    assert deployment.repository_runs == []


def test_route_reports_what_enola_said_when_it_could_not_run(client, deployment, monkeypatch):
    async def could_not_run(analysis, repo_path, timeout=600.0):
        raise enola_module.EnolaCommandError(
            message='enola exited with code 2. stderr tail: no facts matching "nope"'
        )

    monkeypatch.setattr(analysis_module, "run_repository_analysis", could_not_run)

    response = client.post(
        "/api/v1/code/analyze", json={"analysis": "impact", "params": {"target": "nope"}}
    )

    assert response.status_code == 422
    assert 'no facts matching "nope"' in response.json()["detail"]
    assert "[EnolaCommandError]" in response.json()["detail"]
    assert "code" not in response.json()


def test_route_is_documented_in_the_openapi_schema(client):
    schema = client.app.openapi()

    operation = schema["paths"]["/api/v1/code/analyze"]["post"]
    assert "constraints_lint" in operation["description"]
    assert "## Request Parameters" in operation["description"]
    assert "`base` (required)" in operation["description"]
    result = schema["components"]["schemas"]["CodeAnalysisResult"]["properties"]
    assert {"analysis", "dataset_id", "data_ids", "enola_version", "exit_code", "output"} <= set(
        result
    )
    payload = schema["components"]["schemas"]["CodeAnalysisPayloadDTO"]["properties"]
    assert {"analysis", "params", "dataset", "datasetId", "dataId"} <= set(payload)
    assert json.dumps(schema)  # serializable
