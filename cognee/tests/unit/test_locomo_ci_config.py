"""CI provenance must describe the actual run without publishing credentials."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / ".github/scripts/locomo_run_config.py"


@pytest.fixture
def ci_run(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("locomo_run_config", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(module.subprocess, "check_output", lambda *a, **k: "commit-under-test\n")
    versions = {"cognee": "1.6.8", "ladybug": "0.22.3", "lancedb": "0.38.0", "litellm": "1.96.2"}
    monkeypatch.setattr(module, "version", versions.__getitem__)
    for key, value in {
        "GITHUB_REPOSITORY": "topoteretes/cognee",
        "GITHUB_REF": "refs/heads/dev",
        "GITHUB_RUN_ID": "123",
        "GITHUB_RUN_ATTEMPT": "2",
        "CONFIGURATION": "20-20-20",
        "BENCHMARK_OUTCOME": "success",
        "LLM_PROVIDER": "openai",
        "EMBEDDING_PROVIDER": "openai",
        "EMBEDDING_MODEL": "openai/text-embedding-3-large",
        "ENABLE_BACKEND_ACCESS_CONTROL": "false",
        "CACHING": "true",
        "AUTO_FEEDBACK": "false",
        "LLM_API_KEY": "secret-must-not-appear",
        "OPENAI_API_KEY": "another-secret-must-not-appear",
    }.items():
        monkeypatch.setenv(key, value)

    locomo = Path("cognee/eval_framework/locomo")
    paths = [
        tmp_path / "download/locomo.json",
        locomo / "configs/locomo_hybrid_20_20_20.json",
        locomo / "report_artifacts/gold_exclusions.json",
        tmp_path / "renamed-prompts/answer.md",
        tmp_path / "renamed-prompts/judge.md",
        locomo / "prompts/graph_extraction_conversations.txt",
        locomo / "prompts/summarize_content_questions.txt",
        tmp_path / "renamed-prompts/dates.md",
    ]
    # Move the harness's paths, not the writer's: copied path strings must fail.
    monkeypatch.setattr(module.run_locomo_eval, "DEFAULT_DATA_PATH", paths[0])
    monkeypatch.setattr(module.answer, "QA_PROMPT_PATH", paths[3])
    monkeypatch.setattr(module.llm_judge, "_PROMPT_PATH", paths[4])
    monkeypatch.setattr(module.dates, "PROMPT_PATH", paths[7])
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"fixture: {path.name}")
    run_dir = Path("temp/locomo_runs/123-2")
    run_dir.mkdir(parents=True)
    manifest = {
        "config_json_path": str(paths[1]),
        "scope": {"gold_exclusions": str(paths[2]), "excluded_question_types": ["open_domain"]},
        "conversations": [1],
        "answer_model": "openai/gpt-5-mini",
        "judge_model": "openai/gpt-5.1",
        "extraction_prompt": None,
        "summary_prompt": None,
        "resolve_dates": False,
    }
    manifest_path = run_dir / "run_manifest_20261201T120000Z.json"
    manifest_path.write_text(json.dumps(manifest))
    return module, run_dir, manifest_path, paths


def test_config_keeps_harness_settings_and_hashes_but_not_secrets(ci_run):
    module, run_dir, manifest_path, paths = ci_run
    module.write_run_config(run_dir)
    text = (run_dir / "run_config.json").read_text()
    config = json.loads(text)
    for key, value in json.loads(manifest_path.read_text()).items():
        assert config[key] == value
    assert config["git_head"] == "commit-under-test"
    assert config["ci"]["GITHUB_RUN_ATTEMPT"] == "2"
    assert config["dataset_sha256"] == hashlib.sha256(paths[0].read_bytes()).hexdigest()
    assert config["sha256"]["answer_prompt"] == hashlib.sha256(paths[3].read_bytes()).hexdigest()
    assert config["sha256"]["judge_prompt"] == hashlib.sha256(paths[4].read_bytes()).hexdigest()
    assert config["stack"]["ladybug"] == "0.22.3"
    assert "API_KEY" not in text
    assert "secret-must-not-appear" not in text


def test_adapted_run_records_all_extra_prompt_hashes(ci_run):
    module, run_dir, manifest_path, paths = ci_run
    manifest = json.loads(manifest_path.read_text())
    manifest.update(
        extraction_prompt=str(paths[5]), summary_prompt=str(paths[6]), resolve_dates=True
    )
    manifest_path.write_text(json.dumps(manifest))
    module.write_run_config(run_dir)
    config = json.loads((run_dir / "run_config.json").read_text())
    for key, path in zip(("extraction_prompt", "summary_prompt", "date_prompt"), paths[5:]):
        assert config["sha256"][key] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_failed_download_keeps_failure_provenance_without_fabricated_hash(ci_run, monkeypatch):
    module, run_dir, _, paths = ci_run
    paths[0].unlink()
    monkeypatch.setenv("BENCHMARK_OUTCOME", "failure")
    module.write_run_config(run_dir)
    config = json.loads((run_dir / "run_config.json").read_text())
    assert config["dataset_sha256"] is None
    assert config["ci"]["BENCHMARK_OUTCOME"] == "failure"


@pytest.mark.parametrize("missing_index", range(1, 8))
def test_missing_config_or_prompt_fails_instead_of_recording_null(ci_run, missing_index):
    module, run_dir, manifest_path, paths = ci_run
    manifest = json.loads(manifest_path.read_text())
    manifest.update(
        extraction_prompt=str(paths[5]), summary_prompt=str(paths[6]), resolve_dates=True
    )
    manifest_path.write_text(json.dumps(manifest))
    paths[missing_index].unlink()

    with pytest.raises(FileNotFoundError):
        module.write_run_config(run_dir)
    assert not (run_dir / "run_config.json").exists()


@pytest.mark.parametrize("count", [0, 2])
def test_refuses_missing_or_ambiguous_driver_manifest(ci_run, count):
    module, run_dir, manifest_path, _ = ci_run
    if count == 0:
        manifest_path.unlink()
    else:
        (run_dir / "run_manifest_another.json").write_text(manifest_path.read_text())
    with pytest.raises(ValueError, match="Expected one driver manifest"):
        module.write_run_config(run_dir)
    assert not (run_dir / "run_config.json").exists()
