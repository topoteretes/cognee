"""Record CI provenance alongside the existing LoCoMo driver's run manifest.

The harness owns evaluation settings and scores. This script only combines its
manifest with file hashes, installed versions and an allowlist of CI metadata;
it never serializes provider credentials or the complete process environment.
"""

import hashlib
import json
import os
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

from cognee.eval_framework.locomo import answer, dates, run_locomo_eval
from cognee.eval_framework.locomo.metrics import llm_judge


def write_run_config(run_dir: Path) -> None:
    manifests = list(run_dir.glob("run_manifest_*.json"))
    if len(manifests) != 1:
        raise ValueError(f"Expected one driver manifest in {run_dir}, found {len(manifests)}")
    manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
    files = {
        "dataset": run_locomo_eval.DEFAULT_DATA_PATH,
        "retrieval_config": Path(manifest["config_json_path"]),
        "gold_exclusions": Path(manifest["scope"]["gold_exclusions"]),
        "answer_prompt": answer.QA_PROMPT_PATH,
        "judge_prompt": llm_judge._PROMPT_PATH,
    }
    for option in ("extraction_prompt", "summary_prompt"):
        if manifest[option]:
            files[option] = Path(manifest[option])
    if manifest["resolve_dates"]:
        files["date_prompt"] = dates.PROMPT_PATH

    # The dataset can be absent if its download failed. Keep the failed run's
    # configuration useful without claiming a hash for data that was not read.
    hashes = {}
    for name, path in files.items():
        try:
            hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        except FileNotFoundError:
            if name != "dataset":
                raise
            hashes[name] = None
    config = {
        **manifest,
        "dataset_sha256": hashes["dataset"],
        "sha256": hashes,
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "ci": {
            key: os.environ[key]
            for key in (
                "GITHUB_REPOSITORY",
                "GITHUB_REF",
                "GITHUB_RUN_ID",
                "GITHUB_RUN_ATTEMPT",
                "CONFIGURATION",
                "BENCHMARK_OUTCOME",
            )
        },
        "environment": {
            key: os.environ[key]
            for key in (
                "LLM_PROVIDER",
                "EMBEDDING_PROVIDER",
                "EMBEDDING_MODEL",
                "ENABLE_BACKEND_ACCESS_CONTROL",
                "CACHING",
                "AUTO_FEEDBACK",
            )
        },
        "stack": {
            "python": platform.python_version(),
            **{name: version(name) for name in ("cognee", "ladybug", "lancedb", "litellm")},
        },
    }
    (run_dir / "run_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    write_run_config(Path(sys.argv[1]))
