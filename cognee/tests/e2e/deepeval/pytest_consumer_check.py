"""Run downstream pytest with DeepEval's default plugin startup.

Leave DEEPEVAL_TELEMETRY_OPT_OUT unset here. It bypassed the Sentry initialization
that broke unrelated test sessions. This test runs no evaluations.
"""

import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

CONSUMER_TEST = """\
import cognee


def test_cognee_import(pytestconfig):
    assert pytestconfig.inipath is None
    assert pytestconfig.pluginmanager.hasplugin("deepeval"), "DeepEval did not auto-load"
    assert callable(cognee.cognify)
"""


if __name__ == "__main__":
    # A fresh directory excludes the repo's conftest.py and -p no:deepeval.
    # Isolated mode also keeps the checkout off the consumer's Python path.
    with TemporaryDirectory() as project:
        Path(project, "test_consumer.py").write_text(CONSUMER_TEST, encoding="utf-8")
        subprocess.run(
            [sys.executable, "-I", "-m", "pytest", "-q", "test_consumer.py"],
            cwd=project,
            check=True,
        )
