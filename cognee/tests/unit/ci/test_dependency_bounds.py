"""Exercise the release skill's candidate report without contacting an index."""

import runpy
import subprocess
from pathlib import Path
from unittest.mock import patch

from packaging.requirements import Requirement

SCRIPT = (
    Path(__file__).resolve().parents[4]
    / ".agents/skills/cognee-release-deps/scripts/list_bound_updates.py"
)
report_bounds = runpy.run_path(str(SCRIPT))["report_bounds"]


def test_reports_blocked_releases_per_extra_and_python(capsys):
    config = {
        "project": {
            "dependencies": [
                "sample_pkg>=1,!=2.0,<3",
                "pinned==2.0",
                "uncapped>=4",
                "legacy<=1.5 ; python_version < '3.11'",
            ],
            "optional-dependencies": {"tools": ["sample-pkg[tools]~=1.5"]},
        },
        "tool": {"uv": {"exclude-newer": "2 days"}},
    }
    with patch("subprocess.run") as compile_versions:
        compile_versions.side_effect = [
            subprocess.CompletedProcess([], 0, "legacy==1.6\nsample-pkg==2.1\n"),
            subprocess.CompletedProcess([], 0, "sample-pkg==3.0\n"),
        ]
        report_bounds(config, ["3.10", "3.14"])

    older, newer = compile_versions.call_args_list
    for call, python in [(older, "3.10"), (newer, "3.14")]:
        command = call.args[0]
        assert command[command.index("--python-version") + 1] == python
        assert command[command.index("--exclude-newer") + 1] == "2 days"
        assert command[command.index("--prerelease") + 1] == "explicit"
        assert call.kwargs["check"]
        probes = set(map(Requirement, call.kwargs["input"].splitlines()))
        expected = {Requirement("sample-pkg>=1,!=2.0"), Requirement("sample-pkg>=1.5")}
        if python == "3.10":
            expected.add(Requirement("legacy"))
        assert probes == expected

    report = capsys.readouterr().out
    assert "Review pin [core] pinned==2.0" in report
    assert "3.10 [core] legacy" in report
    assert "3.10 [core] sample_pkg" not in report
    assert "3.14 [core] sample_pkg" in report
    assert report.count("[tools] sample-pkg[tools]") == 2


def test_explicit_beta_floor_can_be_probed_alongside_stable_dependencies(capsys):
    config = {
        "project": {
            "dependencies": ["stable<2"],
            "optional-dependencies": {
                "tracing": ["opentelemetry-instrumentation-logging>=0.67b2,<1"]
            },
        },
        "tool": {"uv": {"exclude-newer": "2 days"}},
    }
    with patch("subprocess.run") as compile_versions:
        compile_versions.return_value = subprocess.CompletedProcess(
            [], 0, "opentelemetry-instrumentation-logging==0.67b2\nstable==2.1\n"
        )
        report_bounds(config, ["3.10"])

    command = compile_versions.call_args.args[0]
    assert command[command.index("--prerelease") + 1] == "explicit"
    assert (
        "opentelemetry-instrumentation-logging>=0.67b2"
        in compile_versions.call_args.kwargs["input"]
    )
    assert capsys.readouterr().out.strip() == "3.10 [core] stable<2 -> 2.1"
