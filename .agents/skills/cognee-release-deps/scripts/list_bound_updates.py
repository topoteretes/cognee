"""Report newer releases outside the SDK's upper bounds without installing them."""

import subprocess
import sys
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version


def latest_versions(requirements: set[str], python: str, age: str) -> dict[str, Version]:
    """Probe direct requirements independently of their transitive dependencies."""
    result = subprocess.run(
        [
            "uv",
            "pip",
            "compile",
            "-",
            "--no-deps",
            "--no-header",
            "--no-annotate",
            "--resolution",
            "highest",
            # Some extras require a beta, e.g. OpenTelemetry logging. Keep others stable.
            "--prerelease",
            "explicit",
            "--exclude-newer",
            age,
            "--python-version",
            python,
        ],
        input="\n".join(sorted(requirements)) + "\n",
        text=True,
        check=True,
        stdout=subprocess.PIPE,
    )
    versions = {}
    for line in result.stdout.splitlines():
        name, version = line.split("==")
        versions[canonicalize_name(name)] = Version(version)
    return versions


def report_bounds(config: dict, pythons: list[str]) -> None:
    """List each affected scope, excluding inactive Python and platform markers."""
    project = config["project"]
    groups = {"core": project["dependencies"], **project["optional-dependencies"]}
    capped = []
    for group, requirements in groups.items():
        for req in map(Requirement, requirements):
            if any(spec.operator in {"<", "<=", "~="} for spec in req.specifier):
                capped.append((group, req))
            elif any(spec.operator in {"==", "==="} for spec in req.specifier):
                print(f"Review pin [{group}] {req}")

    age = config["tool"]["uv"]["exclude-newer"]
    for python in pythons:
        environment = {"python_version": python, "python_full_version": f"{python}.0"}
        active = [
            (group, req)
            for group, req in capped
            if not req.marker or req.marker.evaluate(environment)
        ]
        # Keep existing floors and exclusions in the probe. The project file stays untouched.
        probes = set()
        for _, req in active:
            limits = [str(s) for s in req.specifier if s.operator not in {"<", "<="}]
            probes.add(req.name + ",".join(limits).replace("~=", ">="))
        if not probes:
            continue
        versions = latest_versions(probes, python, age)
        for group, req in active:
            latest = versions[canonicalize_name(req.name)]
            if latest not in req.specifier:
                print(f"{python} [{group}] {req} -> {latest}")


if __name__ == "__main__":
    import tomllib

    if not sys.argv[1:]:
        raise SystemExit("Pass the supported Python minors, e.g. 3.10 3.11 3.12 3.13 3.14")
    report_bounds(tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8")), sys.argv[1:])
