"""FR-0026 run-monitor gates."""

from scripts.benchmarks.fr0026_run_monitor import lance_version_gate_reason
from scripts.benchmarks.fr0026_select_sample import container_path


def test_lance_version_count_at_the_gate_is_allowed():
    assert lance_version_gate_reason(400, 400) is None


def test_lance_version_count_above_the_gate_is_broken():
    assert lance_version_gate_reason(401, 400) == "LanceDB versions 401 above 400"


def test_sample_manifest_file_uri_is_decoded_for_container_paths():
    assert container_path("file:///sources/3/folder/My%20Guide.md") == (
        "/sources/3/folder/My Guide.md"
    )
