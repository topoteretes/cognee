"""FR-0025 item 12: schema discovery must not blow up memory on a long document.

The label-bank probe runs one unbatched GLiNER ``extract`` over a document sketch, and its
memory grows roughly with the square of the sketch length. With the old 3000-word cap a
document of about 1500+ words took a 12 GiB Docker VM down. This test runs the real model on a
worst-case document and bounds the memory the probe adds.

Opt-in: it loads the real GLiNER model (about 750 MB download, 1.6 GiB resident), so it only
runs with ``COGNEE_GLINER_MEMORY_TEST=1`` and an importable ``gliner2``. The team image has no
pytest; there, run the same check with
``python -m cognee.tasks.graph.gliner_demo.memory_check`` (see the FR-0025 runbook).
"""

from __future__ import annotations

import os

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("COGNEE_GLINER_MEMORY_TEST") != "1",
    reason="Loads the real GLiNER model; set COGNEE_GLINER_MEMORY_TEST=1 to run.",
)

# Growth allowed above the loaded-model baseline while probing a worst-case sketch. Measured
# at 500 words: +0.8 GiB; at 1200 words: more than +3 GiB. 2 GiB leaves headroom for the cap
# and fails clearly if the cap is raised back toward the model's 4096-token window.
MAX_PROBE_GROWTH_GIB = 2.0


def test_schema_discovery_memory_is_bounded_on_a_long_document():
    pytest.importorskip("gliner2")
    from cognee.tasks.graph.gliner_demo import memory_check
    from cognee.tasks.graph.gliner_demo.extractor import load_extractor
    from cognee.tasks.graph.gliner_demo.schema import MAX_SKETCH_WORDS

    extractor = load_extractor()
    result = memory_check.probe_document(
        extractor, memory_check.synthetic_worst_case_document(), "worst-case"
    )

    assert result.sketch_words <= MAX_SKETCH_WORDS
    assert result.growth_gib < MAX_PROBE_GROWTH_GIB, (
        f"schema discovery grew RSS by {result.growth_gib:.2f} GiB "
        f"(limit {MAX_PROBE_GROWTH_GIB} GiB)"
    )
