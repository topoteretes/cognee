"""Keep the open metadata dictionaries accepted by graph and session models."""

import pytest

from cognee.infrastructure.session.session_embeddings import SessionQAVector
from cognee.shared.CodeGraphEntities import (
    ClassDefinition,
    CodeFile,
    CodePart,
    FunctionDefinition,
    SourceCodeChunk,
)


@pytest.mark.parametrize(
    ("model", "fields"),
    [
        (
            FunctionDefinition,
            {
                "name": "f",
                "start_point": (0, 0),
                "end_point": (1, 0),
                "source_code": "def f(): pass",
            },
        ),
        (
            ClassDefinition,
            {
                "name": "C",
                "start_point": (0, 0),
                "end_point": (1, 0),
                "source_code": "class C: pass",
            },
        ),
        (CodeFile, {"name": "example.py", "file_path": "example.py"}),
        (CodePart, {"file_path": "example.py"}),
        (SourceCodeChunk, {"source_code": "pass"}),
        (SessionQAVector, {"text": "example turn"}),
    ],
    ids=["function", "class", "file", "part", "chunk", "session"],
)
@pytest.mark.parametrize(
    "metadata",
    [
        {"index_fields": [], "custom": {"owner": "example"}},
        {"custom": {"owner": "example"}},
    ],
    ids=["with_index_fields", "without_index_fields"],
)
def test_model_metadata_preserves_custom_keys(model, fields, metadata):
    instance = model(**fields, metadata=metadata)

    assert instance.metadata == metadata
    assert instance.model_dump()["metadata"] == metadata
