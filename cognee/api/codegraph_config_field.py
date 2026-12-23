"""The ``codegraph_config`` request field of the add, cognify and remember routes."""

import json

from fastapi import HTTPException

from cognee.tasks.code_graph.config import CodeGraphConfig, validate_codegraph_config

CODEGRAPH_CONFIG_DESCRIPTION = (
    "Options for code repositories, as a JSON object: 'include_documents' (default true; "
    "false indexes the code graph only, leaving the README and docs out), "
    "'treat_as_repository' (every raw_data entry is a repository path or git URL, cloned "
    "or used in place without detection), 'repo_credentials' (a token for cloning private "
    "repository URLs), 'branch' (the branch to clone for repository URLs instead of the "
    "remote's default; not for local paths), 'index_vectors' (also embed the code facts), "
    "'distillation_mode' ('coding' writes first lessons from the repository's Markdown files, "
    "'default' does not; omitted follows the server's DISTILLATION_MODE) and 'batch_size'."
)


def checked_codegraph_config(value: dict | None) -> CodeGraphConfig:
    """The config as validated by ``validate_codegraph_config``; an invalid one is a 400."""
    try:
        return validate_codegraph_config(value)
    except (TypeError, ValueError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


def parse_codegraph_config(value: str | None) -> CodeGraphConfig:
    """The ``codegraph_config`` form field, a JSON object, as a validated config.

    An untouched field arrives as ``None`` or ``""`` (Swagger UI submits every
    rendered field) and means no options. Anything that is not a JSON object, an
    unknown key or a mistyped value is a 400.
    """
    if not value or not value.strip():
        return {}
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as error:
        raise HTTPException(
            status_code=400, detail=f"codegraph_config is not valid JSON: {error}"
        ) from error
    return checked_codegraph_config(parsed)
