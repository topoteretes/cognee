from __future__ import annotations

import os
from pathlib import Path
from typing import Any, BinaryIO
from urllib.parse import urlparse
from urllib.request import url2pathname

from pydantic_settings import BaseSettings, SettingsConfigDict

from cognee.infrastructure.files.utils.local_path_safety import (
    is_path_shaped_ingest_input,
    is_strict_ingest_paths_enabled,
    resolve_caller_ingest_path,
    resolve_local_path,
)
from cognee.modules.ingestion import StoredFile, save_data_to_file_detailed
from cognee.modules.ingestion.exceptions import IngestionError
from cognee.shared.logging_utils import get_logger
from cognee.tasks.ingestion.data_item import DataItem
from cognee.tasks.ingestion.strict_ingest_preflight import enforce_upload_filename_policy
from cognee.tasks.web_scraper.ssrf_protection import validate_outbound_url
from cognee.tasks.web_scraper.utils import fetch_page_content

logger = get_logger()


class SaveDataSettings(BaseSettings):
    accept_local_file_path: bool = True

    model_config = SettingsConfigDict(extra="allow")


settings = SaveDataSettings()


def _strict_ingest_refusal(message: str, error: Exception | None = None) -> IngestionError:
    refusal = IngestionError(message=message, status_code=400)
    if error is not None:
        refusal.__cause__ = error
    return refusal


def _resolve_local_file_uri(
    data_item: str | Path, *, must_exist: bool = True, strict: bool = False
) -> str | None:
    strict_ingest = strict or is_strict_ingest_paths_enabled()

    if strict_ingest and is_path_shaped_ingest_input(data_item):
        try:
            local_path = resolve_caller_ingest_path(data_item, must_exist=must_exist)
        except FileNotFoundError as error:
            if must_exist or isinstance(data_item, str) and data_item.startswith("file://"):
                raise _strict_ingest_refusal(
                    "Local file does not exist or is not an allowed ingest file.", error
                ) from error
            return None
        except ValueError as error:
            raise _strict_ingest_refusal(
                "Local file path is outside allowed ingest roots.", error
            ) from error
        if local_path is not None:
            return local_path.as_uri() if local_path.is_file() else None

    try:
        local_path = resolve_local_path(data_item, must_exist=must_exist)
    except FileNotFoundError:
        return None
    except OSError:
        logger.debug("Data item could not be evaluated as a local file path.")
        return None
    except ValueError as error:
        if strict:
            raise IngestionError(message="Local file path is outside allowed roots.") from error
        # A path-looking string outside the allowed roots is never read as a file;
        # non-strict callers fall through to plain-text ingestion instead.
        return None

    return local_path.as_uri() if local_path.is_file() else None


async def save_data_item_to_storage_detailed(
    data_item: BinaryIO | str | Any,
) -> StoredFile:
    """Put ``data_item`` in cognee storage and describe what landed there.

    ``StoredFile.metadata`` is populated for every item whose bytes passed
    through this process (uploads, fetched pages, raw text) — it is computed
    while they are in hand, so ingestion never has to read the object back to
    hash it. Items that are already addressable storage (an ``s3://`` URL, a
    local path) are handed through untouched and carry no metadata.
    """
    if "llama_index" in str(type(data_item)):
        # Dynamic import is used because the llama_index module is optional.
        from .transform_data import get_data_from_llama_index

        return StoredFile(file_path=await get_data_from_llama_index(data_item))

    if "docling" in str(type(data_item)):
        from docling_core.types import DoclingDocument

        if isinstance(data_item, DoclingDocument):
            data_item = data_item.export_to_text()

    # data is a file object coming from upload.
    if hasattr(data_item, "file"):
        # Strict mode: no byte of an upload whose name a deny rule matches is stored.
        enforce_upload_filename_policy(data_item.filename)
        return await save_data_to_file_detailed(data_item.file, filename=data_item.filename)

    if isinstance(data_item, str):
        parsed_url = urlparse(data_item)

        # data is s3 file path
        if parsed_url.scheme == "s3":
            return StoredFile(file_path=data_item)
        elif parsed_url.scheme == "http" or parsed_url.scheme == "https":
            # Guard against SSRF: reject disabled outbound HTTP, non-http(s) schemes,
            # and hosts that resolve to internal/reserved addresses before fetching.
            await validate_outbound_url(data_item)
            urls_to_page_contents = await fetch_page_content(data_item)
            return await save_data_to_file_detailed(
                urls_to_page_contents[data_item], file_extension="html"
            )
        # data is local file path
        elif parsed_url.scheme == "file":
            if settings.accept_local_file_path:
                local_uri = _resolve_local_file_uri(
                    url2pathname(parsed_url.path), must_exist=True, strict=True
                )
                if local_uri:
                    return StoredFile(file_path=local_uri)
                raise IngestionError(
                    message="Local file does not exist or is not a file.",
                    status_code=400 if is_strict_ingest_paths_enabled() else 415,
                )
            raise IngestionError(message="Local files are not accepted.")

        # data is an absolute file path that points at an existing file
        elif is_path_shaped_ingest_input(data_item):
            local_uri = _resolve_local_file_uri(data_item)
            if local_uri:
                if settings.accept_local_file_path:
                    return StoredFile(file_path=local_uri)
                raise IngestionError(message="Local files are not accepted.")
            if is_strict_ingest_paths_enabled():
                raise IngestionError(
                    message="Path-shaped input is outside allowed ingest roots or not an allowed file.",
                    status_code=400,
                )
        # Data is a relative file path
        local_uri = _resolve_local_file_uri(data_item)
        if local_uri:
            if settings.accept_local_file_path:
                return StoredFile(file_path=local_uri)
            raise IngestionError(message="Local files are not accepted.")

        # data is text, save it to data storage and return the file path
        return await save_data_to_file_detailed(data_item)

    if isinstance(data_item, DataItem):
        # If instance is DataItem use the underlying data
        return await save_data_item_to_storage_detailed(data_item.data)

    # data is not a supported type
    raise IngestionError(message=f"Data type not supported: {type(data_item)}")


async def save_data_item_to_storage(data_item: BinaryIO | str | Any) -> str:
    """Put ``data_item`` in cognee storage and return its path.

    Thin wrapper over :func:`save_data_item_to_storage_detailed` for callers
    that do not need the metadata.
    """
    stored = await save_data_item_to_storage_detailed(data_item)

    return stored.file_path
