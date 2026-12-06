import asyncio
from typing import Any

from cognee.infrastructure.files.storage import get_file_storage, get_storage_config
from cognee.infrastructure.files.utils.get_file_metadata import get_file_metadata_sync
from cognee.infrastructure.loaders.LoaderInterface import LoaderInterface, LoaderResult
from cognee.infrastructure.loaders.store_derived_text import store_derived_text
from cognee.shared.logging_utils import get_logger

logger = get_logger(__name__)


class PyPdfLoader(LoaderInterface):
    """
    PDF loader using pypdf library.

    Extracts text content from PDF files page by page, providing
    structured page information and handling PDF-specific errors.
    """

    loader_name = "pypdf_loader"

    @property
    def supported_extensions(self) -> list[str]:
        return ["pdf"]

    @property
    def supported_mime_types(self) -> list[str]:
        return ["application/pdf"]

    def can_handle(self, extension: str, mime_type: str) -> bool:
        """Check if file can be handled by this loader."""
        # Check file extension
        return bool(
            extension in self.supported_extensions and mime_type in self.supported_mime_types
        )

    def _parse(self, file_path: str, strict: bool, pdf_reader_cls: Any) -> tuple[str, str]:
        with open(file_path, "rb") as file:
            file_metadata = get_file_metadata_sync(file)
            # Name ingested file of current loader based on original file content hash
            storage_file_name = "text_" + file_metadata["content_hash"] + ".txt"

            logger.info(f"Reading PDF: {file_path}")
            reader = pdf_reader_cls(file, strict=strict)

            content_parts = []

            for page_num, page in enumerate(reader.pages, 1):
                try:
                    page_text = page.extract_text()
                    if page_text.strip():  # Only add non-empty pages
                        content_parts.append(f"Page {page_num}:\n{page_text}\n")
                except Exception as e:
                    logger.warning(
                        f"Failed to extract text from page {page_num}: {e}", exc_info=True
                    )
                    continue

            return storage_file_name, "\n".join(content_parts)

    async def load(
        self, file_path: str, strict: bool = False, **kwargs: Any
    ) -> "str | LoaderResult":
        """
        Load PDF file and extract text content.

        Args:
            file_path: Path to the PDF file
            strict: Whether to use strict mode for PDF reading
            **kwargs: Additional arguments

        Returns:
            LoaderResult with extracted text content and metadata

        Raises:
            ImportError: If pypdf is not installed
            Exception: If PDF processing fails
        """
        try:
            from pypdf import PdfReader
        except ImportError as e:
            raise ImportError(
                "pypdf is required for PDF processing. Install with: pip install pypdf"
            ) from e

        try:
            storage_file_name, full_content = await asyncio.to_thread(
                self._parse, file_path, strict, PdfReader
            )

            if not kwargs.get("persist", True):
                return full_content

            storage_config = get_storage_config()
            data_root_directory = storage_config["data_root_directory"]
            storage = get_file_storage(data_root_directory)

            return await store_derived_text(storage, storage_file_name, full_content)

        except Exception as e:
            logger.error(f"Failed to process PDF {file_path}: {e}")
            raise RuntimeError(f"PDF processing failed: {e}") from e
