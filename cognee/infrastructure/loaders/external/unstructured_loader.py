import asyncio
import importlib.util
from typing import Any

from cognee.infrastructure.files.storage import get_file_storage, get_storage_config
from cognee.infrastructure.files.utils.get_file_metadata import get_file_metadata_sync
from cognee.infrastructure.loaders.LoaderInterface import LoaderInterface, LoaderResult
from cognee.infrastructure.loaders.store_derived_text import store_derived_text
from cognee.shared.logging_utils import get_logger

# Only check that unstructured is installed here; the actual import happens in
# load(). Importing unstructured probes libmagic through python-magic, which can
# hang on Windows when a broken libmagic DLL is on PATH, and that must never be
# part of `import cognee`.
if importlib.util.find_spec("unstructured") is None:
    raise ImportError(
        "unstructured is required for document processing. Install with: pip install unstructured"
    )

logger = get_logger(__name__)


class UnstructuredLoader(LoaderInterface):
    """
    Document loader using the unstructured library.

    Handles various document formats including docx, pptx, xlsx, odt, etc.
    Uses the unstructured library's auto-partition functionality.
    """

    loader_name = "unstructured_loader"

    @property
    def supported_extensions(self) -> list[str]:
        return [
            "docx",
            "doc",
            "odt",  # Word documents
            "xlsx",
            "xls",
            "ods",  # Spreadsheets
            "pptx",
            "ppt",
            "odp",  # Presentations
            "rtf",
            "html",
            "htm",  # Rich text and HTML
            "eml",
            "msg",  # Email formats
            "epub",  # eBooks
        ]

    @property
    def supported_mime_types(self) -> list[str]:
        return [
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",  # docx
            "application/msword",  # doc
            "application/vnd.oasis.opendocument.text",  # odt
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",  # xlsx
            "application/vnd.ms-excel",  # xls
            "application/vnd.oasis.opendocument.spreadsheet",  # ods
            "application/vnd.openxmlformats-officedocument.presentationml.presentation",  # pptx
            "application/vnd.ms-powerpoint",  # ppt
            "application/vnd.oasis.opendocument.presentation",  # odp
            "application/rtf",  # rtf
            "text/html",  # html
            "message/rfc822",  # eml
            "application/epub+zip",  # epub
        ]

    def can_handle(self, extension: str, mime_type: str) -> bool:
        """Check if file can be handled by this loader."""
        # Check file extension
        return bool(
            extension in self.supported_extensions and mime_type in self.supported_mime_types
        )

    def _parse(self, file_path: str, strategy: str, kwargs: dict[str, Any]) -> tuple[str, str]:
        from unstructured.partition.auto import partition  # ty:ignore[unresolved-import]

        logger.info(f"Processing document: {file_path}")

        with open(file_path, "rb") as f:
            file_metadata = get_file_metadata_sync(f)
        # Name ingested file of current loader based on original file content hash
        storage_file_name = "text_" + file_metadata["content_hash"] + ".txt"

        # Set partitioning parameters
        partition_kwargs = {"filename": file_path, "strategy": strategy, **kwargs}

        # Use partition to extract elements
        elements = partition(**partition_kwargs)

        # Process elements into text content
        text_parts = []

        for element in elements:
            element_text = str(element).strip()
            if element_text:
                text_parts.append(element_text)

        # Combine all text content
        return storage_file_name, "\n\n".join(text_parts)

    async def load(
        self, file_path: str, strategy: str = "auto", **kwargs: Any
    ) -> "str | LoaderResult":
        """
        Load document using unstructured library.

        Args:
            file_path: Path to the document file
            strategy: Partitioning strategy ("auto", "fast", "hi_res", "ocr_only")
            **kwargs: Additional arguments passed to unstructured partition

        Returns:
            LoaderResult with extracted text content and metadata

        Raises:
            ImportError: If unstructured is not installed
            Exception: If document processing fails
        """
        persist = kwargs.pop("persist", True)
        try:
            storage_file_name, full_content = await asyncio.to_thread(
                self._parse, file_path, strategy, kwargs
            )

            if not persist:
                return full_content

            storage_config = get_storage_config()
            data_root_directory = storage_config["data_root_directory"]
            storage = get_file_storage(data_root_directory)

            return await store_derived_text(storage, storage_file_name, full_content)

        except Exception as e:
            logger.error(f"Failed to process document {file_path}: {e}")
            raise RuntimeError(f"Document processing failed: {e}") from e
