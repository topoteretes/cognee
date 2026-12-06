"""Advanced PDF loader leveraging unstructured for layout-aware extraction."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

from cognee.infrastructure.files.storage import get_file_storage, get_storage_config
from cognee.infrastructure.files.utils.get_file_metadata import get_file_metadata_sync
from cognee.infrastructure.loaders.external.pypdf_loader import PyPdfLoader
from cognee.infrastructure.loaders.LoaderInterface import LoaderInterface, LoaderResult
from cognee.infrastructure.loaders.store_derived_text import store_derived_text
from cognee.shared.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass
class _PageBuffer:
    page_num: int | None
    segments: list[str]


class AdvancedPdfLoader(LoaderInterface):
    """
    PDF loader using unstructured library.

    Extracts text content, images, tables from PDF files page by page, providing
    structured page information and handling PDF-specific errors.
    """

    loader_name = "advanced_pdf_loader"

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

    def _parse(self, file_path: str, strategy: str, kwargs: dict[str, Any]) -> tuple[str, list[str]]:
        logger.info(f"Processing PDF: {file_path}")

        with open(file_path, "rb") as f:
            file_metadata = get_file_metadata_sync(f)

        # Name ingested file of current loader based on original file content hash
        storage_file_name = "text_" + file_metadata["content_hash"] + ".txt"

        # Set partitioning parameters
        partition_kwargs: dict[str, Any] = {
            "filename": file_path,
            "strategy": strategy,
            "infer_table_structure": True,
            "include_page_breaks": False,
            "include_metadata": True,
            **kwargs,
        }
        # Use partition to extract elements
        from unstructured.partition.pdf import partition_pdf  # ty:ignore[unresolved-import]

        elements = partition_pdf(**partition_kwargs)

        # Process elements into text content
        return storage_file_name, self._format_elements_by_page(elements)

    async def load(
        self, file_path: str, strategy: str = "auto", **kwargs: Any
    ) -> str | LoaderResult:
        """Load PDF file using unstructured library. If Exception occurs, fallback to PyPDFLoader.

        Args:
            file_path: Path to the document file
            strategy: Partitioning strategy ("auto", "fast", "hi_res", "ocr_only")
            **kwargs: Additional arguments passed to unstructured partition

        Returns:
            LoaderResult with extracted text content and metadata

        """
        persist = kwargs.pop("persist", True)
        try:
            storage_file_name, page_contents = await asyncio.to_thread(
                self._parse, file_path, strategy, kwargs
            )

            # Check if there is any content
            if not page_contents:
                logger.warning(
                    "AdvancedPdfLoader returned no content. Falling back to PyPDF loader."
                )
                return await self._fallback(file_path, persist=persist, **kwargs)

            # Combine all page outputs
            full_content = "\n".join(page_contents)

            if not persist:
                return full_content

            # Store the content
            storage_config = get_storage_config()
            data_root_directory = storage_config["data_root_directory"]
            storage = get_file_storage(data_root_directory)

            return await store_derived_text(storage, storage_file_name, full_content)

        except Exception as exc:
            logger.warning("Failed to process PDF with AdvancedPdfLoader: %s", exc, exc_info=True)
            return await self._fallback(file_path, persist=persist, **kwargs)

    async def _fallback(self, file_path: str, **kwargs: Any) -> str | LoaderResult:
        logger.info("Falling back to PyPDF loader for %s", file_path)
        fallback_loader = PyPdfLoader()
        return await fallback_loader.load(file_path, **kwargs)

    def _format_elements_by_page(self, elements: list[Any]) -> list[str]:
        """Format elements by page."""
        page_buffers: list[_PageBuffer] = []
        current_buffer = _PageBuffer(page_num=None, segments=[])

        for element in elements:
            element_dict = self._safe_to_dict(element)
            metadata = element_dict.get("metadata", {})
            page_num = metadata.get("page_number")

            if current_buffer.page_num != page_num:
                if current_buffer.segments:
                    page_buffers.append(current_buffer)
                current_buffer = _PageBuffer(page_num=page_num, segments=[])

            formatted = self._format_element(element_dict)

            if formatted:
                current_buffer.segments.append(formatted)

        if current_buffer.segments:
            page_buffers.append(current_buffer)

        page_contents: list[str] = []
        for buffer in page_buffers:
            header = f"Page {buffer.page_num}:\n" if buffer.page_num is not None else "Page:"
            content = header + "\n\n".join(buffer.segments) + "\n"
            page_contents.append(str(content))
        return page_contents

    def _format_element(
        self,
        element: dict[str, Any],
    ) -> str:
        """Format element."""
        element_type = element["type"]
        text = self._clean_text(element.get("text", ""))
        metadata = element.get("metadata", {})

        if element_type.lower() == "table":
            return self._format_table_element(element) or text

        if element_type.lower() == "image":
            description = text or self._format_image_element(metadata)
            return description

        # Ignore header and footer
        if element_type.lower() in ["header", "footer"]:
            pass

        return text

    def _format_table_element(self, element: dict[str, Any]) -> str:
        """Format table element."""
        metadata = element.get("metadata", {})
        text = self._clean_text(element.get("text", ""))
        table_html = metadata.get("text_as_html")

        if table_html:
            return table_html.strip()

        return text

    def _format_image_element(self, metadata: dict[str, Any]) -> str:
        """Format image."""
        placeholder = "[Image omitted]"
        image_text = placeholder
        coordinates = metadata.get("coordinates", {})
        points = coordinates.get("points") if isinstance(coordinates, dict) else None
        if points and isinstance(points, tuple) and len(points) == 4:
            leftup = points[0]
            rightdown = points[3]
            if (
                isinstance(leftup, tuple)
                and isinstance(rightdown, tuple)
                and len(leftup) == 2
                and len(rightdown) == 2
            ):
                image_text = f"{placeholder} (bbox=({leftup[0]}, {leftup[1]}, {rightdown[0]}, {rightdown[1]}))"

            layout_width = coordinates.get("layout_width")
            layout_height = coordinates.get("layout_height")
            system = coordinates.get("system")
            if layout_width and layout_height and system:
                image_text = (
                    image_text
                    + f", system={system}, layout_width={layout_width}, layout_height={layout_height}))"
                )

        return image_text

    def _safe_to_dict(self, element: Any) -> dict[str, Any]:
        """Safe to dict."""
        try:
            if hasattr(element, "to_dict"):
                return element.to_dict()
        except Exception:
            logger.debug("Ignoring exception in AdvancedPdfLoader._safe_to_dict", exc_info=True)
        fallback_type = getattr(element, "category", None)
        if not fallback_type:
            fallback_type = getattr(element, "__class__", type("", (), {})).__name__

        return {
            "type": fallback_type,
            "text": getattr(element, "text", ""),
            "metadata": getattr(element, "metadata", {}),
        }

    def _clean_text(self, value: Any) -> str:
        if value is None:
            return ""
        return str(value).replace("\xa0", " ").strip()
