"""Advanced PDF loader: layout-aware PDF extraction with docling's model pipeline."""

from typing import Any

from cognee.infrastructure.loaders.external.docling_loader import DoclingLoader
from cognee.infrastructure.loaders.LoaderInterface import LoaderResult


class AdvancedPdfLoader(DoclingLoader):
    """
    PDF loader that keeps reading order and tables, using docling's layout and table models.

    Needs the full docling install (``pip install 'cognee[docling-full]'``). With the slim
    profile of ``cognee[docs]`` / ``cognee[docling]``, or without docling, ``load`` raises
    ImportError. PDFs go to ``pypdf_loader`` by default, so select this loader with
    ``preferred_loaders={"advanced_pdf_loader": {}}``.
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
        return bool(
            extension in self.supported_extensions and mime_type in self.supported_mime_types
        )

    async def load(self, file_path: str, **kwargs: Any) -> "str | LoaderResult":
        try:
            return await super().load(file_path, **kwargs)
        except ImportError as error:
            raise ImportError(
                "advanced_pdf_loader reads PDFs with docling's layout and table models. "
                "Install them with: pip install 'cognee[docling-full]'"
            ) from error
