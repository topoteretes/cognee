import os
from typing import Any

from cognee.infrastructure.files.storage import get_file_storage, get_storage_config
from cognee.infrastructure.files.utils.decode_text_sample import bom_encoding
from cognee.infrastructure.files.utils.get_file_metadata import get_file_metadata
from cognee.infrastructure.loaders.exceptions import UnreadableFileContentError
from cognee.infrastructure.loaders.LoaderInterface import LoaderInterface, LoaderResult
from cognee.infrastructure.loaders.store_derived_text import store_derived_text


def _read_utf32_le_or_utf16_le_text(file_path: str) -> str:
    """Read the ambiguous ``ff fe 00 00`` prefix as UTF-32 LE or UTF-16 LE.

    The prefix is both a UTF-32 LE BOM and a UTF-16 LE BOM followed by a first
    U+0000 code unit. UTF-32 keeps precedence when both strict decodings are
    valid; when it rejects the bytes, UTF-16 is the only other reading of that
    prefix and decides whether the file is text.
    """
    try:
        with open(file_path, encoding="utf-32-le") as f:
            return f.read().removeprefix("\ufeff")
    except UnicodeDecodeError as utf32_error:
        try:
            with open(file_path, encoding="utf-16-le") as f:
                return f.read().removeprefix("\ufeff")
        except UnicodeDecodeError:
            raise utf32_error


class TextLoader(LoaderInterface):
    """
    Core text file loader that handles basic text file formats.

    This loader is always available and serves as the fallback for
    text-based files when no specialized loader is available.
    """

    loader_name = "text_loader"

    @property
    def supported_extensions(self) -> list[str]:
        """Supported text file extensions."""
        return ["txt", "md", "json", "xml", "yaml", "yml", "log"]

    @property
    def supported_mime_types(self) -> list[str]:
        """Supported MIME types for text content."""
        return [
            "text/plain",
            "text/markdown",
            "application/json",
            "text/xml",
            "application/xml",
            "text/yaml",
            "application/yaml",
        ]

    def can_handle(self, extension: str, mime_type: str) -> bool:
        """
        Check if this loader can handle the given file.

        Args:
            extension: File extension
            mime_type: Optional MIME type

        Returns:
            True if file can be handled, False otherwise
        """
        return bool(
            extension in self.supported_extensions and mime_type in self.supported_mime_types
        )

    async def load(
        self, file_path: str, encoding: str | None = None, **kwargs: Any
    ) -> "str | LoaderResult":
        """
        Load and process the text file.

        Args:
            file_path: Path to the file to load
            encoding: Text encoding to use. When omitted, a file starting with a
                UTF-16 or UTF-32 byte-order mark is read in the encoding the mark
                names, without the mark; any other file is read as UTF-8.
            **kwargs: Additional configuration (unused)

        Returns:
            LoaderResult containing the file content and metadata

        Raises:
            FileNotFoundError: If file doesn't exist
            UnreadableFileContentError: If the bytes are not text in this encoding
            OSError: If file cannot be read
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        with open(file_path, "rb") as f:
            file_metadata = await get_file_metadata(f)
            f.seek(0)
            bom_codec = bom_encoding(f.read(4)) if encoding is None else None
        # Backward compatibility: a UTF-8 BOM keeps the plain UTF-8 read, so the text still
        # starts with U+FEFF as before BOM support. Stripping it would change the first
        # chunk's content-hashed id for files that were already ingested.
        if bom_codec == "utf-8":
            bom_codec = None
        # Name ingested file of current loader based on original file content hash
        storage_file_name = "text_" + file_metadata["content_hash"] + ".txt"

        if encoding is None:
            encoding = bom_codec or "utf-8"
        try:
            if bom_codec == "utf-32-le":
                content = _read_utf32_le_or_utf16_le_text(file_path)
            else:
                with open(file_path, encoding=encoding) as f:
                    content = f.read()
                if bom_codec:
                    content = content.removeprefix("\ufeff")
        except UnicodeDecodeError as error:
            # This loader is the content-detection fallback, so a binary file
            # whose bytes the sniffer reads as text/plain (a .dmg, an archive)
            # lands here. Refuse it by media type instead of letting the
            # decode error escape as an untyped 500.
            raise UnreadableFileContentError(
                f"'{os.path.basename(file_path)}' cannot be read as text: decoding it as "
                f"{encoding} failed ({error.reason} at byte {error.start}). Its content was "
                "detected as plain text, but the bytes are binary, so no cognee loader can "
                f"read this file. Supported text extensions: {', '.join(self.supported_extensions)}; "
                "PDFs and office documents need their own loader (the `docling` extra)."
            ) from error

        if not kwargs.get("persist", True):
            return content

        storage_config = get_storage_config()
        data_root_directory = storage_config["data_root_directory"]
        storage = get_file_storage(data_root_directory)

        return await store_derived_text(storage, storage_file_name, content)
