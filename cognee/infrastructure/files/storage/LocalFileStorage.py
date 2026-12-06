import asyncio
import os
import shutil
import threading
import uuid
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import BinaryIO
from urllib.parse import urlparse

from .FileBufferedReader import FileBufferedReader
from .storage import Storage


def get_parsed_path(file_path: str) -> str:
    # Check if this is actually a URL (has a scheme like file://, http://, etc.)
    if "://" in file_path:
        parsed_url = urlparse(file_path)

        # Handle file:// URLs specially
        if parsed_url.scheme == "file":
            # Convert the path component to a proper file path
            if os.name == "nt":  # Windows
                parsed_path = parsed_url.path
                # Handle drive letter in netloc (from malformed file://D:/path URLs)
                if (
                    parsed_url.netloc
                    and len(parsed_url.netloc) == 2
                    and parsed_url.netloc[1] == ":"
                    and parsed_url.netloc[0].isalpha()
                ):
                    parsed_path = parsed_url.netloc + parsed_path
                elif parsed_url.netloc:
                    # True UNC path: file://server/share -> //server/share
                    parsed_path = f"//{parsed_url.netloc}{parsed_path}"
                # Remove leading slash from Windows paths like /C:/Users/...
                if parsed_path.startswith("/") and len(parsed_path) > 2 and parsed_path[2] == ":":
                    parsed_path = parsed_path[1:]
                elif parsed_path.startswith("///"):
                    # This is a UNC path like ///server/share, convert to //server/share
                    parsed_path = parsed_path[1:]
            else:  # Unix-like systems
                parsed_path = parsed_url.path
        else:
            # For non-file URLs, use the path as-is
            parsed_path = parsed_url.path
            if (
                os.name == "nt"
                and parsed_path.startswith("/")
                and len(parsed_path) > 1
                and parsed_path[2] == ":"
            ):
                parsed_path = parsed_path[1:]

        # Normalize path separators to ensure consistency
        return os.path.normpath(parsed_path)
    else:
        # This is a regular file path, not a URL - normalize separators
        return os.path.normpath(file_path)


# Bytes read from a source stream per write iteration — the peak RAM one
# store adds, independent of file size.
WRITE_CHUNK_SIZE = 4 * 1024 * 1024


class LocalFileStorage(Storage):
    """
    Manage local file storage operations such as storing, retrieving, and managing files on
    the filesystem.
    """

    def __init__(self, storage_path: str) -> None:
        self.storage_path = storage_path

    def _storage_root(self) -> str:
        # The local-file allowlist is enforced at user-input ingestion entry points
        # (resolve_data_directories / save_data_item_to_storage), not here:
        # LocalFileStorage is also used internally with trusted storage roots and to
        # open arbitrary user-referenced file:// paths, so applying the allowlist to
        # every storage root breaks those legitimate uses. Intra-root traversal is
        # still blocked by _resolve_storage_path below. realpath canonicalizes
        # symlinks without requiring the path to exist.
        return os.path.realpath(os.path.expanduser(get_parsed_path(self.storage_path)))

    def _resolve_storage_path(self, file_path: str | Path | None = "") -> Path:
        root_path = self._storage_root()
        if file_path is None or not str(file_path).strip():
            return Path(root_path)

        parsed_path = os.path.expanduser(get_parsed_path(str(file_path)))
        candidate = (
            parsed_path if os.path.isabs(parsed_path) else os.path.join(root_path, parsed_path)
        )
        # realpath follows symlinks, so a symlink inside the storage root cannot be
        # used to escape it. The realpath + startswith containment check is the idiom
        # static analyzers (CodeQL py/path-injection) recognize as a path sanitizer.
        full_file_path = os.path.realpath(candidate)

        if full_file_path == root_path:
            return Path(root_path)
        if not full_file_path.startswith(root_path.rstrip(os.sep) + os.sep):
            raise ValueError("File path is outside the configured storage root.")

        return Path(full_file_path)

    def _store_sync(
        self, full_file_path: Path, data: BinaryIO | str, overwrite: bool
    ) -> str:
        os.makedirs(full_file_path.parent, exist_ok=True)

        if overwrite or not full_file_path.exists():
            # Write-then-rename: an ``overwrite=True`` write to a key another
            # reader may hold open (content-addressed keys are shared by
            # design) must never be observable half-written, which an in-place
            # truncating open is. ``os.replace`` swaps atomically on the same
            # filesystem.
            temp_file_path = full_file_path.with_name(
                f".{full_file_path.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp"
            )
            try:
                if isinstance(data, str):
                    with open(temp_file_path, mode="w", encoding="utf-8", newline="\n") as file:
                        file.write(data)
                else:
                    with open(temp_file_path, mode="wb") as file:
                        if hasattr(data, "read"):
                            # Chunked copy — peak memory is one chunk, not the
                            # file (parity with S3FileStorage.store).
                            data.seek(0)
                            while chunk := data.read(WRITE_CHUNK_SIZE):
                                file.write(chunk)
                        else:
                            file.write(data)
                try:
                    os.replace(temp_file_path, full_file_path)
                except PermissionError:
                    # Windows: replacing a file another handle holds open needs
                    # DELETE sharing on that handle, which ordinary open()s do
                    # not grant. Fall back to the pre-atomic in-place write —
                    # non-atomic for that reader, but a succeeding store beats
                    # failing it (and matches the old behavior there). POSIX
                    # never takes this path.
                    with (
                        open(temp_file_path, mode="rb") as written,
                        open(full_file_path, mode="wb") as target,
                    ):
                        while chunk := written.read(WRITE_CHUNK_SIZE):
                            target.write(chunk)
            finally:
                try:
                    os.unlink(temp_file_path)
                except OSError:
                    pass

        return Path(full_file_path).as_uri()

    async def store(self, file_path: str, data: BinaryIO | str, overwrite: bool = False) -> str:
        """
        Store data into a specified file path. The data can be either a string or a binary
        stream.

        This method ensures that the storage directory exists before attempting to write the
        data. If the provided data is a stream, it reads from the stream and writes to the file;
        otherwise, it directly writes the provided data.

        Parameters:
        -----------

            - file_path (str): The relative path of the file where the data will be stored.
            - data (Union[BinaryIO, str]): The data to be stored, which can be a string or a
              binary stream.
            - overwrite (bool): If True, overwrite the existing file.
        """
        full_file_path = self._resolve_storage_path(file_path)
        return await asyncio.to_thread(self._store_sync, full_file_path, data, overwrite)

    def _open_sync(self, file_path: str, mode: str, *args, **kwargs) -> FileBufferedReader:
        parsed_storage_path = Path(self._storage_root())
        full_file_path = self._resolve_storage_path(file_path)

        # Add debug information for Windows path issues
        if not full_file_path.exists():
            # Try to provide helpful debug information
            if parsed_storage_path.exists():
                available_files = []
                try:
                    available_files = os.listdir(parsed_storage_path)
                except (OSError, PermissionError):
                    available_files = ["<unable to list directory>"]

                raise FileNotFoundError(
                    f"File not found: '{full_file_path}'\n"
                    f"Storage path: '{parsed_storage_path}'\n"
                    f"Requested file: '{file_path}'\n"
                    f"Storage path exists: {parsed_storage_path.exists()}\n"
                    f"Available files in storage: {available_files[:10]}..."  # Limit to first 10 files
                )
            else:
                raise FileNotFoundError(
                    f"Storage directory does not exist: '{parsed_storage_path}'\n"
                    f"Original storage path: '{self.storage_path}'\n"
                    f"Requested file: '{file_path}'"
                )

        raw_file = full_file_path.open(mode, *args, **kwargs)
        return FileBufferedReader(raw_file, name=Path(full_file_path).as_uri())

    @asynccontextmanager
    async def open(
        self, file_path: str, mode: str = "rb", *args, **kwargs
    ) -> AsyncGenerator[FileBufferedReader]:
        """
        Retrieve data from a specified file path, returning the content as bytes.

        This method opens the file in read mode and reads its content. The function expects the
        file to exist; if it does not, a FileNotFoundError will be raised.

        Parameters:
        -----------

            - file_path (str): The relative path of the file to retrieve data from.
            - mode (str): The mode to open the file, with "rb" as the default for reading binary
              files. (default "rb")

        Returns:
        --------

            The content of the retrieved file as bytes.
        """
        file = await asyncio.to_thread(self._open_sync, file_path, mode, *args, **kwargs)
        try:
            yield file
        finally:
            await asyncio.to_thread(file.close)

    async def file_exists(self, file_path: str) -> bool:
        """
        Check if a specified file exists in the storage.

        Parameters:
        -----------

            - file_path (str): The path of the file to check for existence.

        Returns:
        --------

            - bool: True if the file exists, otherwise False.
        """
        full_file_path = self._resolve_storage_path(file_path)
        return await asyncio.to_thread(full_file_path.exists)

    async def is_file(self, file_path: str) -> bool:
        """
        Check if a specified file is a regular file.

        Parameters:
        -----------

            - file_path (str): The path of the file to check.

        Returns:
        --------

            - bool: True if the file is a regular file, otherwise False.
        """
        full_file_path = self._resolve_storage_path(file_path)
        return await asyncio.to_thread(full_file_path.is_file)

    async def get_size(self, file_path: str) -> int:
        full_file_path = self._resolve_storage_path(file_path)
        return await asyncio.to_thread(
            lambda: full_file_path.stat().st_size if full_file_path.exists() else 0
        )

    async def ensure_directory_exists(self, directory_path: str | Path = "") -> None:
        """
        Ensure that the specified directory exists, creating it if necessary.

        If the directory already exists, no action is taken.

        Parameters:
        -----------

            - directory_path (str): The path of the directory to check or create.
        """
        full_directory_path = self._resolve_storage_path(directory_path)
        await asyncio.to_thread(os.makedirs, full_directory_path, exist_ok=True)

    async def copy_file(self, source_file_path: str, destination_file_path: str) -> str:
        """
        Copy a file from a source path to a destination path.
        Files need to be in the same storage.

        Parameters:
        -----------

            - source_file_path (str): The path of the file to be copied.
            - destination_file_path (str): The path where the file will be copied to.

        Returns:
        --------

            - str: The path to the copied file.
        """
        source_path = self._resolve_storage_path(source_file_path)
        destination_path = self._resolve_storage_path(destination_file_path)
        await self.ensure_directory_exists(destination_path.parent)

        return str(await asyncio.to_thread(shutil.copy2, source_path, destination_path))

    async def remove(self, file_path: str) -> None:
        """
        Remove the specified file from the storage if it exists.

        Parameters:
        -----------

            - file_path (str): The path of the file to be removed.
        """
        full_file_path = self._resolve_storage_path(file_path)
        await asyncio.to_thread(full_file_path.unlink, missing_ok=True)

    def _list_files_sync(self, directory_path: str, recursive: bool) -> list[str]:
        parsed_storage_path = Path(self._storage_root())
        directory_pathlib = self._resolve_storage_path(directory_path)

        if not directory_pathlib.exists() or not directory_pathlib.is_dir():
            return []

        files = []

        if recursive:
            # Use rglob for recursive search
            for file_path in directory_pathlib.rglob("*"):
                if file_path.is_file():
                    # Get relative path from storage root
                    relative_path = str(file_path.relative_to(parsed_storage_path))
                    # Normalize path separators for consistency
                    relative_path = relative_path.replace(os.sep, "/")
                    files.append(relative_path)
        else:
            # Use iterdir for just immediate directory
            for file_path in directory_pathlib.iterdir():
                if file_path.is_file():
                    # Get relative path from storage root
                    relative_path = str(file_path.relative_to(parsed_storage_path))
                    # Normalize path separators for consistency
                    relative_path = relative_path.replace(os.sep, "/")
                    files.append(relative_path)

        return files

    async def list_files(self, directory_path: str, recursive: bool = False) -> list[str]:
        """
        List all files in the specified directory.

        Parameters:
        -----------
            - directory_path (str): The directory path to list files from
            - recursive (bool): If True, list files recursively in subdirectories

        Returns:
        --------
            - list[str]: List of file paths relative to the storage root
        """
        return await asyncio.to_thread(self._list_files_sync, directory_path, recursive)

    async def remove_all(self, root_path: str | None = None) -> None:
        """
        Remove an entire directory tree at the specified path, including all files and
        subdirectories.

        If the directory does not exist, no action is taken and no exception is raised.

        If directories don't exist in the storage we ignore it.

        Parameters:
        -----------

            - tree_path (str): The root path of the directory tree to be removed.
        """
        resolved_root_path = self._resolve_storage_path(root_path)
        await asyncio.to_thread(shutil.rmtree, resolved_root_path, ignore_errors=True)
