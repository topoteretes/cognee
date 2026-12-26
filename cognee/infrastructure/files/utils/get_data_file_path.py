import os
import posixpath
from urllib.parse import unquote, urlparse

from cognee.infrastructure.files.storage.remote_storage import REMOTE_STORAGE_BACKENDS


def get_data_file_path(file_path: str) -> str:
    """Normalize file paths from various URI schemes to filesystem paths.

    Handles file://, object-store URLs (s3://, az://) and regular filesystem paths. Decodes
    percent-encoded characters and preserves UNC network paths.
    """
    parsed = urlparse(file_path)

    if parsed.scheme == "file":
        # file:///path/to/file -> /path/to/file
        fs_path = unquote(parsed.path)

        if os.name == "nt" and parsed.netloc:
            # Distinguish drive letter (file://D:/path) from UNC (file://server/share)
            if len(parsed.netloc) == 2 and parsed.netloc[1] == ":" and parsed.netloc[0].isalpha():
                # Drive letter in netloc from malformed file://D:/path URLs
                fs_path = parsed.netloc + fs_path
            else:
                # Handle UNC paths (file://server/share/...)
                fs_path = f"//{parsed.netloc}{fs_path}"

        # Normalize the file URI for Windows - handle drive letters correctly
        if (
            os.name == "nt"  # Windows
            and fs_path.startswith(("/", "\\"))
            and len(fs_path) > 2
            and fs_path[2] == ":"
            and fs_path[1].isalpha()
        ):
            # Handle Windows drive letters correctly: /C:/path -> C:/path
            fs_path = fs_path[1:]

        return os.path.normpath(fs_path)

    elif parsed.scheme in REMOTE_STORAGE_BACKENDS:
        # Object-store URLs (s3://, az://) without OS normalization (which corrupts them)
        if not parsed.path or parsed.path == "/":
            return f"{parsed.scheme}://{parsed.netloc}{parsed.path}"

        normalized_path = posixpath.normpath(parsed.path).lstrip("/")

        return f"{parsed.scheme}://{parsed.netloc}/{normalized_path}"

    elif parsed.scheme == "":
        # Regular file path - normalize separators
        return os.path.normpath(file_path)

    else:
        # Other schemes (http, etc.) - return as is or handle as needed
        return file_path
