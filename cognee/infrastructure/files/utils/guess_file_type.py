import io
from pathlib import Path
from tempfile import SpooledTemporaryFile
from typing import BinaryIO

import filetype
from filetype.types.base import Type


class FileTypeException(Exception):
    """
    Represents an exception for file type errors.

    This exception is raised when an invalid file type is encountered. It includes a custom
    message to describe the error.

    Parameters:
    -----------

        - message (str): The message describing the exception error.
    """

    message: str

    def __init__(self, message: str):
        self.message = message


def guess_file_type(file: BinaryIO | str, name: str | None = None) -> filetype.Type:
    """
    Guess the file type from the given binary file stream.

    If the file type cannot be determined from content, attempts to infer from extension.
    If still unable to determine, raise a FileTypeException with an appropriate message.

    Parameters:
    -----------

        - file (BinaryIO | str): A binary file stream, or a path string, to analyze
          for determining the file type.
        - name (str | None): An explicit file name whose extension takes precedence
          over the path's when ``file`` is a string.

    Returns:
    --------

        - filetype.Type: The guessed file type, represented as filetype.Type.
    """

    # Note: If file has .txt or .text extension, consider it a plain text file as filetype.guess may not detect it properly
    # as it contains no magic number encoding
    ext = None
    # An explicitly provided name wins over a path string: callers pass a logical
    # name (e.g. an upload's original filename) that may differ from the local path.
    # An extensionless or empty name falls back to the path's extension.
    if name is not None:
        ext = Path(name).suffix
    if not ext and isinstance(file, str):
        ext = Path(file).suffix

    # File extensions are case-insensitive: a file named "data.CSV" must be
    # detected the same as "data.csv". Without this, uppercase extensions for
    # types that have no magic number (csv/md/json/xml/yaml) fall through to
    # filetype.guess, return None, and get mislabeled as text/plain — so e.g. a
    # ".CSV" is classified as a plain TextDocument instead of a CsvDocument.
    if ext is not None:
        ext = ext.lower()

    if ext in [".txt", ".text"]:
        file_type = Type("text/plain", "txt")
        return file_type

    if ext in [".csv"]:
        return Type("text/csv", "csv")

    # MDX is markdown with JSX components; it is read and cut as markdown.
    if ext in [".md", ".markdown", ".mdx"]:
        return Type("text/markdown", "md")

    if ext in [".json"]:
        return Type("application/json", "json")

    if ext in [".xml"]:
        return Type("application/xml", "xml")

    if ext in [".yaml", ".yml"]:
        return Type("application/yaml", "yaml")

    file_type = filetype.guess(file)

    # If file type could not be determined consider it a plain text file as they don't have magic number encoding
    if file_type is None:
        file_type = Type("text/plain", "txt")

    return file_type
