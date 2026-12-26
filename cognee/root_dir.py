from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent


def get_absolute_path(path_from_root: str) -> str:
    absolute_path = ROOT_DIR / path_from_root
    return str(absolute_path.resolve())


def ensure_absolute_path(path: str) -> str:
    """Ensures a path is absolute.

    Args:
        path: The path to validate.

    Returns:
        Absolute path as string
    """
    if path is None:
        raise ValueError("Path cannot be None")

    # Imported here: the storage package imports base_config, which imports this module.
    from cognee.infrastructure.files.storage.remote_storage import normalize_remote_url

    # Object-store URLs (s3://, az://) are absolute by definition
    remote_url = normalize_remote_url(path)
    if remote_url is not None:
        return remote_url

    path_obj = Path(path).expanduser()
    if path_obj.is_absolute():
        return str(path_obj.resolve())

    raise ValueError(f"Path must be absolute. Got relative path: {path}")
