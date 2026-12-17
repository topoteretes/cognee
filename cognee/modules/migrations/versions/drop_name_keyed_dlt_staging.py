"""Delete the dlt staging a dataset wrote before staging was keyed by dataset id.

Earlier releases staged a dlt source in ``dlt_database_<dataset name>``, so datasets that
shared a name shared one staging database. Staging is now one database per dataset id
and nothing reads the old one, which still holds the text of every staged row. This
deletes, for the dataset the entry runs on (every dataset in global mode):

- the staging database of its name: on Postgres the database, on SQLite the file and the
  two dataset files dlt attached to it;
- under dlt's pipelines directory, the working directories of the pipelines that loaded
  into it (state, schemas and completed load packages).

The sources stage again under the dataset's id on their next sync, from the start: their
sync cursors were in the deleted pipeline state.

The names are derived the way those releases derived them, frozen here. A dataset whose
name is spelled like a dataset id (32 hex characters) keeps its old staging: its name is
also the name of an id-keyed staging database. Staging of a dataset deleted before this
ran has no dataset to be found by, and stays.

The deleted staging cannot be made again and the release before this one does not need
it: it stages a source under the dataset name again on its next sync. So ``downgrade``
changes nothing, and is there so that the entries before this one can still be reverted.

The cleanup is not needed for anything to work: nothing reads the old staging. So a name
whose staging cannot be deleted (a permission, a session that cannot be ended) is logged
and skipped, and the entry carries on and completes. A failed entry would block every
write to the dataset over leftovers, and what is skipped stays on disk.
"""

import asyncio
import json
import re
import shutil
from pathlib import Path
from uuid import UUID

from cognee.modules.migrations.migration import MigrationContext
from cognee.shared.logging_utils import get_logger

logger = get_logger("migration.drop_name_keyed_dlt_staging")

_FROZEN_STAGING_DB_PREFIX = "dlt_database_"
_FROZEN_ID_KEYED_NAME = re.compile(r"[0-9a-f]{32}")
_FROZEN_ID_KEYED_STAGING = re.compile(rf"{_FROZEN_STAGING_DB_PREFIX}[0-9a-f]{{32}}")
_FROZEN_PIPELINE_DIRS = "ingest_dlt_*"
_FROZEN_SAFE_IDENT_CHARS = frozenset("abcdefghijklmnopqrstuvwxyz0123456789_")


def _frozen_safe_ident(dataset_name: str) -> str | None:
    """The dlt dataset name those releases staged a dataset under; None for a name they
    refused to stage."""
    name = re.sub(r"[^A-Za-z0-9_]+", "_", dataset_name).strip("_").lower()
    name = "".join(ch if ch in _FROZEN_SAFE_IDENT_CHARS else "_" for ch in name)
    if not name:
        return None
    if name[0].isdigit() or name == "pg" or name.startswith("pg_") or name == "information_schema":
        name = f"d_{name}"
    return name[:63]


async def _dataset_names(dataset_id: UUID | None) -> list[str]:
    """The name of the dataset the entry runs on; every dataset's in global mode."""
    from sqlalchemy import select

    from cognee.infrastructure.databases.relational import get_relational_engine
    from cognee.modules.data.models import Dataset

    query = select(Dataset.name)
    if dataset_id is not None:
        query = query.where(Dataset.id == dataset_id)
    async with get_relational_engine().get_async_session() as session:
        return list((await session.scalars(query)).all())


async def _staging_database_exists(db_name: str) -> bool:
    """Whether Postgres has the staging database, asked of the relational database cognee
    is already connected to.

    Dropping needs a connection to the server's ``postgres`` database, which a role or
    pooler limited to cognee's own database cannot open. A dataset that never staged
    through dlt has no staging database, and for it that connection is never opened: the
    entry would otherwise fail there, and a failed entry stops the dataset's writes.
    """
    from sqlalchemy import text

    from cognee.infrastructure.databases.relational import get_relational_engine

    async with get_relational_engine().engine.connect() as connection:
        return bool(
            await connection.scalar(
                text("SELECT 1 FROM pg_database WHERE datname = :name"), {"name": db_name}
            )
        )


def _delete_staging_files(staging_dir: str, db_name: str, safe_name: str) -> list[str]:
    """Remove a SQLite staging database and the dataset files dlt attached to it, under
    the name as staged and as dlt normalizes it; never by prefix, which would also match
    a dataset whose name starts with this one. The names removed."""
    datasets = {safe_name}
    try:
        from dlt.common.normalizers.naming.snake_case import NamingConvention
    except ImportError:
        pass  # without dlt the name it would normalize to is not known
    else:
        datasets.add(NamingConvention().normalize_identifier(safe_name))
    names = {db_name}
    for dataset in datasets:
        names |= {f"{db_name}__{dataset}", f"{db_name}__{dataset}_staging"}
    deleted = []
    for name in sorted(names):
        path = Path(staging_dir, name)
        if path.is_file():
            path.unlink()
            deleted.append(name)
    return deleted


def _delete_pipeline_dirs(safe_name: str) -> list[str]:
    """Remove the pipeline directories that loaded into the name-keyed staging of
    ``safe_name``; their names.

    Such a pipeline's state names the dataset and no id-keyed staging database: the
    destination has been named after the staging database only since staging is keyed by
    id. A pipeline that has loaded since then is in use and is kept.
    """
    try:
        from dlt.common.pipeline import get_dlt_pipelines_dir
    except ImportError:
        return []  # dlt is not installed, so there is no pipelines directory to resolve

    from cognee.tasks.ingestion.dlt_utils import apply_dlt_runtime_defaults

    apply_dlt_runtime_defaults()
    deleted = []
    for pipeline_dir in sorted(Path(get_dlt_pipelines_dir()).glob(_FROZEN_PIPELINE_DIRS)):
        try:
            state = json.loads((pipeline_dir / "state.json").read_text())
        except (ValueError, OSError):
            continue  # dlt writes its state atomically: this is not a pipeline's directory
        if not isinstance(state, dict) or state.get("dataset_name") != safe_name:
            continue
        if _FROZEN_ID_KEYED_STAGING.fullmatch(state.get("destination_name") or ""):
            continue
        shutil.rmtree(pipeline_dir)
        deleted.append(pipeline_dir.name)
    return deleted


async def migrate(context: MigrationContext) -> None:
    from cognee.infrastructure.databases.postgres.admin import drop_pg_database_if_exists
    from cognee.infrastructure.databases.relational import get_relational_config

    relational_config = get_relational_config()
    safe_names = {_frozen_safe_ident(name) for name in await _dataset_names(context.dataset_id)}
    for safe_name in sorted(name for name in safe_names if name is not None):
        if _FROZEN_ID_KEYED_NAME.fullmatch(safe_name):
            continue
        db_name = f"{_FROZEN_STAGING_DB_PREFIX}{safe_name}"
        deleted = []
        try:
            if relational_config.db_provider == "postgres":
                if await _staging_database_exists(db_name):
                    await drop_pg_database_if_exists(
                        db_name=db_name,
                        host=relational_config.db_host,
                        port=relational_config.db_port,
                        username=relational_config.db_username,
                        password=relational_config.db_password,
                    )
                    deleted.append(db_name)
            elif relational_config.db_provider == "sqlite":
                deleted += await asyncio.to_thread(
                    _delete_staging_files, relational_config.db_path, db_name, safe_name
                )
            deleted += await asyncio.to_thread(_delete_pipeline_dirs, safe_name)
        except Exception:
            # Leftovers nothing reads: not a reason to fail the entry (module docstring).
            logger.warning(
                "Could not delete all of the dlt staging written under the dataset name '%s'; "
                "it is left in place and nothing reads it. Deleted before the failure: %s",
                safe_name,
                ", ".join(deleted) or "nothing",
                exc_info=True,
            )
            continue
        if deleted:
            logger.info(
                "Deleted the dlt staging written under the dataset name '%s': %s",
                safe_name,
                ", ".join(deleted),
            )


async def downgrade(context: MigrationContext) -> None:
    """Nothing to restore: see the module docstring."""
