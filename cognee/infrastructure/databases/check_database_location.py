from cognee.infrastructure.databases.exceptions import DatabaseOnObjectStoreError
from cognee.infrastructure.files.storage.remote_storage import is_remote_path

# The databases that may be created with a location on an object store. LanceDB reads
# and writes the store itself; the others are servers and ignore the location, which the
# configs derive from SYSTEM_ROOT_DIRECTORY whatever the provider. The Postgres graph
# engine's canonical name is postgres_demo; postgres is its alias.
OBJECT_STORE_DATABASES = frozenset({"lancedb", "postgres", "postgres_demo", "pgvector", "neo4j"})


def ensure_database_location_allowed(provider: str, location: str | None) -> None:
    """Refuse a database on an object store unless it is one of OBJECT_STORE_DATABASES.

    Any other engine would open the URL as a local path, or work on a whole-file local
    copy synced to the store, which loses writes.
    """
    if location and is_remote_path(location) and provider not in OBJECT_STORE_DATABASES:
        raise DatabaseOnObjectStoreError(provider, location)
