"""Compatibility shim — migration orchestration lives in
``cognee.modules.migrations.startup``.

``run_migrations`` here is the public ``cognee.run_migrations()`` entry point, which
brings the relational, graph and vector stores up to the current Cognee version.

This module is imported by ``cognee/__init__.py`` at package-import time, so
it must stay dependency-free: the real implementations are imported lazily
inside each function (the modules tree pulls in ORM models and database
factories that cannot load during package import).
"""


async def run_relational_migrations():
    """Relational (Alembic) schema migrations only. See ``modules.migrations.startup``.

    Upgrades the configured relational database to the Alembic head. Alembic runs in a
    worker thread of this process, so a database location set programmatically (for
    example with ``cognee.config.system_root_directory(...)``) is the one migrated.
    Unlike ``run_migrations``, this does not migrate graph or vector data, does not take
    the global migration lock, and ignores ``ENABLE_AUTO_MIGRATIONS``.

    Raises:
        MigrationError: The Alembic upgrade failed.
    """
    from cognee.modules.migrations.startup import run_relational_migrations

    return await run_relational_migrations()


async def run_migrations():
    """All migrations (relational + graph/vector revision chains). See
    ``modules.migrations.startup``.

    The relational schema is upgraded first, or built from the migration chain for a
    fresh database; then every graph and vector database runs its pending revisions.
    The whole sequence runs under one global migration lock, so concurrent processes
    take turns. The API server start and the first write call in a process (``add()``,
    ``cognify()``, ``remember()``, ``improve()`` or ``memify()``) already run this; call
    it explicitly to migrate before other work.

    It runs at most once per process: after a clean run, later calls return ``[]``
    immediately, and a run with failures is retried on the next call. With
    ``ENABLE_AUTO_MIGRATIONS=false`` it does nothing and returns ``[]``;
    ``cognee-cli upgrade`` migrates regardless of that flag.

    Returns:
        list[str]: Identifiers of graph and vector databases whose migration failed
        (dataset ids, or a label such as ``"global"`` for the shared stores). An empty
        list means none of them failed. Write paths such as ``cognify()`` raise
        ``MigrationError`` instead of writing into a failed database; inspect the
        recorded error with ``cognee-cli current``.

    Raises:
        MigrationError: The relational (Alembic) upgrade failed. Relational failures
        are raised, not returned in the list.
    """
    from cognee.modules.migrations.startup import run_migrations as _run

    return await _run()
