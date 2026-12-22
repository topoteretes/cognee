from cognee.tasks.code_graph.enola import EnolaNotInstalledError, find_enola_binary


def is_enola_installed() -> bool:
    """Whether cognee finds an enola binary: ENOLA_PATH, the environment's scripts
    directory (the ``enola-cli`` wheel), then PATH."""
    try:
        find_enola_binary()
        return True
    except EnolaNotInstalledError:
        return False
