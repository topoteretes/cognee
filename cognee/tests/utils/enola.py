import subprocess
from unittest.mock import patch

from cognee.tasks.code_graph import enola_serve
from cognee.tasks.code_graph.enola import EnolaNotInstalledError, find_enola_binary


def is_enola_installed() -> bool:
    """Whether cognee finds an enola binary: ENOLA_PATH, the environment's scripts
    directory (the ``enola-cli`` wheel), then PATH."""
    try:
        find_enola_binary()
        return True
    except EnolaNotInstalledError:
        return False


async def commit_after_indexing(path) -> None:
    """Index the folder, then commit it, so that enola calls its index stale.

    enola looks at the commit only every 30 seconds. The load asks it for the id of the
    index, which would start that time, so the id is not asked for here.
    """

    def git(*arguments):
        identity = ["-c", "user.name=test", "-c", "user.email=test@example.invalid"]
        subprocess.run(["git", *identity, *arguments], cwd=path, check=True, capture_output=True)

    async def no_id(record):
        return None

    git("init", "-q")
    git("add", "-A")
    git("commit", "-q", "-m", "first")
    with patch.object(enola_serve, "_read_snapshot_id", no_id):
        record = await enola_serve._ensure_checkout_loaded(path)
    git("commit", "-q", "--allow-empty", "-m", "second")

    question = {"name": "snapshot_receipt", "arguments": {"output_mode": "full"}}
    answer = await enola_serve._send_rpc_message(record, "tools/call", question)
    assert answer is not None
    text = answer["result"]["content"][0]["text"]
    assert "Snapshot may be stale" in text.split("\n", 1)[0], "enola gives no notice: " + text[:200]
