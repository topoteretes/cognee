"""Stamps of a coding lesson: where the code it names is, and a fingerprint of it.

A stamp is stored in the lesson's metadata (``stamps``) when the lesson is written,
and checked again when lessons are requested, so the caller learns whether the code a
lesson is about changed since. There are three shapes:

- a function or class enola found once: ``{"kind": "symbol", "id", "name", "file",
  "body_hash"}``, enola's own stamp (``enola locate --names``);
- a name enola found several times: ``{"kind": "symbol", "name"}``, with no id;
- a file: ``{"kind": "file", "file", "content_hash"}``. enola has no stamp for a whole
  file, so the fingerprint is cognee's content hash of the file in the checkout.

Every lookup goes through the ``enola serve`` process of
``cognee.tasks.code_graph.enola_serve``. ``root`` is always the folder of the
checkout as that module returned it (``resolve_checkout_path`` for a path a caller
named, ``recorded_checkout_path`` for one cognee recorded).
"""

import asyncio
import json
from pathlib import Path

from cognee.modules.data.content_hash import compute_content_hash
from cognee.tasks.code_graph import enola_serve

STATUS_UNCHANGED = "unchanged"
STATUS_CHANGED = "changed"
STATUS_MOVED = "moved"
STATUS_REMOVED = "removed"
STATUS_SEVERAL_MATCHES = "several_matches"
# enola answered from an index that does not have the latest change of the code's file.
STATUS_NOT_CHECKED = "not_checked"

# enola's status of a stamp (``enola locate --stamps``) under the names the lessons
# request returns.
_ENOLA_STATUSES = {
    "current": STATUS_UNCHANGED,
    "rewritten": STATUS_CHANGED,
    "moved": STATUS_MOVED,
    "gone": STATUS_REMOVED,
    "ambiguous": STATUS_SEVERAL_MATCHES,
}
# enola's answer for a name (``enola locate --names``) that was stored without an id.
_NAME_MATCHES = {
    "one": STATUS_UNCHANGED,
    "several": STATUS_SEVERAL_MATCHES,
    "none": STATUS_REMOVED,
}


class EnolaAnswerError(RuntimeError):
    """enola answered a ``locate`` call with an error."""


async def locate(root: Path, arguments: dict) -> dict:
    """One ``locate`` call to enola for the checkout; its JSON answer."""
    answer = await enola_serve.call_tool_at(root, "locate", arguments)
    if answer["is_error"]:
        raise EnolaAnswerError(answer["text"])
    return json.loads(answer["text"])


def _file_in_checkout(root: Path, file: str) -> Path | None:
    """The file's path inside the checkout; None when it is missing, a link or outside."""
    path = root / file
    if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root):
        return None
    return path


def _file_content_hash(root: Path, file: str) -> str | None:
    path = _file_in_checkout(root, file)
    return compute_content_hash(path.read_bytes()) if path else None


def _names_file(named: str, file: str) -> bool:
    """Whether the file name a lesson wrote means ``file`` (the path or its tail)."""
    named = named.removeprefix("./")
    return file == named or file.endswith("/" + named)


async def stamp_files(root: Path, files: list[str]) -> list[dict]:
    """The stamps of the files enola finds in the checkout, in the order given.

    enola resolves a name as the path the graph holds or any path ending in it; a file
    it does not find gets no stamp.
    """
    if not files:
        return []
    answer = await locate(root, {"locations": [f"{file}:1" for file in files]})
    stamps: list[dict] = []
    for location in answer["locations"]:
        file = location.get("file")
        if not file or any(stamp["file"] == file for stamp in stamps):
            continue
        content_hash = await asyncio.to_thread(_file_content_hash, root, file)
        if content_hash:
            stamps.append({"kind": "file", "file": file, "content_hash": content_hash})
    return stamps


async def stamp_symbols(root: Path, names: list[str], files: list[str]) -> list[dict]:
    """The stamps of the names enola finds in the checkout, in the order given.

    A name with several declarations is narrowed to the files the lesson names
    (``files``); when one declaration is left it is stamped, otherwise only the name
    is kept. A name enola does not find gets no stamp.
    """
    if not names:
        return []
    answer = await locate(root, {"names": names})
    stamps: list[dict] = []
    for found in answer["names"]:
        symbols = found.get("symbols") or []
        if len(symbols) > 1:
            in_named_files = [
                symbol
                for symbol in symbols
                if any(_names_file(file, symbol["file"]) for file in files)
            ]
            symbols = in_named_files if len(in_named_files) == 1 else symbols
        # A declaration enola measures no body for (a Markdown section) has no
        # fingerprint, so there is nothing to stamp.
        if len(symbols) == 1 and "body_hash" in symbols[0]:
            symbol = symbols[0]
            stamps.append(
                {
                    "kind": "symbol",
                    "id": symbol["id"],
                    "name": symbol["name"],
                    "file": symbol["file"],
                    "body_hash": symbol["body_hash"],
                }
            )
        elif len(symbols) > 1:
            stamps.append({"kind": "symbol", "name": found["name"]})
    return stamps


async def stamp_statuses(
    root: Path, stamps: list[dict], changed_files: set[str] = frozenset()
) -> list[dict]:
    """The stamps with their status now, in the order given.

    Each stamp comes back with ``status``: ``unchanged``, ``changed``, ``moved`` (with
    ``moved_to``, the file the code is in now), ``removed``, ``several_matches`` or
    ``not_checked``. The symbols of all the stamps are checked in one enola call, so the
    cost does not grow with the number of lessons.

    ``changed_files`` are the files that changed since enola built its index
    (``enola_serve.files_changed_since_index``). enola answers for a function or class
    from that index, so a symbol stamp gets ``not_checked`` when its code is in one of
    those files: the file of the stamp or the file it moved to, and for a name stamped
    without a file, a file in which enola finds the name. A declaration added to another
    changed file is not seen until the new index. A file stamp always gets its status,
    because it is read from the file itself.
    """
    statuses: list[dict] = [dict(stamp) for stamp in stamps]
    with_id = [stamp for stamp in statuses if stamp["kind"] == "symbol" and "id" in stamp]
    by_name = [stamp for stamp in statuses if stamp["kind"] == "symbol" and "id" not in stamp]
    if with_id:
        answer = await locate(
            root,
            {
                "stamps": [
                    {"id": stamp["id"], "body_hash": stamp["body_hash"], "name": stamp["name"]}
                    for stamp in with_id
                ]
            },
        )
        for checked in answer["stamps"]:
            stamp = with_id[checked["i"]]
            stamp["status"] = _ENOLA_STATUSES[checked["status"]]
            if stamp["status"] == STATUS_MOVED:
                stamp["moved_to"] = checked["symbol"]["file"]
            if changed_files & {stamp["file"], stamp.get("moved_to")}:
                stamp["status"] = STATUS_NOT_CHECKED
                stamp.pop("moved_to", None)
    if by_name:
        answer = await locate(root, {"names": [stamp["name"] for stamp in by_name]})
        for stamp, found in zip(by_name, answer["names"], strict=True):
            stamp["status"] = _NAME_MATCHES[found["match"]]
            if changed_files & {symbol["file"] for symbol in found.get("symbols") or []}:
                stamp["status"] = STATUS_NOT_CHECKED
    for stamp in statuses:
        if stamp["kind"] == "file":
            content_hash = await asyncio.to_thread(_file_content_hash, root, stamp["file"])
            if content_hash is None:
                stamp["status"] = STATUS_REMOVED
            elif content_hash == stamp["content_hash"]:
                stamp["status"] = STATUS_UNCHANGED
            else:
                stamp["status"] = STATUS_CHANGED
    return statuses


def lesson_status(stamps: list[dict]) -> dict:
    """The one status of a lesson from its checked stamps.

    ``unchanged`` when every stamp is unchanged. Otherwise the status of the first
    stamp that is neither unchanged nor ``not_checked`` (with ``moved_to`` when that
    stamp moved), because a change that was checked says more than a stamp that was
    not checked; ``not_checked`` when there is no such stamp. A lesson without stamps
    has no status (``{}``).
    """
    if not stamps:
        return {}
    for stamp in stamps:
        if stamp["status"] not in (STATUS_UNCHANGED, STATUS_NOT_CHECKED):
            status = {"stamp_status": stamp["status"]}
            if "moved_to" in stamp:
                status["moved_to"] = stamp["moved_to"]
            return status
    if any(stamp["status"] == STATUS_NOT_CHECKED for stamp in stamps):
        return {"stamp_status": STATUS_NOT_CHECKED}
    return {"stamp_status": STATUS_UNCHANGED}
