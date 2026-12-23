"""HTTP router that passes the questions of the plugin's hooks to enola.

Every route hands the request to ``cognee.tasks.code_graph.enola_serve``. When that
module cannot serve the checkout, the answer is ``{"available": false, "reason": ...}``
with HTTP 200, because this is the normal case for a server that cannot read the checkout.
"""

from pathlib import PurePosixPath, PureWindowsPath
from typing import Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field, field_validator

from cognee.api.DTO import InDTO
from cognee.modules.users.methods import get_authenticated_user
from cognee.modules.users.models import User
from cognee.shared.logging_utils import get_logger
from cognee.tasks.code_graph import enola_serve

logger = get_logger()


def _check_relative_paths(files: list[str] | None) -> list[str] | None:
    """Accept only the form enola lists files in, so that a wrong path cannot look new.

    A path the index does not hold gets the hash null, as a new file does. A path
    in another form would therefore pass silently, so it is refused here.
    """
    for file in files or []:
        path = PurePosixPath(file)
        if (
            "\\" in file
            or PureWindowsPath(file).drive
            or path.is_absolute()
            or ".." in path.parts
            or path.as_posix() != file
        ):
            raise ValueError(
                f"{file!r} is not a path relative to the checkout, with forward slashes."
            )
    return files


class EnolaCallPayloadDTO(InDTO):
    checkout: str
    tool: str
    arguments: dict = {}
    files: list[str] | None = None

    _check_files = field_validator("files")(_check_relative_paths)


class EnolaRefreshPayloadDTO(InDTO):
    checkout: str


class EnolaRefreshStatusPayloadDTO(InDTO):
    checkout: str
    files: list[str] = []

    _check_files = field_validator("files")(_check_relative_paths)


# The answer models describe the answers in the API schema. They do not subclass
# OutDTO, which would turn the key `is_error` into `isError`.
class EnolaCallAnswerDTO(BaseModel):
    available: Literal[True]
    is_error: bool
    text: str
    indexed_at: float = Field(
        description=(
            "When the latest successful build of the checkout's index started, in "
            "seconds since the epoch."
        )
    )
    hashes: dict[str, str | None] | None = Field(
        default=None,
        description=(
            "Only in the answer to a request that gave `files`. The SHA-256 of each of "
            "those files in a build whose index gives this answer, as /refresh/status "
            "gives it; null for a file that index does not hold. The whole field is null "
            "when the server cannot say which index answered: discard the answer then."
        ),
    )


class EnolaRefreshAnswerDTO(BaseModel):
    available: Literal[True]


class EnolaRefreshStatusAnswerDTO(BaseModel):
    available: Literal[True]
    hashes: dict[str, str | None]
    indexed_at: float | None = Field(
        description=(
            "When the build of the index that holds these hashes started, in seconds "
            "since the epoch, as /call gives it. Null before the first build."
        )
    )
    refreshing: bool
    last_error: str | None = None


class EnolaUnavailableDTO(BaseModel):
    available: Literal[False]
    reason: str


def get_enola_router() -> APIRouter:
    router = APIRouter()

    @router.post(
        "/call",
        response_model=EnolaCallAnswerDTO | EnolaUnavailableDTO,
        # An answer to a request without `files` has no `hashes` key, as before.
        response_model_exclude_unset=True,
    )
    async def call_enola_tool(
        payload: EnolaCallPayloadDTO, user: User = Depends(get_authenticated_user)
    ):
        """
        Passes one tool call to the enola process that serves the checkout.

        ## Request Parameters
        - **checkout** (str): Path of the checkout folder on the server.
        - **tool** (str): Name of the enola tool to call.
        - **arguments** (dict): Arguments for the tool, passed to enola unchanged. Defaults to `{}`.
        - **files** (list[str], optional): Paths relative to the checkout, with forward
          slashes, as `/refresh/status` takes them. Any other form is refused with 422.
          When given, the answer says which content of each file it was computed from.

        ## Response
        `{"available": true, "is_error": ..., "text": ..., "indexed_at": ...}` with the answer
        of enola, or `{"available": false, "reason": ...}` when the server cannot answer for
        the checkout. `indexed_at` is when the latest successful build of the index started,
        in seconds since the epoch. A file changed after that time may be missing from the
        index. A build that finds the same content moves `indexed_at`, although enola keeps
        the date of its `snapshot_receipt`.

        With `files` the answer also has `hashes`: `{file: sha256 or null}`, the hashes
        `/refresh/status` gives, taken for this answer. `text` is what enola answers from an
        index built from the files with these hashes, also while a new index is built, when
        `/refresh/status` may already or still describe another index. A hash is null for a
        file that index does not hold. `hashes` itself is null when the server cannot say
        which index answered (the index changed during the question, or its hashes are not
        read yet or could not be read): discard the answer and ask again. Without `files`
        the answer has no `hashes` key. A server older than this field ignores `files` and
        sends no `hashes` key either.
        """
        try:
            answer = await enola_serve.call_tool(
                payload.checkout, payload.tool, payload.arguments, payload.files
            )
        except enola_serve.EnolaUnavailableError as error:
            logger.info("enola is not available for %s: %s", payload.checkout, error)
            return {"available": False, "reason": str(error)}
        return {"available": True, **answer}

    @router.post("/refresh", response_model=EnolaRefreshAnswerDTO | EnolaUnavailableDTO)
    async def request_enola_refresh(
        payload: EnolaRefreshPayloadDTO, user: User = Depends(get_authenticated_user)
    ):
        """
        Asks for a new index of the checkout and returns at once, without waiting for it.

        ## Request Parameters
        - **checkout** (str): Path of the checkout folder on the server.

        ## Response
        `{"available": true}`, or `{"available": false, "reason": ...}` when the server cannot
        answer for the checkout.
        """
        try:
            enola_serve.request_refresh(payload.checkout)
        except enola_serve.EnolaUnavailableError as error:
            logger.info("enola is not available for %s: %s", payload.checkout, error)
            return {"available": False, "reason": str(error)}
        return {"available": True}

    @router.post(
        "/refresh/status", response_model=EnolaRefreshStatusAnswerDTO | EnolaUnavailableDTO
    )
    async def get_enola_refresh_status(
        payload: EnolaRefreshStatusPayloadDTO, user: User = Depends(get_authenticated_user)
    ):
        """
        Says which content of each file the checkout's index holds. Starts no load or refresh.

        A file's answers cover its latest content when the hash here equals the SHA-256
        of the file on disk.

        ## Request Parameters
        - **checkout** (str): Path of the checkout folder on the server.
        - **files** (list[str]): Paths relative to the checkout, with forward slashes,
          as enola lists them (`pkg/a.py`). Any other form is refused with 422.

        ## Response
        `{"available": true, "hashes": {file: sha256 or null}, "indexed_at": ..., "refreshing": ...,
        "last_error": ...}`. A hash is null for a file the index does not hold, and for every
        file of a checkout that has no index yet. `indexed_at` is the time `/call` gives with
        its answers: when the two differ, they come from different indexes. `refreshing` is
        true while a load or refresh runs or is asked for. `last_error` says why the last one
        failed: after a failed build the hashes are the old ones, and after a build whose
        hashes cannot be read they are all null.
        `{"available": false, "reason": ...}` when the server cannot answer for the checkout.
        """
        try:
            state = enola_serve.index_state(payload.checkout, payload.files)
        except enola_serve.EnolaUnavailableError as error:
            logger.info("enola is not available for %s: %s", payload.checkout, error)
            return {"available": False, "reason": str(error)}
        return {"available": True, **state}

    return router
