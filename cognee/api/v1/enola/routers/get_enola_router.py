"""HTTP router that passes the questions of the plugin's hooks to enola.

Both routes hand the request to ``cognee.tasks.code_graph.enola_serve``. When that
module cannot serve the checkout, the answer is ``{"available": false, "reason": ...}``
with HTTP 200, because this is the normal case for a server that cannot read the checkout.
"""

from typing import Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from cognee.api.DTO import InDTO
from cognee.modules.users.methods import get_authenticated_user
from cognee.modules.users.models import User
from cognee.shared.logging_utils import get_logger
from cognee.tasks.code_graph import enola_serve

logger = get_logger()


class EnolaCallPayloadDTO(InDTO):
    checkout: str
    tool: str
    arguments: dict = {}


class EnolaRefreshPayloadDTO(InDTO):
    checkout: str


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


class EnolaRefreshAnswerDTO(BaseModel):
    available: Literal[True]


class EnolaUnavailableDTO(BaseModel):
    available: Literal[False]
    reason: str


def get_enola_router() -> APIRouter:
    router = APIRouter()

    @router.post("/call", response_model=EnolaCallAnswerDTO | EnolaUnavailableDTO)
    async def call_enola_tool(
        payload: EnolaCallPayloadDTO, user: User = Depends(get_authenticated_user)
    ):
        """
        Passes one tool call to the enola process that serves the checkout.

        ## Request Parameters
        - **checkout** (str): Path of the checkout folder on the server.
        - **tool** (str): Name of the enola tool to call.
        - **arguments** (dict): Arguments for the tool, passed to enola unchanged. Defaults to `{}`.

        ## Response
        `{"available": true, "is_error": ..., "text": ..., "indexed_at": ...}` with the answer
        of enola, or `{"available": false, "reason": ...}` when the server cannot answer for
        the checkout. `indexed_at` is when the latest successful build of the index started,
        in seconds since the epoch. A file changed after that time may be missing from the
        index. A build that finds the same content moves `indexed_at`, although enola keeps
        the date of its `snapshot_receipt`.
        """
        try:
            answer = await enola_serve.call_tool(payload.checkout, payload.tool, payload.arguments)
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

    return router
