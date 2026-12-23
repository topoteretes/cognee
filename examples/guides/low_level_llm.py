"""Call LLMGateway.acreate_structured_output directly to get a Pydantic model back from the LLM.

No graph or database is involved: one sentence is parsed into a MiniGraph of typed entities and
the model instance is printed.

Requires: LLM_API_KEY.
Run: uv run python examples/guides/low_level_llm.py

To also export LLM call records to a local capture receiver, set these variables before running:

    LLM_CALL_CAPTURE_ENABLED=true
    LLM_CALL_CAPTURE_SINK=proxy
    LLM_CALL_CAPTURE_PROXY_URL=http://127.0.0.1:8080/capture
    LLM_CALL_CAPTURE_TENANT_ID=11111111-1111-4111-8111-111111111111

The receiver should accept POST /capture and acknowledge the batch with a 2xx.
Proxy mode sends schema-v2 metadata by default. Set LLM_CALL_CAPTURE_INCLUDE_CONTENT=true
to include the scrubbed system prompt, input, and output together for each call. The
proxy path always scrubs included content, which needs the capture-scrub extra. If scrubbing
fails, it sends the metadata with null content fields.
Capture uses local JSONL by default. Proxy mode needs no capture directory.
It follows TELEMETRY_DISABLED and the ENV=test/dev guard used by product telemetry.
Delivery is in memory. Network failures and HTTP 5xx, 408 and 429 responses retry
with the same event IDs, up to 10 attempts. Other non-2xx responses are logged
as delivery failures. A receiver on another machine needs an https:// URL. Tenant authentication and durable acknowledgement depend
on the receiver.
"""

import asyncio

from pydantic import BaseModel

from cognee.infrastructure.llm.LLMGateway import LLMGateway
from cognee.modules.observability.llm_calls import flush_llm_call_capture


class MiniEntity(BaseModel):
    name: str
    type: str


class MiniGraph(BaseModel):
    nodes: list[MiniEntity]


async def main():
    system_prompt = (
        "Extract entities as nodes with name and type. "
        "Use concise, literal values present in the text."
    )

    text = "Apple develops iPhone; Audi produces the R8."

    result = await LLMGateway.acreate_structured_output(text, system_prompt, MiniGraph)
    print(result)
    # MiniGraph(nodes=[MiniEntity(name='Apple', type='Organization'), ...])


if __name__ == "__main__":
    asyncio.run(main())
    if not flush_llm_call_capture():
        print("LLM call capture could not confirm delivery.")
