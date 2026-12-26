"""Exercise the installed OpenAI SDK against a local embeddings endpoint (SDK-2232).

Run with both locked and freshly resolved dependencies. An SDK upgrade can
reject Cognee's timeout before the first request reaches the server.
"""

import asyncio
import os
import subprocess
import sys
from importlib.metadata import version
from types import SimpleNamespace
from unittest.mock import patch

from aiohttp import test_utils, web


def test_openai_compatible_embeddings() -> None:
    """Start fresh because pytest's conftest imports Cognee before we can set the endpoint."""
    subprocess.run([sys.executable, __file__], check=True)


async def main() -> None:
    print(f"Checking openai_compatible with openai {version('openai')}")
    requests = []
    vectors = [[0.25, 0.75], [0.5, -0.5]]

    async def embeddings(request: web.Request) -> web.Response:
        requests.append(await request.json())
        return web.json_response(
            {
                "object": "list",
                "model": "local-embed",
                "data": [
                    {"object": "embedding", "index": i, "embedding": vector}
                    for i, vector in enumerate(vectors)
                ],
                "usage": {"prompt_tokens": 3, "total_tokens": 3},
            }
        )

    app = web.Application()
    app.router.add_post("/v1/embeddings", embeddings)
    async with test_utils.TestServer(app) as server:
        # A local .env takes precedence over process settings. Keep this request on loopback.
        for key in list(os.environ):
            if key.startswith(("LLM_", "EMBEDDING_", "OPENAI_")):
                del os.environ[key]
        endpoint = str(server.make_url("/v1/embeddings"))
        os.environ.update(
            PYTHON_DOTENV_DISABLED="1",
            COGNEE_LOG_FILE="false",
            LITELLM_LOCAL_MODEL_COST_MAP="True",
            NO_PROXY="127.0.0.1",
            EMBEDDING_PROVIDER="openai_compatible",
            EMBEDDING_ENDPOINT=endpoint,
            EMBEDDING_MODEL="local-embed",
            EMBEDDING_DIMENSIONS="2",
            EMBEDDING_API_KEY="local-test",
            MOCK_EMBEDDING="false",
            TELEMETRY_DISABLED="1",
        )
        from cognee.infrastructure.databases.vector.embeddings.get_embedding_engine import (
            get_embedding_engine,
        )
        from cognee.infrastructure.databases.vector.embeddings.OpenAICompatibleEmbeddingEngine import (
            OpenAICompatibleEmbeddingEngine,
        )

        # Avoid a tokenizer download. Keep the SDK client and its HTTP transport intact.
        tokenizer = SimpleNamespace(count_tokens=len, model_input_limit=None)
        with patch.object(OpenAICompatibleEmbeddingEngine, "get_tokenizer", return_value=tokenizer):
            engine = get_embedding_engine()
        assert isinstance(engine, OpenAICompatibleEmbeddingEngine)
        async with engine._client:
            assert engine.endpoint == endpoint
            result = await engine.embed_text(["first", "second"])

    assert len(requests) == 1, requests
    assert requests[0]["model"] == "local-embed", requests
    assert requests[0]["input"] == ["first", "second"], requests
    assert requests[0]["encoding_format"] == "float", requests
    assert result == vectors, result
    assert result.tokens == 3, result.tokens


if __name__ == "__main__":
    asyncio.run(main())
