"""Example: Running Cognee with Inference.net OpenAI-compatible LLM models.

Demonstrates knowledge graph ingestion (`remember`) and retrieval (`recall`)
using Inference.net's OpenAI-compatible endpoint (`https://api.inference.net/v1`)
via Cognee's custom LiteLLM provider configuration.

Supported live model IDs include:
- `openai/deepseek-v4.1-flash-1017` (default)
- `openai/glm-5.3`
- `openai/glm-5.3-flash`
- `openai/moonshotai/kimi-k3.1-pro`
- `openai/kimi-k3.1-pro-cyber`
- `openai/inference-net/schematron-v2-turbo`

Requires:
- `LLM_API_KEY`: your Inference.net API key (https://inference.net/dashboard/api-keys)
- `EMBEDDING_API_KEY` (or a local embedding provider such as Ollama or FastEmbed)

Run:
    export LLM_API_KEY=your_inference_net_api_key
    uv run python examples/guides/inference_net_example.py
"""

import asyncio
import os
import sys
import tempfile
from pathlib import Path

# Configure Inference.net as a custom OpenAI-compatible LLM provider before importing cognee
os.environ.setdefault("LLM_PROVIDER", "custom")
os.environ.setdefault("LLM_MODEL", "openai/deepseek-v4.1-flash-1017")
os.environ.setdefault("LLM_ENDPOINT", "https://api.inference.net/v1")
os.environ.setdefault("ENABLE_BACKEND_ACCESS_CONTROL", "false")
os.environ.setdefault("CACHING", "false")

_DATA_DIR = tempfile.mkdtemp(prefix="cognee_inference_net_example_")

import cognee  # noqa: E402
from cognee.infrastructure.llm.config import get_llm_config  # noqa: E402
from cognee.modules.search.types import SearchType  # noqa: E402

cognee.config.data_root_directory(str(Path(_DATA_DIR) / "data"))
cognee.config.system_root_directory(str(Path(_DATA_DIR) / "system"))


SAMPLE_DOCUMENTS = [
    "Inference.net serves open-weight LLMs through an OpenAI-compatible REST API at https://api.inference.net/v1.",
    "Cognee transforms text documents into a queryable knowledge graph and vector index.",
    "Combining Cognee with OpenAI-compatible endpoints enables graph-backed recall across custom model providers.",
]


async def main() -> None:
    if not os.environ.get("LLM_API_KEY"):
        print("Set LLM_API_KEY to your Inference.net API key before running this example.")
        sys.exit(1)

    await cognee.prune.prune_data()
    await cognee.prune.prune_system(metadata=True)

    llm_config = get_llm_config()
    print(f"Using LLM provider: {llm_config.llm_provider}")
    print(f"Using LLM model: {llm_config.llm_model}")
    print(f"Using LLM endpoint: {llm_config.llm_endpoint}")

    await cognee.remember(
        SAMPLE_DOCUMENTS,
        dataset_name="inference_net_demo",
        self_improvement=False,
    )

    query = "How does Inference.net integrate with Cognee?"
    results = await cognee.recall(
        query_text=query,
        query_type=SearchType.GRAPH_COMPLETION,
        datasets=["inference_net_demo"],
    )
    print(f"Query: {query}")
    for result in results:
        print(result)


if __name__ == "__main__":
    asyncio.run(main())
