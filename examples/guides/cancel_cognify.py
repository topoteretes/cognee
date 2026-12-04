"""Request cancellation of an existing background run on a Cognee API.

From a fresh macOS terminal, use your dataset's UUID:

    COGNEE_API_KEY="$(security find-generic-password -s cognee-team -a COGNEE_API_KEY -w)" \
      uv run examples/guides/cancel_cognify.py \
      --api-url http://127.0.0.1:8000 --dataset-id 01a2cec4-d5f0-55ca-8959-fac5b5eab6cf

Acceptance is not completion: monitor dataset status until the run is ERRORED
with CancelledPipelineRunError before retrying cognify. Foreground runs and runs
owned by another API process cannot be cancelled through this operation.
"""

import argparse
import asyncio
import json
import os
from uuid import UUID

import cognee


async def main(api_url: str, dataset_id: UUID) -> None:
    client = await cognee.serve(url=api_url, api_key=os.environ["COGNEE_API_KEY"])
    try:
        print(json.dumps(await cognee.cancel_cognify(dataset_id), indent=2))
    finally:
        await client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-url", required=True)
    parser.add_argument("--dataset-id", type=UUID, required=True)
    args = parser.parse_args()
    asyncio.run(main(args.api_url, args.dataset_id))
