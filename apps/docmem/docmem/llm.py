"""The OpenAI-compatible chat endpoint the user names: --api-base, --api-key, --model (or DOCMEM_API_BASE,
DOCMEM_API_KEY, DOCMEM_MODEL). Nothing here is written to disk.

``DOCMEM_CA_BUNDLE`` names a PEM file of certificate authorities to trust for these calls, for a server
behind a corporate TLS proxy whose certificate is not in the bundle the client ships with."""
import json
import os
import re

import cognee_egress


def openai_client(api_base: str, api_key: str | None, role: str):
    """An OpenAI client for ``api_base``, checked against the egress policy under ``role``."""
    from openai import OpenAI

    cognee_egress.check_url(api_base, role=role, method="POST")  # no-op without a policy
    http_client = None
    ca_bundle = os.environ.get("DOCMEM_CA_BUNDLE")
    if ca_bundle:
        import httpx

        if not os.path.isfile(ca_bundle):
            raise SystemExit(f"docmem: DOCMEM_CA_BUNDLE={ca_bundle} is not a file")
        http_client = httpx.Client(verify=ca_bundle)
    return OpenAI(base_url=api_base, api_key=api_key or os.environ.get("DOCMEM_API_KEY") or "none",
                  http_client=http_client)


class Chat:
    def __init__(self, api_base=None, api_key=None, model=None):
        self.api_base = api_base or os.environ.get("DOCMEM_API_BASE")
        self.model = model or os.environ.get("DOCMEM_MODEL")
        if not self.api_base or not self.model:
            raise SystemExit("docmem: answering needs --api-base and --model (or DOCMEM_API_BASE, DOCMEM_MODEL)")
        self.client = openai_client(self.api_base, api_key, role="llm")
        self.usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}

    def complete(self, system: str, user: str, max_tokens: int = 600) -> str:
        r = self.client.chat.completions.create(
            model=self.model, temperature=0, max_tokens=max_tokens,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        self.usage["calls"] += 1
        if r.usage:
            self.usage["prompt_tokens"] += r.usage.prompt_tokens or 0
            self.usage["completion_tokens"] += r.usage.completion_tokens or 0
        return (r.choices[0].message.content or "").strip()

    def complete_json(self, system: str, user: str, max_tokens: int = 400):
        text = self.complete(system, user, max_tokens)
        m = re.search(r"\{.*\}|\[.*\]", text, re.S)
        if not m:
            raise ValueError(f"the model did not answer with JSON: {text[:200]!r}")
        return json.loads(m.group(0))
