# Cognee + Anthropic Enterprise: API Key Setup

Date: 2026-10-03

Configure cognee's knowledge graph to use Claude models from your
Anthropic Enterprise subscription.

## What You Need

A regular Anthropic API key (`sk-ant-api03-...`). Not an Admin API key,
not a Claude Code OAuth credential, not a Claude Desktop session token.

## Getting Your API Key

### Step 1: Log into the Anthropic Console

Go to [console.anthropic.com](https://console.anthropic.com) and sign in
with your enterprise account (e.g., `@atos.ai`).

### Step 2: Check Your Role

You need `developer` or `admin` to create API keys.

| Role | Can Create API Keys? |
|------|---------------------|
| `user` | No |
| `claude_code_user` | No |
| `developer` | Yes |
| `billing` | No |
| `admin` | Yes |

If you can't see the API Keys page, ask your org admin to either:
- Upgrade your role to `developer`, or
- Create a key and share it with you securely

### Step 3: Create the Key

1. Navigate to **Settings > API Keys**
2. Click **Create Key**
3. Name it something recognizable (e.g., `cognee-local-dev`)
4. Copy the key immediately — it won't be shown again

### Step 4: Workspace Scoping (Enterprise)

Enterprise accounts use **workspaces** to isolate billing and rate limits.
Keys are workspace-scoped: a key created in Workspace A uses Workspace A's
rate limits and cannot access Workspace B.

If your admin has set up workspaces, create the key inside the workspace
provisioned for your use. If unsure, ask your admin which workspace to use.

## Configuring cognee's .env

Set these three lines in your `.env` file (in the cognee repo root):

```bash
LLM_PROVIDER="anthropic"
LLM_MODEL="anthropic/claude-sonnet-5-5"
LLM_API_KEY="sk-ant-api03-your-key-here"
```

The `anthropic/` prefix on the model name is required — cognee uses LiteLLM
for routing, and LiteLLM uses this prefix to select the Anthropic provider.

### Available Models

Any current Claude model works. Common choices:

| Model | Model String | Input / Output Cost (per 1M tokens) | Best For |
|-------|-------------|--------------------------------------|----------|
| Opus 5.5 | `anthropic/claude-opus-5-5` | $15 / $75 | Highest quality extraction |
| Sonnet 5.5 | `anthropic/claude-sonnet-5-5` | $2 / $10 | Balanced quality and cost |
| Haiku 4.5 | `anthropic/claude-haiku-4-5` | $1 / $5 | High-volume, cost-sensitive |

For local development and iteration, Sonnet is the sweet spot. For
production ingestion of important documents, Opus produces richer graphs.

### Embedding Configuration

By default, cognee uses fastembed (local, free) for embeddings even when
an LLM key is set. This is usually fine. If you want Anthropic-powered
everything, you still need a separate embedding provider — Anthropic does
not offer an embeddings API. Options:

```bash
# Option A: Keep fastembed (default, free, local)
# No config needed — this is the default when LLM_API_KEY is set

# Option B: OpenAI embeddings (requires an OpenAI key)
EMBEDDING_PROVIDER="openai"
EMBEDDING_MODEL="openai/text-embedding-3-large"
EMBEDDING_DIMENSIONS=3072
EMBEDDING_API_KEY="sk-your-openai-key"
```

## What the API Key Unlocks

Without an LLM key, cognee falls back to GLiNER (local model, free) for
extraction and fastembed for embeddings. Functional, but limited.

With an Anthropic key:

| Feature | Without Key (GLiNER) | With Anthropic Key |
|---------|---------------------|-------------------|
| Entity extraction | Local NER, fixed label bank | LLM-powered, custom graph models |
| Relationship extraction | Pattern-based | LLM understands context and nuance |
| Text summaries | Deterministic (edge list) | LLM-generated natural language |
| `recall()` default | `CHUNKS` (vector only) | Auto-routed (hybrid by default) |
| Completion search types | Unavailable | `GRAPH_COMPLETION`, `HYBRID_COMPLETION`, etc. |
| Custom `graph_model` | Not supported | Full Pydantic model extraction |
| `improve()` stages | Session/trace persistence only | + agent context, distillation, global index |
| Contradiction detection | Unavailable | Opt-in (`CONTRADICTION_DETECTION=true`) |
| Auto feedback | Unavailable | Per-turn self-tuning (`AUTO_FEEDBACK=true`) |

## Cost Awareness

Cognee makes multiple LLM calls per `remember()`: extraction, summarization,
and optionally improvement and contradiction detection. Costs scale with
document volume, not query volume.

Rough estimates per `remember()` call on a single document:

| Document Size | ~Tokens In | ~Tokens Out | ~Cost (Sonnet 5.5) |
|--------------|-----------|------------|-------------------|
| 1 page | ~500 | ~200 | < $0.01 |
| 10 pages | ~5,000 | ~2,000 | ~$0.03 |
| 100 pages | ~50,000 | ~20,000 | ~$0.30 |

`recall()` costs are lower — typically one completion call per query.

### Controlling Costs

- Start with a small test set before bulk ingestion
- Use `cognify(dry_run=True)` to estimate token usage without LLM calls
- Use Haiku for extraction-heavy workloads: `LLM_MODEL="anthropic/claude-haiku-4-5"`
- Disable auto-feedback for read-heavy workloads: `AUTO_FEEDBACK=false`
- Disable self-improvement on remember: `IMPROVE_AUTO_ENABLED=false`

## Important: What This Key Is NOT

| Credential | Use |
|-----------|-----|
| Anthropic API key (`sk-ant-api03-...`) | **This one.** For cognee's `.env` |
| Admin API key (`sk-ant-admin-...`) | Org management only. Cannot send messages |
| Claude Code OAuth token | For Claude Code app. Cannot be used by cognee |
| Claude Desktop session | For Desktop app. Cannot be used by cognee |

The Admin API (`client.beta.organization.*`) can list and deactivate
existing API keys but **cannot create** them. Key creation is Console-only.

## Verification

After setting the key, verify it works:

```bash
# Quick test
cd /path/to/cognee
source .venv/bin/activate

python -c "
import asyncio, cognee

async def test():
    await cognee.remember('Anthropic makes Claude.')
    results = await cognee.recall('Who makes Claude?')
    for r in results:
        print(r.get('text', r))

asyncio.run(test())
"
```

If the key is invalid or expired, cognee raises an authentication error
from LiteLLM on the first LLM call inside `remember()`.

## MCP Clients

The LLM key belongs to the cognee server, never to an MCP client. Clients connect to the team
service through `cognee-mcp-launch` and hold only a Cognee API key. See
[integrations/README.md](integrations/README.md).
