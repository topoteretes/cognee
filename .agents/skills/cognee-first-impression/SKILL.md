---
name: cognee-first-impression
description: Use when someone is trying cognee for the first time or evaluating whether it fits their use case — "show me what cognee can do", "is cognee worth it", "demo cognee on my docs", "how is this better than RAG", "onboard me". Runs a short, honest hands-on tour on the user's own data (or a bundled sample) that demonstrates cognee's strong points, then reports what worked, what didn't, and where to go next.
---

# First impression: test cognee and show its value

Goal: in about 15 minutes, the user sees cognee answer their questions, sees *why*
it can (the graph, the sources), and leaves knowing whether it fits their case and
what to try next. You are the guide, not a salesperson: show real output, never
retouch it, and say plainly when a demo did not show an advantage.

## 0. Ground rules

- **Don't touch existing memory.** Put everything in one dataset,
  `cognee_first_look`, pass `datasets=["cognee_first_look"]` to every `recall()`,
  and clean up with `cognee.forget(dataset="cognee_first_look")`. Never run
  `forget(everything=True)` unless the user asks for it.
- **Show, don't summarize.** Paste each answer as returned. If an answer is wrong,
  vague, or identical to the baseline, say so.
- **Name the cost.** `remember()` makes several LLM calls per document, plus a
  self-improvement pass, and each
  answered `recall()` makes one or two. Tell the user before ingesting more than a
  handful of files.
- One script, run step by step. Write it outside the repo (a temp or scratch
  folder) and run it with the user's cognee environment.

## 1. Ask two questions (one message)

1. **What would you use cognee for?** Pick the closest path; it decides the data
   and the closing recommendation:
   - *Company brain*: docs, tickets, databases, connected across sources.
   - *Personal brain*: notes, email, meetings.
   - *Agent memory*: an LLM agent or coding agent that remembers across sessions.
2. **Your data or a sample?** Their own is far more convincing: a folder of
   5–30 related files (docs, notes, exports) where facts are spread across files.
   If they have none handy, use the sample in step 3.

Also ask for **3–5 real questions** they would want answered from that data,
ideally ones that need facts from more than one file. If they can't think of any,
read the data and propose some.

## 2. Preflight

Follow the `cognee-install` skill if cognee is not installed. Then check:

```bash
python -c "import cognee; print(cognee.__version__)"
```

and that `LLM_API_KEY` is set (`.env` in the working directory or exported).
Defaults need no services (SQLite, LanceDB, Ladybug, all local). Other providers:
`cognee-integrations` skill. If the key is missing, stop and ask; don't fall back
to a no-LLM run, because it can't show answers.

## 3. Ingest

```python
import asyncio
import uuid
import cognee
from cognee import SearchType

DATASET = "cognee_first_look"

def fresh():
    """A new session ID, so a recall sees no earlier turns."""
    return f"eval_{uuid.uuid4().hex[:8]}"

async def ingest(paths_or_texts):
    await cognee.remember(paths_or_texts, dataset_name=DATASET)
```

`remember()` accepts file paths, a directory, URLs, or raw strings, and runs the
whole pipeline: parse, chunk, extract entities and relationships into a graph,
embed, index, then a self-improvement pass (`improve()`). Time it and report the
time.

Pass `session_id=fresh()` to every `recall()` outside the session demo (step d).
Without a `session_id`, recalls on a dataset share one default session, and its
last turns go into the answer prompt: the RAG baseline would see cognee's answer
to the same question.

**Sample data** (use only when the user has none). Three short documents whose
facts only connect across documents:

```python
SAMPLE = [
    "Team directory. Priya Raman leads the Payments team. The Payments team owns "
    "the billing-api service. Tomás Ortega is the Payments on-call engineer in March 2026. "
    "Aisha Bello leads the Search team, which owns the search-indexer service.",
    "Incident report. On 14 March 2026 the billing-api service was down for 47 minutes. "
    "The root cause was an expired TLS certificate issued by CertNova. "
    "The fix was a manual certificate renewal.",
    "Vendor register. CertNova supplies TLS certificates under contract C-2291, "
    "which renews automatically each January. Lena Fischer in Procurement manages "
    "the CertNova contract.",
]
SAMPLE_QUESTIONS = [
    "Whose team was hit by the March 2026 outage, and who manages the contract "
    "with the vendor that caused it?",
    "Who should I talk to about stopping the billing-api certificate problem from happening again?",
]
```

## 4. The tour

Run these in order. For each one, show the output, then say in one or two
sentences what it demonstrates for *their* use case.

### a. Answers that join facts across documents

Ask each of the user's questions twice, as a graph-backed answer and as plain
vector RAG:

```python
for q in questions:
    # auto-routed, usually HYBRID_COMPLETION
    hybrid = await cognee.recall(q, datasets=[DATASET], session_id=fresh())
    rag = await cognee.recall(
        q, datasets=[DATASET], session_id=fresh(),
        query_type=SearchType.RAG_COMPLETION,
    )
    print("Q:", q, "\n  cognee:", hybrid[0].text, "\n  plain RAG:", rag[0].text)
```

Give a per-question verdict: better, same, or worse. Be honest about why: on a
tiny corpus, RAG retrieves every chunk anyway, so it often ties. The graph pulls
ahead when the answer is spread over many files, or when the question names an
entity that the relevant text never mentions directly. If every question ties,
say so, and suggest a larger or more interconnected dataset instead of claiming a
win.

### b. Where each answer came from

```python
r = await cognee.recall(
    questions[0], datasets=[DATASET], session_id=fresh(), include_references=True,
)
print(r[0].text)  # the answer plus an "Evidence" block: document, chunk, snippet
```

The value: answers are checkable, which matters for any team that has to trust
them.

### c. The graph behind the answer

```python
import os

path = os.path.abspath("cognee_first_look.html")
await cognee.visualize_graph(path, dataset=DATASET, query=questions[0])  # returns the HTML string
print(path)
```

This writes the entities and relationships around the question to a
self-contained HTML file. Open it for the user (`open <path>` on macOS) and point
out the chain the answer followed, for example *billing-api → incident →
CertNova → Lena Fischer* in the sample.

### d. Conversation memory (sessions)

```python
async def ask(q, session_id):
    r = await cognee.recall(
        q, datasets=[DATASET], session_id=session_id,
        query_type=SearchType.HYBRID_COMPLETION,
    )
    return r[0].text

chat = fresh()

print(await ask("Who leads the Search team?", chat))           # Aisha Bello
print(await ask("What service does her team own?", chat))     # search-indexer
print(await ask("What service does her team own?", fresh()))  # no history: a guess
```

In the same session, the earlier turns go into the answer prompt, so "her"
resolves to Aisha and the answer is search-indexer. The fresh session has two
team leads to choose from and no history, so its answer is a guess. Say
so even when the guess happens to be right. Use new session IDs on every run,
because session history persists. Pin `query_type` as shown: with `datasets` and
a `session_id` but no `query_type`, `recall()` also returns matching earlier
session Q&A first, as entries without `.text`. This is the headline demo for the agent-memory path. On the user's own
data, write a follow-up that only makes sense after the first question.

### e. Memory that updates

Add one new fact that touches existing entities, then ask about it:

```python
await cognee.remember(
    "In April 2026 Omar Haddad took over the CertNova contract from Lena Fischer.",
    dataset_name=DATASET,
)
r = await cognee.recall(
    "Who manages the CertNova contract now?", datasets=[DATASET], session_id=fresh(),
)
print(r[0].text)
```

The new text joins the existing graph without re-ingesting anything. Report the
answer as it came back. If it still names the old owner, say so and mention
`examples/guides/review_conflicts.py`, which reviews dated facts that replace
earlier ones (it needs `EDGE_EVIDENCE_ENABLED=true`).

### f. Forgetting

```python
await cognee.forget(dataset=DATASET)
```

Do this at the end, after asking whether the user wants to keep the dataset for
more questions. It shows that data can be removed cleanly, which matters for
privacy reviews.

## 5. Report

Close with a short report, in this shape:

- **What we ran:** data (files, size), ingest time, number of questions.
- **Scorecard:** one line per question — cognee answer quality, RAG baseline,
  verdict (better, same, worse).
- **What stood out:** the two or three demos that mattered most for their path.
- **Where it fell short:** wrong answers, ties, slow steps, setup friction. Leave
  nothing out.
- **Next step for their path:**
  - *Company brain*: `company-brain-company-qa` skill; connectors in
    `cognee-ingestion` and `cognee-community`.
  - *Personal brain*: `self-hosted-companion`, `personalized-email`,
    `google-workspace-memory` skills.
  - *Agent memory*: `examples/guides/agent_memory_quickstart.py`,
    `cognee-improve-sessions` and `multiagent-memory-setup` skills.
  - Shaping the graph for their domain: `cognee-custom-graph-models` skill.
  - Running it as a service: `cognee-server` / `cognee-docker` skills.

## Troubleshooting

- `recall()` returns one item with `status="memory_warming_up"`: the dataset is
  empty or `remember()` failed. Check the remember output before going on.
- Structured-output errors from the LLM: see the `cognee-integrations` skill for
  your provider's settings.
- Slow `recall()` calls: `AUTO_FEEDBACK=false` drops the extra analysis call per
  answer (see `cognee-performance`).
- Anything about search types or scopes: `cognee-recall` skill.
