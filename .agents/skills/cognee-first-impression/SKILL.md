---
name: cognee-first-impression
description: Use when someone is trying cognee for the first time or evaluating whether it fits their use case — "show me what cognee can do", "is cognee worth it", "demo cognee on my docs", "how is this better than RAG", "onboard me". Runs a short, honest hands-on tour on the user's own data (or a bundled sample) that demonstrates cognee's strong points, then reports what worked, what didn't, and where to go next.
---

# First impression: test cognee and show its value

Goal: in about 15 minutes, the user sees cognee answer their questions and sees why
cognee can answer them. The graph and the sources show the reason. At the end, the
user knows whether cognee fits their case and what to try next. You are the guide,
not a salesperson: show real output, never edit it, and say plainly when a demo did
not show an advantage.

## 0. Ground rules

- **Don't touch existing memory.** Put everything in one dataset,
  `cognee_first_look`, pass `datasets=["cognee_first_look"]` to every `recall()`,
  and clean up with `cognee.forget(dataset="cognee_first_look")`. Never run
  `forget(everything=True)` unless the user asks for it.
- **Show, don't summarize.** Paste each answer as `recall()` returned it. If an
  answer is wrong, vague, or identical to the baseline, say so.
- **Name the cost.** `remember()` makes several LLM calls for each document, plus
  the calls of a self-improvement pass. Each answered `recall()` makes one or two
  calls. Tell the user about the cost before you ingest more than a handful of files.
- **Use one script and run it step by step.** Write the script outside the repo, in
  a temp or scratch folder, and run it with the user's cognee environment.

## Prose rules

Apply these rules to every sentence you write for the user, during the tour and in
the report.

- Use established word combinations for the topic. Do not invent compressed labels by
  joining words together.
- When three or more nouns form a compound phrase, identify the main noun and express
  the relationships with "of", "for", "in" or a clause. Keep established technical
  terms intact.
- Put the subject and the main verb close together. Place long qualifications and
  parenthetical explanations after the main clause or in a separate sentence.
- Put objects close to their verbs, and descriptions close to the words they describe.
- Use "that", "which" or "whom" to introduce object relative clauses. Do not nest one
  relative clause inside another; express the inner clause as a separate statement.
- Use established verbs. When tempted to turn a noun into a new verb, write the action
  with an existing verb and its object.
- Describe what systems, objects and abstract concepts actually do. Replace references
  to their intentions, feelings or bodily actions with the specific behavior or effect.
- Do not remove connecting words or merge phrases only to reduce the word count. Keep
  the words that make grammatical relationships explicit.

## 1. Ask two questions (one message)

1. **What would you use cognee for?** Pick the closest path. The path determines
   which data you use and which next step you recommend at the end:
   - *Company brain*: docs, tickets and databases, connected across sources.
   - *Personal brain*: notes, email and meetings.
   - *Agent memory*: an LLM agent or coding agent that remembers across sessions.
2. **Your data or a sample?** The user's own data is far more convincing. A good
   choice is a folder of 5–30 related files (docs, notes or exports) in which facts
   are spread across files. If the user has no such folder at hand, use the sample
   in step 3.

Also ask for **3–5 real questions** that the user wants answered from that data.
Questions that need facts from more than one file work best. If the user can't
think of any, read the data and propose some.

## 2. Preflight

Follow the `cognee-install` skill if cognee is not installed. Then check the
installed version:

```bash
python -c "import cognee; print(cognee.__version__)"
```

Also check that `LLM_API_KEY` is set, either in `.env` in the working directory or
as an exported variable. The default databases (SQLite, LanceDB and Ladybug) run
locally, so the tour needs no other services. To use other providers, see the
`cognee-integrations` skill. If the key is missing, stop and ask for it. Do not run
cognee without an LLM, because a run without one cannot produce answers.

## 3. Ingest

```python
import asyncio
import uuid
import cognee
from cognee import SearchType

DATASET = "cognee_first_look"

def fresh():
    """Return a new session ID, so that recall() uses no earlier turns."""
    return f"eval_{uuid.uuid4().hex[:8]}"

async def ingest(paths_or_texts):
    await cognee.remember(paths_or_texts, dataset_name=DATASET)
```

`remember()` accepts file paths, a directory, URLs or raw strings. It runs the
whole pipeline: it parses and chunks the data, extracts entities and relationships
into a graph, embeds and indexes the text, and then runs a self-improvement pass
(`improve()`). Measure how long `remember()` takes and report the time.

Pass `session_id=fresh()` to every `recall()` outside the session demo in step d.
Without a `session_id`, all calls to `recall()` on a dataset share one default
session, and cognee adds the last turns of that session to the answer prompt. The
RAG baseline would then see cognee's answer to the same question.

**Sample data.** Use the sample only when the user has no data. It contains three
short documents, and their facts connect only across documents:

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

Run these steps in order. For each step, show the output. Then say in one or two
sentences what the step demonstrates for the user's use case.

### a. Answers that combine facts from several documents

Ask each of the user's questions twice: once with cognee's graph-based answer and
once with plain vector RAG.

```python
for q in questions:
    # recall() chooses the search type, usually HYBRID_COMPLETION
    hybrid = await cognee.recall(q, datasets=[DATASET], session_id=fresh())
    rag = await cognee.recall(
        q, datasets=[DATASET], session_id=fresh(),
        query_type=SearchType.RAG_COMPLETION,
    )
    print("Q:", q, "\n  cognee:", hybrid[0].text, "\n  plain RAG:", rag[0].text)
```

Give a verdict for each question: better, same or worse. Explain the reason
honestly. On a tiny corpus, RAG retrieves every chunk anyway, so the two answers
are often equally good. The graph gives better answers when the facts for an
answer are spread over many files. It also helps when the question names an
entity that the relevant text never mentions directly. If every question ends in
a tie, say so. Then suggest a larger dataset, or one with more connections between
files, instead of claiming a win.

### b. The source of each answer

```python
r = await cognee.recall(
    questions[0], datasets=[DATASET], session_id=fresh(), include_references=True,
)
print(r[0].text)  # the answer, followed by an "Evidence" block with document, chunk and snippet
```

This step shows that the user can check each answer against its sources. That
matters for any team that has to rely on the answers.

### c. The graph behind the answer

```python
import os

path = os.path.abspath("cognee_first_look.html")
await cognee.visualize_graph(path, dataset=DATASET, query=questions[0])  # returns the HTML string
print(path)
```

This code writes the entities and relationships around the question to a
self-contained HTML file. Open the file for the user (`open <path>` on macOS).
Point out the chain of relationships that connects the question to the answer.
In the sample, the chain is *billing-api → incident → CertNova → Lena Fischer*.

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

In the same session, cognee adds the earlier turns to the answer prompt. As a
result, "her" refers to Aisha, and the answer is search-indexer. The fresh session
has no history, and the data names two team leads, so its answer is a guess. Say
that the answer is a guess even when it happens to be right.

Use new session IDs on every run, because session history persists. Set
`query_type` as shown. Without `query_type`, a call to `recall()` with `datasets`
and a `session_id` also returns matching questions and answers from earlier in
the session. It returns them first, as entries without `.text`.

This demo matters most for the agent memory path. On the user's own data, write a
follow-up question that makes sense only after the first question.

### e. Memory that updates

Add one new fact that involves existing entities, then ask about it:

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

cognee adds the new fact to the existing graph without ingesting the earlier
documents again. Report the answer exactly as `recall()` returned it. If the answer
still names the old owner, say so. Then mention `examples/guides/review_conflicts.py`,
which reviews dated facts that replace earlier facts. That example needs
`EDGE_EVIDENCE_ENABLED=true`.

### f. Forgetting

```python
await cognee.forget(dataset=DATASET)
```

Run this step at the end. First ask whether the user wants to keep the dataset for
more questions. The step shows that cognee can remove data completely, which
matters for privacy reviews.

## 5. Report

Close with a short report in this shape:

- **What we ran:** the data (number of files and their size), the time that
  `remember()` took, and the number of questions.
- **Scorecard:** one line for each question, with the quality of cognee's answer,
  the quality of the RAG answer, and the verdict (better, same or worse).
- **What stood out:** the two or three demos that mattered most for the user's path.
- **Where it fell short:** wrong answers, ties, slow steps and problems during
  setup. Leave nothing out.
- **Next step for the user's path:**
  - *Company brain*: the `company-brain-company-qa` skill, and the connectors in
    the `cognee-ingestion` and `cognee-community` skills.
  - *Personal brain*: the `self-hosted-companion`, `personalized-email` and
    `google-workspace-memory` skills.
  - *Agent memory*: `examples/guides/agent_memory_quickstart.py`, and the
    `cognee-improve-sessions` and `multiagent-memory-setup` skills.
  - To shape the graph for the user's domain: the `cognee-custom-graph-models` skill.
  - To run cognee as a service: the `cognee-server` and `cognee-docker` skills.

## Troubleshooting

- `recall()` returns one item with `status="memory_warming_up"`: the dataset is
  empty, or `remember()` failed. Check the output of `remember()` before you go on.
- The LLM returns errors about structured output: see the `cognee-integrations`
  skill for the settings of your provider.
- Calls to `recall()` are slow: set `AUTO_FEEDBACK=false` to remove the extra
  analysis call that cognee makes for each answer (see `cognee-performance`).
- For questions about search types or scopes, see the `cognee-recall` skill.
