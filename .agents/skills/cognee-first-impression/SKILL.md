---
name: cognee-first-impression
description: Use when someone is trying cognee for the first time or evaluating whether it fits their use case — "show me what cognee can do", "is cognee worth it", "demo cognee on my docs", "how is this better than RAG", "onboard me". Runs a short, honest hands-on tour on a bundled sample with known expected results, then reports what worked, what didn't, and where to go next, and offers a second round on the user's own data.
---

# First impression: test cognee and show its value

Goal: in about 15 minutes, the user sees cognee answer questions over a bundled
sample with known expected results, and sees why cognee can answer them. The graph
and the sources show the reason. At the end, the user knows whether cognee fits
their case and what to try next. You are the guide,
not a salesperson: show real output, never edit it, and say plainly when a demo did
not show an advantage.

## 0. Ground rules

- **Don't touch existing memory.** The tour uses two datasets of its own and
  passes the dataset to every `recall()`:
  - `cognee_first_look` holds only the sample. Step f always deletes it with
    `cognee.forget(dataset="cognee_first_look")`.
  - `cognee_first_look_own` holds the user's files from section 6. Delete it only
    when the user says they don't want to keep it.

  Never run `forget(everything=True)` unless the user asks for it.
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

## 1. Ask one question

The tour always runs on the bundled company-brain sample in step 3, with its fixed
questions. Every step has an expected result on the sample, so you can tell the
user what should happen and check that it did. Do not ask for the user's data or
questions before the tour. Section 6 asks whether the user wants to try their own
data. If the user has already named their data, say that the sample tour comes
first and their data follows in section 6.

Ask only: **What would you use cognee for?** The answer determines which demos you
stress and which next step you recommend at the end:

- *Company brain*: docs, tickets and databases, connected across sources.
- *Personal brain*: notes, email and meetings.
- *Agent memory*: an LLM agent or coding agent that remembers across sessions.

If the user says they don't know, or wants to skip the question, start the tour.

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

Then check whether an earlier tour left the sample dataset behind, for example
after a run that stopped before step f:

```python
existing = {d.name for d in await cognee.datasets.list_datasets()}
print("cognee_first_look" in existing)
```

If it exists, ask the user whether to delete it and start clean, or to stop. Do
not ingest the sample on top of it, because the expected results hold only for
the sample alone.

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

**Sample data.** Copy `sample_corpus.py` from this skill's folder into the scratch
folder, next to the script. The file describes a fictional company in 77 short
documents: 7 team directory entries, 10 vendor register entries and 60 incident
reports. Each tour question needs a chain of facts across documents, from an
incident to a service, then to the team and its lead. Plain RAG retrieves 15
chunks, and the many similar incident reports fill most of them, so RAG often
finds the incident but not the team entry.

```python
from sample_corpus import DOCS, QUESTIONS

questions = [item["question"] for item in QUESTIONS]
await ingest(DOCS)
```

Tell the user before you ingest: 77 short documents (about 15 KB), about one minute,
and a few hundred small LLM calls.

## 4. The tour

Run these steps in order. For each step, say what the expected result is and show
the output. Do not mark outputs as matching with ticks or a "match" column: a row
of ticks makes a loss look like a success. Mention the expected result again only
when the output differs from it, and then show the output unchanged. The expected results were observed with the default search
routing and model, so a change in either can change them. Then say in one or two
sentences what the step demonstrates for the user's use case.

### a. Answers that combine facts from several documents

Ask each question twice: once with cognee's graph-based answer and once with
plain vector RAG.

```python
EXPECTED = {item["question"]: item for item in QUESTIONS}

async def compare(questions, dataset):
    """Ask each question routed and as plain RAG; print the expected result if known."""
    for q in questions:
        # recall() chooses the search type: TEMPORAL for questions with a date,
        # otherwise usually HYBRID_COMPLETION
        routed = await cognee.recall(q, datasets=[dataset], session_id=fresh())
        rag = await cognee.recall(
            q, datasets=[dataset], session_id=fresh(),
            query_type=SearchType.RAG_COMPLETION,
        )
        print("Q:", q)
        print("  cognee:", routed[0].text, f"({routed[0].search_type})")
        print("  plain RAG:", rag[0].text)
        if q in EXPECTED:
            e = EXPECTED[q]
            print("  expected:", e["cognee"], "|", e["rag"], "|", e["verdict"])

await compare(questions, DATASET)
```

Section 6 reuses `compare()` with the user's questions, which have no expected
results.

Give a verdict for each question: better, same or worse. Explain the reason
honestly. When cognee wins, the reason is that plain RAG found the incident, but
its 15 chunks did not include the team entry that names the lead. cognee followed
the chain from the incident to the service, the team and the lead.

**Expected on the sample:** cognee is better on the first three questions, both
give the same answer on the fourth, and plain RAG is better on the fifth.
`QUESTIONS` holds the expected answer for each question. On the fifth question,
the incident report and the vendor register entry are both in RAG's chunks, so
RAG connects them. cognee finds the incident but not the contract manager. Report
this loss as plainly as the wins.

Tell the user that the sample is built to show the kind of question where cognee
helps: one chain of facts across documents, among many similar documents. Also
tell them that questions which need every matching record (such as "which teams
had outages caused by any of Lena Fischer's vendors?") failed for both cognee and
plain RAG in testing.

### b. The source of each answer

```python
r = await cognee.recall(
    questions[0], datasets=[DATASET], session_id=fresh(), include_references=True,
)
print(r[0].text)  # the answer, followed by an "Evidence" block with document, chunk and snippet
```

**Expected on the sample:** the evidence block cites the Checkout entry of the team
directory, which names Hana Sato. It also lists other team directory entries, and
in testing it did not list the incident report. Point out the Checkout entry, and
say plainly which documents the block lists.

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

**Expected on the sample:** the chain *Skyline DNS → incident → cart-service →
Checkout → Hana Sato*.

### d. Conversation memory (sessions)

```python
async def ask(q, session_id):
    r = await cognee.recall(
        q, datasets=[DATASET], session_id=session_id,
        query_type=SearchType.HYBRID_COMPLETION,
    )
    return r[0].text

chat = fresh()

print(await ask("Who leads the Identity team?", chat))           # Marco Bianchi
print(await ask("Who is the on-call engineer for his team?", chat))     # Sofia Lindqvist
print(await ask("Who is the on-call engineer for his team?", fresh()))  # no history: a guess
```

In the same session, cognee adds the earlier turns to the answer prompt. As a
result, "his team" refers to the Identity team, and the answer is Sofia Lindqvist.
The fresh session has no history, and the data names seven teams, so its answer
is a guess or a refusal. Say that the answer is a guess even when it happens to
be right.

Use new session IDs on every run, because session history persists. Set
`query_type` as shown. Without `query_type`, a call to `recall()` with `datasets`
and a `session_id` also returns matching questions and answers from earlier in
the session. It returns them first, as entries without `.text`.

**Expected on the sample:** Marco Bianchi, then Sofia Lindqvist, then a guess or a
refusal.

This demo matters most for the agent memory path.

### e. Memory that updates

Add one new fact that involves existing entities, then ask about it:

```python
await cognee.remember(
    "In October 2026 Omar Haddad took over the CertNova contract from Lena Fischer.",
    dataset_name=DATASET,
)
r = await cognee.recall(
    "Who manages the CertNova contract now?", datasets=[DATASET], session_id=fresh(),
)
print(r[0].text)
```

**Expected on the sample:** Omar Haddad.

cognee adds the new fact to the existing graph without ingesting the earlier
documents again. Report the answer exactly as `recall()` returned it. If the answer
still names the old owner, say so. Then mention `examples/guides/review_conflicts.py`,
which reviews dated facts that replace earlier facts. That example needs
`EDGE_EVIDENCE_ENABLED=true`.

### f. Forgetting

```python
await cognee.forget(dataset=DATASET)
```

Run this step at the end of the tour. The step shows that cognee can remove data
completely, which matters for privacy reviews.

## 5. Report

Close with a short report in this shape:

- **What we ran:** the company-brain sample, the time that `remember()` took, and
  the number of questions.
- **Scorecard:** for step a, one line for each question with cognee's answer, the
  RAG answer and the verdict (better, same or worse). For the other steps, one
  line each with the result. Add a line for any output that differed from its
  expected result.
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

## 6. Ask about the user's own data

After the report, ask: **"Do you want to try this with your own data?"** The
sample is built to show where cognee helps. The user's own data shows whether
cognee helps in their case. If the user agrees, ask for:

- Related files (docs, notes or exports) in which facts are spread across files:
  at least about 50 documents, or a few long ones. Explain why: plain RAG
  retrieves 15 chunks, and a chunk is often a whole file. A corpus that fits into
  one retrieval gives RAG every fact, so the comparison ends in a tie by
  construction.
- 3–5 real questions that the user wants answered from that data. Questions that
  need facts from more than one file work best. If the user can't think of any,
  read the data and propose some.

If the user only has a smaller folder, run the round anyway, but say before the
comparison that a tie is expected and why.

Name the cost before you ingest (see section 0). Ingest the files into their own
dataset, never into `cognee_first_look`, and run the comparison and the sources
step against it:

```python
OWN_DATASET = "cognee_first_look_own"

await cognee.remember(user_paths, dataset_name=OWN_DATASET)
await compare(user_questions, OWN_DATASET)
r = await cognee.recall(
    user_questions[0], datasets=[OWN_DATASET], session_id=fresh(),
    include_references=True,
)
print(r[0].text)
```

Give a verdict for each question. There are no expected results for this round,
so report each answer as `recall()` returned it. If every question ends in a tie,
say so, and suggest a larger dataset or one with more connections between files.
Ask whether the user wants to keep `cognee_first_look_own`. If they don't, delete
it with `cognee.forget(dataset=OWN_DATASET)`.

## Troubleshooting

- `recall()` returns one item with `status="memory_warming_up"`: the dataset is
  empty, or `remember()` failed. Check the output of `remember()` before you go on.
- The LLM returns errors about structured output: see the `cognee-integrations`
  skill for the settings of your provider.
- Calls to `recall()` are slow: set `AUTO_FEEDBACK=false` to remove the extra
  analysis call that cognee makes for each answer (see `cognee-performance`).
- For questions about search types or scopes, see the `cognee-recall` skill.
