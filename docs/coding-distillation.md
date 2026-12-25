# Coding distillation

An opt-in mode of `improve()` for coding agents, built for the Claude Code plugin
(SDK-1335, plugin SDK-1336). Choose the mode for each call, even when the same
process handles both coding sessions and ordinary conversations.

```python
await cognee.improve(dataset="repo", session_ids=["edit-42"], distillation_mode="coding")
await cognee.improve(dataset="support", session_ids=["chat-7"], distillation_mode="default")
```

The mode applies to all sessions in that call. For direct lesson distillation,
`cognee.session.distill_session()` accepts the same argument. The HTTP improve
endpoint accepts `distillation_mode` or `distillationMode`, and the CLI accepts
`cognee-cli improve -d repo -s edit-42 --distillation-mode coding`.

When `remember()` starts automatic improvement, pass the mode on that call.
For example, a support chat can use ordinary distillation on a coding server.

```python
await cognee.remember(
    "I need help with my account.",
    dataset_name="support",
    session_id="chat-7",
    distillation_mode="default",
)
```

The HTTP form for `POST /api/v1/remember` accepts the same `distillation_mode`
field. Pass it on each write that might start improvement. If improvement is
disabled or deferred, the mode is not saved for a future run. With
`self_improvement=False`, pass the mode to the later explicit `improve()`.

When recording traces, pass the same mode on each `TraceEntry`. Coding mode
defers agent-context extraction until `improve()`. An improve call cannot undo
live extraction or replay entries already covered by a distillation watermark.

```python
await cognee.remember(
    cognee.TraceEntry(origin_function="Edit", distillation_mode="coding"),
    dataset_name="repo",
    session_id="edit-42",
)
```

Omitting the argument or passing `None` uses the process default on the machine
running the operation. With the variable unset, Cognee uses the default mode.
To make coding the process default, set this before starting Cognee.

```bash
DISTILLATION_MODE=coding   # no IMPROVE_ prefix
```

Explicit arguments leave the cached default unchanged and do not bind a mode to a session.
On a shared server, check `/openapi.json` for the `distillation_mode` remember
form field, `ImprovePayloadDTO.distillationMode` and `TraceEntry.distillation_mode`
before relying on overrides. Older servers
can ignore unknown fields. The `AUTO_FEEDBACK` setting remains independent.

The mode applies to every client of the server, not only to the one that asked for it.
`GET /health` reports it, together with automatic feedback analysis, so a client that joins
a shared server can tell its user how that server learns:

```json
"modes": {"distillation": "coding", "auto_feedback": false}
```

`distillation` is `coding` or `default`. A server older than this field leaves `modes` out.

## Why

The default agent-context extraction runs while the agent works: every ten traces, over a
window of at most forty, with trace lines that omit tool inputs (which file was edited,
which command ran) and nothing that says how the task ended. In coding sessions that
yields vague lessons, failures recorded without their fix, lowercased symbol names copied
from the graph glossary, and outdated project state accumulating across sessions.

## What changes

**Nothing happens mid-session.** The per-trace hooks are off. `improve()` (the
`extract_agent_context` stage) extracts the traces past the session's extraction
watermark, each paired with the *turn* it belongs to: the user request and the agent's
final answer it was made for. The plugin runs `improve()` at session end and on a
cooldown, so the pending traces usually span many turns; they are all extracted in one
pass, labelled per turn, so the number of LLM calls follows the amount of trace text, not
the number of turns. A backlog of more than 400 pending traces (improves that failed or
were off for a while) is walked oldest first in windows of 400, the watermark sealed after
each, so a failure in a later window never repeats an earlier one and no trace is skipped.
The stage no longer requires `AUTO_FEEDBACK`.

**The whole backlog runs inside `improve()`'s dataset lock.** In the default mode most
extraction happens mid-session, outside `improve()`, and the stage makes one LLM call over
at most 40 traces. Here the stage extracts every settled pending trace of the session in
one run: one LLM call per phase part and character chunk of each 400-trace window, in
order, each after a memory search of up to 30 s. `improve()` holds the dataset lock for
its whole run, so `add`, `cognify`, `remember`, `forget` and other improves on that dataset
wait longer the longer the session was. Nothing is lost; the cost is waiting. Each session
logs one line with the traces, windows and LLM calls it took and how long
(`Coding unit extraction: session '...' extracted traces=... windows=... llm_calls=...
seconds=...`), so the hold time is visible.

**Traces are paired to turns by time, not position**
(`cognee/infrastructure/session/coding_turns.py`). The plugin's Stop hook writes the
answer asynchronously, so the first traces of the next turn can land before it, and a
subagent left in the background keeps writing traces after the turn is over; the order
rows arrive in says nothing reliable. Instead every entry carries the moment of its event:
`QAEntry.time` (the turn's end) and `QAEntry.prompt_time` (its start), `TraceEntry.time`
(when the tool call finished), all stamped by the plugin on one clock, and by the server
at store time when a client sends none. A turn starts at its `prompt_time`, else at the
previous answer's time, and ends at its answer's time. A trace belongs to the latest turn
that had started when it happened (so a trace between one turn's answer and the next
turn's prompt is the earlier turn's late work), else to the first turn; a trace without a
time (a row from before the field existed) belongs to the newest turn, as every trace did
before. A trace newer than the last answer has no answer yet: it and everything stored
after it wait for the next `improve()`, which keeps the watermark a plain count.

**Traces are split into parts.** Each trace is classified without an LLM
(`cognee/infrastructure/session/trace_phases.py`): *explore* for read and search tools,
read-only shell and git commands and inline Python that only reads; *change* for edit and
write tools, shell redirects, file-modifying and state-changing git commands and inline
Python that writes a file (targets under `/dev/null`, `/tmp`, `/var/folders` or a
`$variable` are scratch and do not count); *verify* for test runners and build tools,
`python -m` and script runs, inline Python that imports a third-party package or runs a
subprocess, and any program not listed (the project's own CLI). A chained command is
split on unquoted `&&`, `||`, `;`, `|` and newlines and takes its strongest segment
(change > verify > explore); a read command that only filters piped output does not
count. Setup and control commands and other tools (TodoWrite, Task, MCP) inherit the
previous trace's phase. Consecutive traces of one phase form blocks, merged one step at a
time (smallest block into its smaller neighbour, taking the larger side's phase) until
every part has at least 5 traces and there are at most 4 parts (up to 120 traces, else
`ceil(n / 30)`). A unit under 5 traces is one part.

**The LLM sees the whole record.** One input per part (a part over 120,000 chars is cut
into trace chunks, every chunk repeating every section; a turn's header and FINAL MESSAGE
block count only in the chunks that show the turn, so the cut follows the trace text, not
the number of turns), in this order:

1. `EXISTING LESSONS`: the session's 40 newest candidates.
2. `LESSONS ALREADY IN MEMORY`: up to 8 stored lessons, 1,500 chars in all, from a vector
   search over a query built from the part's file paths, first error lines, commands and
   patterns; this session's lessons first, then the dataset's lessons of the same project
   (the session's pinned node set; repositories that share a dataset never see each other's
   lessons here, and a session with no pin sees the unscoped ones), without duplicates. The
   search has a 30 s timeout and is fail-open: when it fails, the section is left out.
3. `TRACES (part k of N, phase <phase>)`: a `-- turn k: <request> --` line opens each
   turn's traces, then one line per trace, `- <tool> <input> [<status>] | feedback | error | output`,
   with the tool input (repo-relative file path, the command, the search pattern, or the
   old/new snippets of an edit), errors and outputs cut at 600 chars. Every value is
   redacted with the rule failure lessons use before it is cut, so a secret cut short
   cannot slip past it.
4. `REPEATED ERRORS AND WHAT WORKED`: failed traces grouped by tool and normalized first
   error line, plus the last line of an error that has more than one (at least two
   failures, or one that something fixed). No error format is parsed. The first line is
   often generic (`Traceback (most recent call last):`, `Exit code 1`, a test runner's
   header) and the last one usually names the error (`KeyError: 'id'`), so the two together
   keep unrelated errors of one program in separate groups, each with its own fix and its
   own pitfall key. A last line that carries something of the run (a path, a duration)
   gives one error two groups: two similar lessons, never one replacing an unrelated one.
   What worked: for a failure on a file, the first
   later successful call that changed that file. For a shell failure, the first later
   success that runs the same command, flags and paths aside (`python a.py` after a failed
   `.venv/bin/python a.py -v`; `uv run ruff check .` never reruns `uv run pytest`; no
   runner is unwrapped, the command's non-flag words are compared), ends the search: the
   successful changes between the failure and that rerun are what worked; with none, a
   different command form is (`cat notes.txt` after a failed `cat -x notes.txt`); the
   identical command with nothing changed in between fixed nothing. The section shows the
   first 10 groups; the deterministic pitfall candidates cover every fixed group.
5. `FINAL MESSAGE`: for each turn the input covers, numbered as in `TRACES`, the request
   (1,200 chars) and the final answer (6,000 chars), redacted like the traces; the turn
   lines in `TRACES` are too.

Parts run in order so each sees the candidates of the earlier ones; up to 10 candidates per
call, each naming the turn it was learned in (`CodingAgentContextExtraction`; a number
outside the input's turns counts as its newest). Every stored candidate links that turn's
Q&A row (`SessionContextEntry.source_qa_ids`), which is how the distillation finds the
request and answer to judge it against. A `failure_lessons` candidate also links the errored
traces of its turn (`source_trace_ids`), the evidence the pitfall rule below looks for; one
from a turn with no errored trace links none. After the last part, each fixed error group stores
one deterministic `failure_lessons` candidate (confidence 0.9) that opens with its pitfall
key, linked to its failing trace's turn, so it survives the curator as a pitfall and
replaces its predecessor:

```
[state-key: pitfall:Edit:no-changes-to-make:py] Edit src/app.py 'foo' -> 'foo' failed with
"no changes to make: ..." → Bash python rewrite.py src/app.py
```

**Once per trace.** The extraction holds a per-(user, session) lock, reads the watermark
inside it and advances it past each window it extracted. A second trigger on the same
traces, sequential or concurrent, makes no LLM call. An LLM failure, or a lesson the session
cache does not store, propagates before the window's watermark moves, so the window is retried
by the next `improve()`.

**Coding prompts and typed lessons.** The `distill_sessions` stage uses the prompts under
`cognee/infrastructure/llm/prompts/coding/` (the default files are untouched) and typed
models. The candidates are batched six at a time in the order of their turns, and every
batch opens with the request and final answer of the turns its candidates were learned in
(a candidate that links no turn is judged against the newest one), so the call count is
the same as with one pinned turn while each candidate is judged against its own request
and answer. Batches of one turn all see the same final answer and tend to propose the same
headline fact, so when more than one batch proposes lessons, one more call names the
proposals that state the same fact (`find_duplicate_proposals`, prompt
`session_distillation_merge_system.txt`). Its input is the numbered working statements and
nothing else, and its answer is groups of numbers, so it stays small however long the session
was. The code then folds each group into one of its proposals, the last keyed one or else the
first, which keeps its statement and gains the members of the others
(`merge_duplicate_proposals`). The step can only remove a restatement: a proposal in no group
is untouched, a number the call got wrong is skipped, a group that spans two different keys
(a footprint and a pitfall) is left alone, and a failed call keeps every proposal. Each accepted lesson takes the date, commit and branch of its own turn (the
newest of its members' turns). The writer additionally gets `PROPOSED STATE KEY`, a glossary recased from
the session's own text (the graph stores `marktaskcommand`; the lesson says
`MarkTaskCommand`) and a compact STYLE line (statements of about 25 words). Evidence rules
then settle the type (`lesson_key`, the one rule the duplicate check's `proposal_key` uses
too): a lesson the writer typed `pitfall`, or left untyped (`other`) with no key of its
own, that is backed by a repeated-error candidate is a `pitfall` with that candidate's key;
a footprint, location or other typed lesson that only cites the candidate keeps its type
and key and does not take over the pitfall. A `pitfall` with no failed-trace candidate
behind it becomes a `change`; only `state` and `pitfall` lessons keep a state key. Every
type the rules change is logged.

## The lesson document

```
Lesson-Type: pitfall
State-Key: pitfall:Edit:no-changes-to-make:py
# Session learning (session claude_1234)

Edit on an unchanged string fails with "No changes to make" → rewrite the file with a script. (seen in 2 sessions)
```

- `Lesson-Type` is one of `location`, `pitfall`, `convention`, `constraint`, `change`,
  `state`, `other`.
- `State-Key` appears on state lessons (`test-baseline`, `footprint:<feature>`) and
  pitfalls (`pitfall:<tool>:<error-slug>[:<qualifier>]`, the slug taken from the
  first error line and, for an error of more than one line, ending in an 8-character hash
  of its last line (`exit-code-3f9a1c0b`), the qualifier being the file extension or the command's first word by
  its basename (`uv` for `uv run pytest`), never a path; each part and the whole key are
  bounded, and a candidate whose key would leave no room for its problem, error and fix is
  not stored).
- `(seen in N sessions)` appears on pitfalls only: the number of distinct sessions that
  stored the key in this project. Each row carries that list (`seen_sessions`), so the count
  survives the replacement of older rows and re-distilling a session keeps its number.

The document's `Data` row carries the same facts in `external_metadata`, which the dataset
listing exposes, and a copy in `system_metadata`. The replacement and the pitfall counts read
the `system_metadata` copy only: `external_metadata` is the user's free-form field, so a
document someone added with lesson keys of their own is never taken for a lesson. The facts: `lesson_type`, `state_key`, `session_id`, `session_date`, `git_commit`,
`git_branch`, `files` (file names the statement mentions, in their original casing),
`project_node_sets` (the lesson's project scope: its node sets without the distillation's
own `session_learnings` ones, empty when the session pinned none; the listing does not
expose `Data.node_set`, so this is how the plugin filters lessons by repository),
`seen_sessions` and `seen_in_sessions`. The date, commit and branch come from the `context` of the Q&A
entry of the lesson's own turn when the plugin sends it as JSON (`{"cwd", "transcript_path", "date", "start_commit",
"end_commit", "branch"}`); without it the lesson is stored with empty values.

**Replacement.** A state key names one lesson *per project*: the scope is the dataset's
coding lessons (rows whose metadata carries `lesson_type`, never a user's own documents)
with the same project node sets, meaning the row's node sets minus the distillation's own
`session_learnings` ones. The plugin pins one node set per repository, so two repositories
in one dataset keep separate `test-baseline` lessons, and a `node_name`-scoped recall still
finds its project's pitfalls. Once the new lessons are in the graph, the key's lessons in
that scope are reduced to the one with the newest `session_date`: normally the new lesson,
which deletes the older rows; when a later session already stored the key, the lesson of
the late-distilled older session is the one deleted. Without a date on both sides the
lesson stored last wins. Within one run, two accepted lessons with the same key store the
later one only (the candidates are curated in turn order). The replacement also runs when only the step after cognify failed
(`AfterRunHookError`), which is raised afterwards. Deleting needs delete permission on the
dataset, so coding mode requires it next to write permission before anything runs. A
re-distilled identical lesson has the same row id and is kept.

## Writer rules enforced in code

`already_known` never applies to a keyed lesson: a state lesson replaces the earlier one
with its key by definition, and a pitfall seen again is the recurrence its `(seen in N
sessions)` count exists for. When the writer still rejects one as known, the curator's
working statement is stored under the key, as the state lesson or as the pitfall its
repeated-error candidate names. A rejection is kept as the pitfall only when the writer
typed it `pitfall` (the writer types rejections too) or every member of the proposal is a
failed-trace candidate; any other rejection (a location that only cites the candidate,
typed or left `other`) stays rejected. The evidence rules above settle the lesson type after the
writer.

## The quality gate (SDK-2023)

`improve(checkout=...)` names the folder of the project's checkout on the machine that
runs the stages. When enola can read it (`cognee.tasks.code_graph.enola_serve`; a server
reads a caller's path only with `ACCEPT_LOCAL_FILE_PATH=true`), the run is held to the
quality gate in `cognee/modules/session_distillation/lesson_gate.py`. Without a checkout,
or when enola cannot read it, everything in this section is off and the run is as
described above. A caller's checkout inside cognee's own storage folders is refused.

Opening the gate reads the whole checkout (its Markdown files and the words of its code,
configuration and script files), so one `improve()` run opens it once, for every session
and for the `judge_stored_lessons` stage. Before the gate is used, cognee compares the
files with the ones enola's index was built from (path, size and change time) and waits for
a new index when they differ, so a function added a moment ago is known. A file that
changes again while that index is built is not waited for, because in a checkout where a
file changes all the time (the `db.sqlite3` of a running server) no index would match. The
lessons request does not wait for a new index (see `not_checked` below).

**Two parts.** The first is plain code (`LessonGate.check_statement`), run on every lesson
the writer accepted:

| Test | Reason when it fails |
|---|---|
| One sentence | `not_one_sentence` |
| Does not start with one capitalised word and a colon ("Solution:") | `starts_with_label` |
| Has a recorded source (the session and at least one turn its entries name) | `no_source` |
| Is not copied from the project's `CLAUDE.md`, `AGENTS.md` and READMEs | `copied_from_markdown` |
| Names a file or function enola finds, a name the project writes, a command, a test or a setting | `names_nothing` |

**The copy test** has two measures, and either one marks a lesson as copied. Stop words are
dropped first. (1) A stretch of one Markdown file, twice as long as the lesson (at least 10
words), holds 0.60 or more of the lesson's words by weight. A word weighs less the more
Markdown paragraphs hold it, so the project's name counts little. (2) The lesson repeats 7
words in a row from one file, outside code spans. The measure does not grow with the amount
of Markdown in the checkout. On this repository (73 Markdown files), 15 lessons learned
elsewhere score 0.16 to 0.38, 60 of 60 sentences copied from a file are caught, and 55 of 60
with every fifth word replaced.

**What counts as named.** A file or function enola finds gets a stamp. A name in backticks
that enola does not find still counts when the project writes it: the gate collects every
word of the checkout's code, configuration, script and CI files (not its Markdown), so
`pytest`, `ruff`, `DEBUG` and a dotted module such as `cognee.shared.logging_utils` count,
and a function that was deleted does not. A phrase in backticks with spaces counts when its
first word is in the files that say which commands the project runs (`pyproject.toml`,
`package.json`, `Makefile`, Dockerfiles, shell scripts, CI files), or when it holds a flag
or a path, so "`double check`" names nothing. A setting such as `ACCEPT_LOCAL_FILE_PATH`,
a flag, a path and a test id count by their form. A code-like word outside backticks
(snake_case, CamelCase) counts only when enola finds it, so "GitHub" names nothing. Known
misses: a tool the project's files never mention fails, and a name that lives on only in a
test or a comment passes.

The second part is judged by the writer call, which reads the gate's copy of
the prompts (`session_distillation_curator_gate_system.txt`,
`session_distillation_writer_gate_system.txt`): every lesson, state and pitfall lessons
included, is one instruction with a reason or the situation it applies to, and the writer
can reject with `not_an_instruction` or `no_reason_or_situation`. One statement is not
written by the writer: when the writer calls a keyed lesson `already_known`, the curator's
working statement is kept under its key (see above). Under the gate that statement gets one
more LLM call, the same judgement the `judge_stored_lessons` stage uses, and is stored only
when it passes.

**What a lesson carries.** `qa_ids`, the ids of the turns its entries name, oldest first
(always, also without the gate). An entry that names no turn adds none, so a lesson whose
entries name no turn has no recorded source and fails the gate with `no_source`. Under the gate also `gate_status: "passed"` and `stamps`:

- a function or class enola found once: `{"kind": "symbol", "id", "name", "file",
  "body_hash"}`, enola's own stamp;
- a name enola found several times, after narrowing to the files the lesson names:
  `{"kind": "symbol", "name"}`;
- a file: `{"kind": "file", "file", "content_hash"}`, with cognee's content hash, because
  enola has no stamp for a whole file. A moved file therefore reads as removed.

**The run report.** `DistillationResult.stored` and `.rejected` list the lessons of a run,
each rejection with its reason (the writer's or the gate's). The `distill_sessions` stage
gathers them in `StageResult.lessons` and on the improve row's `run_info`, and
`GET /api/v1/activity/pipeline-runs` returns them as `lessons` on improve rows of a dataset
the caller can read. The report holds lesson text, and `forget()` does not remove it from
that row.

**Stored lessons.** The `judge_stored_lessons` stage of `improve()` (stage 8 of 10; it
needs `session_ids`, coding distillation, a `checkout` and an LLM) puts each lesson of the
project that has no `gate_status` through both parts and marks its row `passed` or `failed`
with `gate_reason`. The project is the one the run's sessions are pinned to; a run whose
sessions are pinned to different projects skips the stage
(`sessions_of_several_projects`). A lesson stored before turns were recorded has its
session id as its source.

- The checkout must be the project's. When the dataset holds repositories that were added
  under the project's node sets, the checkout must be one of them, by its folder or by its
  git remote; otherwise the stage is skipped with `checkout_of_another_project`. A project
  with no repository in the dataset cannot be compared, and its checkout is taken as given.
- A verdict records what it was made against: `gate_checkout` and `gate_commit` (the
  checkout's `HEAD`). `names_nothing` and `copied_from_markdown` depend on the checkout, so
  a lesson that failed for one of them is judged again when the checkout or its commit is
  another one. Every other verdict is final.
- A failed lesson does not reach an agent: the lessons request leaves it out, and its
  memory (graph nodes, vector chunks, routing rows and index bucket) is deleted, so recall
  and search do not find it. Its row and text stay, for `includeFailed`, and so does its
  cognify status, so a later cognify of the dataset does not bring the memory back. The
  delete is not `forget()`: it leaves the cached session turns that used the lesson, since
  a verdict that depends on the checkout can be reversed. When a later judgement passes
  it, only that lesson is cognified again, and it is marked `passed` once that succeeded.

**First lessons are opt-in.** To learn from a local repository's guidance files,
set `extract_first_lessons` on the call that builds the repository. Omitting it or
passing `False` leaves first lessons off, even on a server with
`DISTILLATION_MODE=coding`. Existing coding-mode deployments must opt in to
continue generating and refreshing these lessons.

```python
await cognee.remember(
    "/path/to/repo",
    dataset_name="repo",
    codegraph_config={
        "treat_as_repository": True,
        "include_documents": False,
        "extract_first_lessons": True,
    },
)
await cognee.wait_for_background_tasks()
```

If you use `add()` and `cognify()` separately, pass
`codegraph_config={"extract_first_lessons": True}` to `cognify()`.
Over HTTP, send the same option in the `codegraph_config` JSON form field
on `POST /api/v1/remember` or in the JSON body on `POST /api/v1/cognify`.
The option applies only to repositories built in that call. It does not force
a rebuild of an unchanged repository or remove lessons when omitted.

The job sends guidance files to the configured LLM even when
`include_documents=False` skips ordinary document ingestion. It keeps the first
20 lessons per repository that pass the quality gate, in the writer's order.
The copy test does not apply to them.

- They are an operation of their own. The indexing starts them in the background and does
  not wait, so they can neither fail nor slow `cognify()`. A script that ends right after
  `cognify()` awaits `cognee.wait_for_background_tasks()`. They run with the server's own
  LLM configuration, not with an `llm_config` passed to that `cognify()` call. They
  cognify only their own lessons: another item of the dataset that is not cognified yet
  waits for the user's own `cognify()`.
- The files are the root `CLAUDE.md`, `AGENTS.md` and README, and the `CLAUDE.md` and
  `AGENTS.md` of the repository's own sub-folders. `vendor/` and `third_party/` folders, git
  submodules and files git ignores are not read. A repository the server cloned from a URL
  gets no first lessons, because even its root README is someone else's text.
- Each lesson records `source: "markdown_file"`, `source_repo` (the id of the repository's
  `code_repo` row), `source_file` and `source_hash` (cognee's content hash of that file), and
  the lessons request returns it with `origin: "markdown"`.
- A run is recorded as a `first_lessons` operation of the dataset. Its `run_info` holds the
  repository, the project, the hash of every file it read and the lessons it stored and
  rejected, or `skipped` with the reason it wrote nothing: `cloned_from_url`,
  `no_llm_configured` or `enola_unavailable`. `GET /api/v1/activity/pipeline-runs` returns
  the lessons as `lessons` on the run's row, as it does for an improve run. A failed
  run is recorded as failed and done again the next time the repository is indexed.
- The record and the lessons are kept per repository, so two repositories of one dataset
  keep their own lessons, also without a node set. With every hash unchanged a later run
  makes no LLM call and records nothing, also when the first run stored no lesson;
  otherwise only the lessons of a changed or removed file are replaced.
- The path of the repository comes from its own `code_repo` row, which was checked when the
  repository was added, so first lessons also run on a server that does not accept local
  paths from callers (`ACCEPT_LOCAL_FILE_PATH` unset or `false`).
- They run when the repository is indexed, so a change to a Markdown file alone is picked
  up the next time its code changes and it is added and cognified again.
- They need an LLM, a `code_repo` row and write permission on the
  dataset (the indexing run has it).

**Reading lessons.** `POST /api/v1/datasets/{dataset_id}/lessons`
(`cognee.datasets.lessons(...)`, capability `coding_lessons_v1` on `/health`) returns a
project's lessons and open to-do items in one answer:

- without `query`, the project's lessons, most used first; with `query`, the lessons
  nearest first, each with its `distance`: of every project (`projects: "all"`, the
  default), of this project only (`"own"`) or of the other projects only (`"others"`).
  `onlyUnstampedFromOtherProjects` leaves out the lessons of other projects that have a
  stamp, since they are about code this project does not have, and `maxDistance` leaves
  out the lessons farther from the query. `distance` is null for a lesson with no chunk in
  the vector store, which is every failed lesson, because its memory is deleted when it
  fails;
- `file` returns only the lessons with a stamp on that file (its path in the repository),
  and `limit` at most that many lessons, after ordering. Every option is off by default;
  `projects`, `onlyUnstampedFromOtherProjects` and `maxDistance` need a `query`;
- `stampedFiles` names the files that have a stamp of at least one lesson of the project
  (of a failed lesson only with `includeFailed`), each its path in the repository, sorted
  and not cut by `limit` or narrowed by a `query`. A `file` request returns a lesson only
  for these files, so a client that has the list asks for no other file. A `file` request
  selects the lessons stamped on that file in the database and reads nothing else: its
  answer has no `stampedFiles` and an empty `todoItems`;
- `origin` is `session` for a lesson learned in a session and `markdown` for a first
  lesson, so a client can label or leave out the repository's own text;
- each lesson has the `projectNodeSets` of its project, so a lesson of another project
  can be shown with its project, and `totalLessons` says how many lessons the answer would
  hold without `limit`;
- `gateStatus` is `passed`, `failed` or `unjudged`; failed lessons are left out unless
  `includeFailed`;
- with a `checkout` enola can read, each lesson of the project has its `stamps` with a
  `status` each, and one `stampStatus`: `unchanged` when every stamp is, otherwise the
  status of the first stamp that is neither unchanged nor `not_checked`: `changed`, `moved`
  (with `movedTo`), `removed` or `several_matches`; `not_checked` when there is no such
  stamp. The status is worked out on each request. A file's stamp is read from the file,
  so it is always current. A function's or a class's stamp is read from enola's index, and
  it is `not_checked` when the code's file changed after that index was built: the request
  then asks for a new index and does not wait for it, so the next request checks it.

The HTTP answer has camelCase keys and a schema in OpenAPI (`LessonsResponseDTO`); only
`metadata` keeps the keys of the stored metadata. `cognee.datasets.lessons(...)` returns the
same answer as a dict with snake_case keys. A dataset that does not exist or that the caller
may not read answers 403.

`POST /api/v1/datasets/{dataset_id}/lessons/use` (`cognee.datasets.increase_lesson_use`)
adds one use to each named lesson, under a row lock.

**To-do items.** The session summary's open items are stored on its row with the git branch
of the session's newest turn (`summary.py`). When a later session of the project is
summarised, the items other sessions left open are shown to the model and the ones it
finished are recorded under `closed_items` on that session's row, which is the record of who
closed an item and when. The lessons request returns the open items, of `gitBranch` when
given.

An item keeps its id while it is open. When a summary is published again, the model is
shown the items the session opened before and names the ones still open by number, so they
keep their id and text and a closure another session recorded still matches. A session that
works on an earlier session's item names it the same way and opens no second item for it.

Sessions with no pinned node set share the empty project, although they can belong to
unrelated repositories. Such a session is shown no items of other sessions, and the lessons
request returns no to-do items for an empty `projectNodeSets`.

## Not in this mode

Trace persistence (`persist_agent_traces`) is unchanged; disable it with
`IMPROVE_STAGES_DISABLED=persist_agent_traces` if the cognified trace documents are not
wanted alongside the lessons. Phase-specific extraction prompts, post-distillation
cleanup passes and automatic retirement of lessons without a state key are out of scope.
