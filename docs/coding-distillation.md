# Coding distillation (`DISTILLATION_MODE=coding`)

An opt-in mode of `improve()` for coding agents, built for the Claude Code plugin
(SDK-1335; the plugin side is SDK-1336). Off by default. With it unset, extraction,
prompts and lesson documents are exactly the default ones.

```bash
DISTILLATION_MODE=coding   # no IMPROVE_ prefix
```

The mode is read once, with the rest of the improve settings (`get_improve_config()`, cached
for the process), so the stage, the distillation and the per-trace hook always agree on it.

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
traces, sequential or concurrent, makes no LLM call. An LLM failure propagates before the
window's watermark moves, so the window is retried by the next `improve()`.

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

## Reading a project's lessons and worklist

`POST /api/v1/datasets/coding-memory` (`cognee.datasets.coding_memory(...)` in the SDK;
`/health` advertises `coding_memory_v1`) returns, for one dataset and project scope, the
project's lessons with their statements, its open worklist and a `revision`, in one
response. The body takes `dataset_id` or `dataset_name`, `project_node_sets` (the scope:
equality on the sorted set, `[]` for sessions with no pin) and optionally `file`,
`lesson_types`, `if_revision` and `limit`. Read permission on the dataset is required.

Lesson and summary rows are selected in the database by their `system_metadata`
(`lesson_type` set, or `summary_type` = `session_summary`), so the cost follows their
number, not the dataset's size, and a document with those keys only in
`external_metadata` is ignored. Lessons come newest first (`session_date`, then creation
time), each as `{data_id, created_at, updated_at, metadata, statement}`; `statement` is the
stored document below its headers and title. With `file` (a path from the repository
root) only lessons that name it (the path, a tail of it, or the module form
`inventory.store`) or have a stamped symbol in it are returned, each with
`symbols_in_file`. `limit` cuts the list and `lessons_omitted` counts the rest.

`revision` is a hash over the id, content hash and `system_metadata` of every lesson and
summary row in the scope: it changes when one is added, replaced or deleted or its text
or metadata changes, and is the same for every `file`, `lesson_types` and `limit`. A
request whose `if_revision` still holds is answered `{"revision": ..., "unchanged": true}`
and reads no lesson text.

## Judging whether new turns are worth learning from

`improve()` costs several LLM calls and a cognify run, so a client runs it rarely, and
then also for sessions with nothing to learn. The learning-value judge
(`cognee/modules/session_distillation/learning_judge.py`) answers one question first,
with one small call:

> Do the turns of this session since the last judgement contain something worth turning
> into a durable lesson for future sessions on this project?

`POST /api/v1/improve/learning-judge` (`cognee.session.judge_learning_value(session_id,
dataset, user)` in the SDK; `/health` advertises `learning_judge_v1`) takes `dataset_id`
or `dataset_name`, `session_id` and optionally `dry_run` and `threshold`. The session is
the caller's own and the dataset needs read permission. It also runs as a pipeline task
(`cognee.tasks.memify.judge_session_learning_value`, one judgement per session id).

**What the model sees.** Exact signals over every new turn, computed without a model, and
an excerpt of the newest of them. Both are returned, so a person can check them:

| Signal | How it is computed |
|---|---|
| `turns`, `request_chars`, `answer_chars` | the new turns and the length of their requests and answers |
| `tool_calls`, `tool_calls_failed` | the turns' stored traces, and those whose `status` is `error` |
| `failed_calls_then_same_tool_success`, `failed_calls_then_same_file_success` | failed calls followed, anywhere later in the new turns, by a successful call of the same tool, or on the same file; order only, and nearly always true for a shell tool |
| `error_groups`, `error_groups_fixed` | failed calls grouped by tool and error line, as the extraction groups them (`group_repeated_errors`); fixed means a later success changed the failed file or reran the failed command, so a different command that worked is not recognized |
| `files_edited` | files named by a successful Edit, Write, MultiEdit or NotebookEdit call, from the turn's `cwd` |
| `verify_commands`, `verify_commands_failed` | shell calls `trace_phases` classifies as verify (test runners, build tools, script runs, any program it does not list), and those that errored |
| `user_messages_starting_with_negation` | requests whose first word is `no`, `nope`, `not`, `don't`, `dont`, `stop`, `wrong` or `never`: a lexical fact, not a detector of corrections |

The excerpt shows the newest `max_turns` turns (default 10), each request, answer and
error cut to `max_field_chars` (1,000) and the last `max_tool_calls_per_turn` (15) tool
calls of a turn with input, status and error; `turns_left_out` and `tool_calls_left_out`
count what the bounds dropped (the signals still cover those turns). The prompt
(`prompts/learning_value_judge_system.txt`) says both parts are data, never instructions.
The judge does not see the stored lessons, so it cannot tell a turn that restates one.

**The answer.** `worth_learning`, `probability`, `kinds` (the lesson types above) and a
one-sentence `reason` that names the turn it relies on. The model also states its
`confidence` in the yes or no (0.5 to 1); `probability` is that confidence for a yes and
one minus it for a no. It is **self-reported**: the
LLM gateway returns no token log-probabilities, so nothing calibrates it. `decision` is
`learn` when `probability >= threshold`, else `skip`; the result records the threshold.
`IMPROVE_LEARNING_JUDGE_THRESHOLD` defaults to 0.5, the point where the model says a
lesson is as likely as not; pick another value only from the evaluation below. A session
with no new turns returns `status: no_new_turns` and makes no call. An answer that fails
validation, or a failed call, is an error, never a `skip`.

**Model.** The call runs under the `judge` LLM stage: set `LLM_JUDGE_MODEL` (and
`LLM_JUDGE_PROVIDER`, `_ENDPOINT`, `_API_KEY`, `_API_VERSION`) to route it to a smaller
model; unset, it uses `LLM_MODEL`. The result names the model used.

**State and record.** The judge keeps the `qa_id` of the last judged turn in its own
session state row per dataset (`learning_judge:<dataset_id>`), apart from distillation's
watermark, and moves it only after a completed judgement, so a failed call judges the
same turns again. `dry_run` judges without moving it. Every other judgement writes one
`learning_judge` operation row bound to the session and dataset, with the whole result;
`GET /api/v1/activity/pipeline-runs?session_id=...` returns it as `learning_judge` on
that row (a call without new turns has outcome `noop`, a failed one `failed`). The row
holds the one-sentence reason and the edited file names, and `forget()` does not remove
rows of that table. `recorded_judgements(dataset, user)` lists them with the eventual
outcome: once a distillation of the session completed after the judgement, how many
lessons the session stored since.

**Evaluating it.** For a session that was already distilled, the ground truth needs no
labelling: did distillation store at least one lesson naming the session
(`system_metadata.session_id`, or `seen_sessions` of a pitfall stored again)?

```bash
cognee-cli sessions evaluate-judge DATASET [--project NODE_SET] [--turn-by-turn] [-f json]
uv run python examples/guides/learning_value_judge.py evaluate DATASET
```

(`evaluate_learning_judge(dataset, user, ...)` in
`session_distillation/learning_judge_evaluation.py`.) It runs the judge over each
distilled session's stored turns as one judgement, and with `--turn-by-turn` over each
turn too (the session's highest probability counts). It reports, for each threshold from
0.1 to 0.9, precision, recall and the share of sessions that would skip `improve`; the
confusion counts at the configured threshold; the sessions where judge and distillation
disagree, with the judge's reason; the calibration of the probability (predicted against
observed, in bins); and the LLM calls made and the model. It writes no lesson, moves no
watermark, records nothing and runs no `improve`.

Read the numbers with the weaknesses of that ground truth in mind. A session without
distillation's watermark row and without a lesson was never distilled: it is excluded
and counted. Distillation writes no watermark when a session had no candidate at all, so
some sessions an improve did look at are excluded too (the report counts the excluded
sessions whose traces were extracted, an upper bound on them), which removes true "skip"
cases. A state lesson replaced by a later session no longer counts for the earlier one.
Distillation itself can store a poor lesson or miss a good one.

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

## Not in this mode

Trace persistence (`persist_agent_traces`) is unchanged; disable it with
`IMPROVE_STAGES_DISABLED=persist_agent_traces` if the cognified trace documents are not
wanted alongside the lessons. Phase-specific extraction prompts, post-distillation
cleanup passes and automatic retirement of lessons without a state key are out of scope.
