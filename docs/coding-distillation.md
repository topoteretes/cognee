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
`symbols` (the lesson's symbol stamps, see below; `[]` without any),
`project_node_sets` (the lesson's project scope: its node sets without the distillation's
own `session_learnings` ones, empty when the session pinned none; the listing does not
expose `Data.node_set`, so this is how the plugin filters lessons by repository),
`seen_sessions` and `seen_in_sessions`. The date, commit and branch come from the `context` of the Q&A
entry of the lesson's own turn when the plugin sends it as JSON (`{"cwd", "transcript_path", "date", "start_commit",
"end_commit", "branch"}`); without it the lesson is stored with empty values.

**Symbol stamps.** The same `context` JSON may carry `"symbols"`: the code symbols the
turn's edits touched, as the CODE `locate` operation returned them for the edited lines
(`code_query={"operation": "locate", "locations": [{"file", "start", "end"}]}`, see the
code-graph section of `docs/memory-internals.md`). Each stamp is `{"repo", "file", "name",
"kind", "body_hash"}`: four non-empty strings, and the body hash as a string or null. A
stamp taken since cognee stores enola's whole stamp also keeps `"id"`, `"symbol_kind"`,
`"inner_hash"`, `"decl_hash"`, `"cited_hash"` (strings) and `"cited_lines"` (an integer),
each when it has one; a stamp stored before has none of them and stays valid. Other keys
(`line`, `end_line`) are dropped. A `symbols` value of any other shape is read as no
stamps (`turn_symbols` in `cognee/infrastructure/session/coding_turns.py`). A lesson's
`symbols` are the stamps of every turn its candidates link to (the newest turn when they
link to none), oldest turn first, each stamp once; when the statement names files (`files`),
only the stamps in those files are kept, a named file and a stamp's file being the same when
they are equal or one ends with `/` plus the other. The stamps are metadata only: no LLM
sees them, and the document text, the row id and the replacement do not depend on them.
Passing a stored stamp back to `locate` as `symbols` tells what became of the symbol
(`current`, `rewritten`, `present`, `moved`, `gone` or `ambiguous`, enola's own statuses),
which is how a reader finds lessons about code that has changed since.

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

## Importing memory files

Projects already hold hand-written agent memory: `CLAUDE.md`, `CLAUDE.local.md`, `AGENTS.md`,
`GEMINI.md`, `.cursorrules`, `.cursor/rules/*.mdc`, `.github/copilot-instructions.md`,
`MEMORY.md` and notes under memory directories. `cognee.datasets.import_memory_files(...)`
(`POST /api/v1/datasets/memory-files`) takes the **content** of such files (the caller reads
them; the server needs no checkout), stores each statement as one coding lesson of the
project and stamps it onto the code it is about. It does not need `DISTILLATION_MODE=coding`.
Code: `cognee/modules/memory_files/`.

```python
result = await cognee.datasets.import_memory_files(
    dataset="my_memory",                      # where the lessons live (write permission)
    files=[{"path": "CLAUDE.md", "content": text}],   # path relative to the repository root
    project_node_sets=["repo:shop"],          # the lessons' project scope
    code_dataset="shop_code",                 # the code graph to stamp against (read permission)
    repo="shop",                              # only when the code dataset holds several repositories
    use_llm=True,
    max_candidates=5,
)
```

Over HTTP the same fields in camelCase or snake_case: `dataset` or `datasetId`, `files`,
`projectNodeSets`, `codeDataset` or `codeDatasetId`, `repo`, `useLlm`, `maxCandidates`. Without a
code dataset the lessons are stored unstamped: `files` are the paths the text names, there are
no anchors, and the report says `stamped: false`.

**1. Split** (`split.py`, no model). A bullet, a numbered item or a paragraph is one statement,
with the headings above it (`section`) and its line range. A leading `---` block (the front
matter of an `.mdc` rule) is metadata of the file. A fenced code block or a table is the
`context` of the statement before it in the same section, never a statement. A line ending in
`:` right before a list ("Never import these:") is the lead-in of the items below and is read
into each item's sentence. Dropped, each with a reason in the report: an `@path` import line
(`import`), a line of links only (`link_only`), a single word with no lead-in (`fragment`), a
code block or table with no statement before it (`code_block`, `table`).

**2. Research** (`anchors.py`, no model, no new index). For every statement, candidates in the
code graph with the evidence that produced each:

- `explicit_path`: a file path in the text (`mentioned_files`) that the graph holds, equal or
  ending with it; a directory written with `/` that is a module of the graph.
- `explicit_symbol`: a code-like token (a code span, `Name.member`, `name()`, `CamelCase`,
  `snake_case`, `a.b`, `a/b`, `a::b`) that names a symbol or module: its whole qualified name
  (`shop/orders/service.OrderService.place_order`, with `.`, `/` and `::` read alike), else
  the end of one from a separator on (`OrderService.place_order`, `place_order`).
- `searched`: the statement names no symbol, so its text is searched with the CODE `search`
  operation's own index (BM25 over names split into words, doc text and file paths, test code
  left out), inside the files the statement names, else inside the directory the memory
  file governs. The best `max_candidates` are kept.
- `scope`: the directory the memory file governs by where it lies (`shop/pricing/AGENTS.md`
  governs `shop/pricing`; `.cursor/rules`, `.github`, `.claude`, `docs` and `memory` do not
  count, the root is no scope) or by its `globs` front matter, and the file, module or symbol
  a heading above the statement names.

An explicit reference that names exactly one file, module or symbol is accepted as it is. A
name several symbols carry (`cancel`) is ambiguous: those that lie in a file the statement
names are accepted, and when it names none of their files all are candidates, marked
`ambiguous`. Searched candidates and symbols named by headings are only ever candidates. An
explicit reference the graph does not hold is recorded as `unresolved` and anchored to
nothing: a path whose extension the graph has files of, or a code span `Owner.member` whose
owner the graph holds. That is the reference that is likely out of date. A file of a kind
the graph has none of (`pyproject.toml`) is kept in `files` as written. A code span that
names nothing in the graph and has no owner there (`legacy_bulk_discount`, but also a
parameter, a command, a library function) cannot be told apart without reading it: it is
listed for the judge as an unknown name and never called unresolved by the research itself.
A code file from which enola read no fact (an empty `__init__.py`) is not in the graph and is
reported unresolved.

**3. Judge** (`judge.py`, prompt `prompts/coding/memory_file_judgement_system.txt`). One
structured call per 20 new or changed statements. The model sees each statement with its file,
section, context block, the anchors already accepted and its candidates (`c1`, `c2`, ...: kind,
qualified name, file, how it was found, doc text) and answers per statement: `usable` (a
lesson at all), `about_codebase`, `lesson_type` (the existing types) and `anchors`, ids of the
candidates the statement is about, and `missing_names`, those of the statement's unknown
names it uses as the name of code of this repository (they are recorded as `unresolved`).
The answer is held to the request: an id or a name that was not offered under that
statement is discarded, a statement judged not about the codebase keeps no
judged anchor, and no anchor is a normal answer (a commit-message rule is stored as a
convention without a stamp). A statement judged not usable is dropped and counted
(`not_a_lesson`). An answer that leaves a statement out fails the import before anything is
written (`MemoryFileJudgementError`). With `use_llm=False` there is no call: only accepted
anchors are kept, nothing is dropped as not a lesson, an unknown name is never unresolved,
and the type is read from the wording (`deterministic_lesson_type`): `constraint` (must,
never, always, only, do not, ...), else `pitfall` (breaks, fails, flaky, workaround, beware,
...), else `location` when the statement
names a place of the graph and says where something lives, else `convention`.

**4. Stamp.** Each chosen symbol gets the stamps session lessons store, built by the same
helper from the graph's own declarations (`turn_symbols` over what `locate` returns): `repo`,
`file`, `name`, `kind`, `body_hash`, and `id`, `symbol_kind`, `inner_hash`, `decl_hash` when
the graph has them. So `locate` with a lesson's `symbols` says `current`, `rewritten`, `moved`
or `gone` for an imported lesson as for a distilled one. Files, modules and scopes are anchors
without a stamp. Nothing is stamped for an unresolved reference.

**5. Store.** One document per statement in the lesson format, titled `# Project memory`, the
body being the sentence and its context block; node sets `session_learnings` plus the project
scope; the metadata below in `external_metadata` and `system_metadata`; then one `cognify` for
the batch. The rows are coding lessons in every sense of this document (`lessons_in_scope`
returns them), with `state_key` empty, so no replacement by key ever touches them.

The metadata: `lesson_type`, `state_key` (`""`), `session_id`, `session_date`, `git_commit`,
`git_branch` (all `""`), `files` (the files of the anchors, then the paths the text names that
the graph does not hold), `symbols` (the stamps), `project_node_sets`, and the import's own:
`source` (`"memory_file"`), `source_file` and `source_lines` (the first place), `sources`
(every place: `file`, `lines`, `section`), `statement` (the sentence), `context`,
`statement_key`, `content_hash`, `about_codebase` (null when the model was off), `anchors`
(each `kind`, `name`, `file`, `evidence`, `matched`, `ambiguous`, `stamp`), `unresolved` (each
`reference`, `kind`, `reason`), `ambiguous` (names several symbols carry of which none was
chosen, with the candidates) and `anchor_basis` (`code_dataset_id`, `repo`, `llm`).

**Identity and re-import.** A lesson is its statement: the row id is derived from the
dataset, the project scope and the sentence without case, spacing, `*`, backticks and closing
punctuation. Position, headings and the file are not part of it, so a statement that moves,
or that a second file repeats, stays one row; and an edited sentence is another statement:
the old lesson is removed and a new one stored (there is no way to tell an edit from a
removal and an addition without guessing, and a guess would carry stamps over to a sentence
that may say something else). The same sentence in two files, or twice in one, is one lesson
that lists every place in `sources`. Paraphrases are separate lessons, and two lessons that
contradict each other are both stored: the import does not merge or arbitrate.

An import touches only lessons it wrote (`system_metadata.source == "memory_file"`) in the
same project scope, and of those only the ones that stand in a file of the request:

- `unchanged`: same sentence, context and anchoring basis, same places. Nothing is written
  and no model is asked. The stamps stay those of the import that stored the lesson, which is
  what lets `locate` tell that the code changed since; re-importing never refreshes them.
- `relocated`: only the places changed (lines shifted, a heading renamed, another file says
  it too, or one no longer does). The row's metadata is rewritten through `add` with the same
  id and text (`incremental_loading` and `data_cache` off, or `add` would skip a row it has
  completed); the row keeps its cognify status, so nothing is re-embedded, and anchors and
  stamps stay.
- `replaced`: the context block, the wording inside one identity, or the anchoring basis
  changed (another code dataset or repository, the model switched on or off). The row is
  deleted and stored again under its id, researched and stamped anew.
- removed: the statement is in no file of the request that listed it and in no other file.
  A lesson a file outside the request still lists is kept, without the places it lost.

Removing and replacing go through `datasets.delete_data`, so they need delete permission; an
import that only stores needs write permission. The check runs before the first write. A
statement the model judged not a lesson has no row, so it is judged again by the next import.

**Report** (`MemoryFilesImportResult`): `files`, per file `found`, `stored`, `replaced`,
`relocated`, `unchanged`, `duplicates`, `removed` and `dropped` (`lines`, `text`, `reason`);
`lessons`, per lesson `id`, `status`, `lesson_type`, `statement`, `sources`, `files`, `anchors`,
`symbols`, `unresolved`, `ambiguous`; `removed` (`id`, `statement`, `sources`); `totals`;
`stamped`, `llm_enabled`, `llm_calls`.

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
