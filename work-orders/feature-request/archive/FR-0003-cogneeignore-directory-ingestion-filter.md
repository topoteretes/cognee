---
name: FR-0003-cogneeignore-directory-ingestion-filter
primary: cognee/tasks/ingestion/resolve_data_directories.py
tests: cognee/tests/unit/tasks/ingestion/test_cogneeignore.py
skills: cognee-cli, ingestion
status: implemented
priority: Medium
sprint: Q4-2026
assignee: John Castano
completed_on: "2026-10-04"
completion_evidence: "cognee/tasks/ingestion/ignore.py; cognee/tests/unit/tasks/ingestion/test_cogneeignore.py + cognee/tests/cli_tests/cli_unit_tests/test_cli_ignore_flags.py (81 passed total in targeted run, 2026-10-05); tmp/tests/artifacts/evidence.txt; tmp/tests/artifacts/evidence.json; tmp/tests/artifacts/ingest_default.log; tmp/tests/artifacts/ingest_exclude_pdf.log; tmp/tests/artifacts/ingest_no_default_ignores.log"
workstream_action_item_ref:
---

# Feature Request: `.cogneeignore` and auto-skip for directory ingestion

**ID:** FR-0003
**Status:** Implemented
**Priority:** Medium
**Raised by:** Manual validation of the `securityReview` branch — directory ingestion of local filesystems produces `UnreadableFileContentError` for every file without a registered loader (`.DS_Store`, `.lock`, `.env`, etc.)
**Date:** 2026-10-02
**Target milestone:**
**Sprint:**
**Assignee:**

---

## Problem

When a user points `remember()` or `add()` at a local directory, `resolve_data_directories` walks every file via `rglob("*")` / `iterdir()` and hands each to the `LoaderEngine`. Files with no matching loader (`.DS_Store`, `Thumbs.db`, `*.pyc`, `.env`, lock files, archives) raise `UnreadableFileContentError`. The errors are non-fatal — ingestion continues — but they are noisy, undermine user confidence, and cannot be suppressed without switching from directory ingestion to explicit file lists.

There is no built-in ignore mechanism, no CLI flag, no SDK parameter, and no env var to filter files during directory walks.

A secondary problem: users who store the same content in multiple formats (e.g., `report.pdf` and `report.md`) will produce duplicate graph nodes because cognee deduplicates by raw content hash (byte-level), not by semantic equivalence across formats. There is no way to tell cognee "skip the PDFs, I have markdown copies" without switching to explicit file lists.

---

## Proposed Solution

### 1. Auto-skip files with no registered loader

During directory walks in `resolve_data_directories`, check each discovered file against `LoaderEngine.get_loader()` before appending it to the resolved list. Files with no registered loader are skipped with a debug-level log.

This eliminates the entire class of `UnreadableFileContentError` from directory ingestion with zero configuration.

### 2. Built-in default ignore patterns

The following patterns are always skipped during directory walks, even without a `.cogneeignore` file:

**OS junk:**
- `.DS_Store`
- `Thumbs.db`
- `desktop.ini`
- `._*` (macOS resource forks)

**Version control:**
- `.git/`

**Python/dev artifacts:**
- `__pycache__/`
- `*.pyc`
- `*.pyo`

**Environment/secrets:**
- `.env`
- `.env.*`

**Virtual environments:**
- `.venv/`
- `venv/`
- `node_modules/`

Built-in defaults are overridable via `!` negation in a `.cogneeignore` file (e.g., `!.env` forces inclusion).

### 3. `.cogneeignore` file (layered, gitignore syntax)

Two locations, layered (both apply, directory-level adds on top of global):

| Location | Scope | Purpose |
|---|---|---|
| `~/.cognee/.cogneeignore` | Global | Universal exclusions across all projects |
| `<ingested-directory>/.cogneeignore` | Per-directory | Project-specific exclusions |

**Syntax:** gitignore glob patterns — `#` comments, `*` wildcards, `**` recursive, `!` negation, directory markers with trailing `/`.

Example `.cogneeignore`:
```gitignore
# Skip drafts folder
drafts/

# Skip PDFs (markdown equivalents exist)
*.pdf

# But keep the annual report
!annual-report-2026.pdf

# Skip large media
*.mp4
*.wav
```

### 4. CLI and SDK inline parameters

**CLI:**
```bash
# Exclude patterns for this run
cognee-cli remember /path/to/docs --exclude "*.pdf" --exclude "drafts/"

# Disable built-in defaults
cognee-cli remember /path/to/docs --no-default-ignores
```

**SDK:**
```python
await cognee.remember("/path/to/docs", exclude=["*.pdf", "drafts/"])
await cognee.remember("/path/to/docs", use_default_ignores=False)
```

### 5. Precedence order (highest wins)

1. Inline `--exclude` / `exclude=`
2. Directory `.cogneeignore`
3. Global `~/.cognee/.cogneeignore`
4. Built-in defaults
5. Auto-skip (no registered loader)

### 6. Explicitly named files bypass all filters

```bash
# This works even though .env is in the built-in defaults
cognee-cli remember /path/to/project/.env
```

Files passed as explicit paths (not discovered via directory walk) are never filtered. The user pointed at a specific file — they want it ingested. This matches `git add` behavior.

### 7. Summary reporting

After a directory walk completes, one info-level summary line:

```
Skipped 4 files (2 no loader: .DS_Store, .lock; 2 .cogneeignore: *.pdf)
```

Each individual skip is logged at debug level with the full path and reason. If nothing was skipped, no line is emitted.

---

## Decisions (settled in planning)

| # | Decision | Rationale |
|---|---|---|
| D1 | Exclude-list model, not include-list | Include-list inverts the mental model and creates confusing interactions with `.cogneeignore`. Shell globs (`cognee-cli remember *.md`) already handle include-only use cases. |
| D2 | Auto-skip + `.cogneeignore` + built-in defaults (all three) | Auto-skip eliminates loader-miss errors with zero config. Built-in defaults handle universal junk. `.cogneeignore` handles project-specific needs like format dedup. |
| D3 | Layered global + directory `.cogneeignore` | Matches the `.gitignore` + `core.excludesFile` model. Well-understood, no surprises. |
| D4 | Explicitly named files bypass filters | Matches `git add` behavior. The intent signal is clear. |
| D5 | No `--include` flag in v1 | Keep v1 simple. Shell globs cover the use case. Consider for v2 if user demand materializes. |
| D6 | Built-in defaults are overridable via `!` negation | Users must be able to override any default for edge cases. |
| D7 | Lock files and archives excluded from built-in defaults | Lock files could be legitimately ingested for dependency analysis. Archives may gain loader support. Auto-skip (no loader) already handles archives. |

---

## Implementation

### Affected files

| File | Change |
|---|---|
| `cognee/tasks/ingestion/ignore.py` | **New.** Core filtering module: `.cogneeignore` parsing, built-in defaults, pattern matching, summary reporter. Pure logic, no side effects. |
| `cognee/tasks/ingestion/resolve_data_directories.py` | Add filter calls at lines 137–139 (recursive walk) and 142–144 (flat walk). New parameters: `exclude`, `use_default_ignores`. |
| `cognee/api/v1/add/add.py` | Thread `exclude` and `use_default_ignores` from `add()` to `resolve_data_directories`. |
| `cognee/api/v1/remember/remember.py` | Thread `exclude` and `use_default_ignores` from `remember()` to `add()`. |
| `cognee/cli/_cognee.py` or relevant CLI command | Add `--exclude` and `--no-default-ignores` flags. |
| `cognee/tests/unit/tasks/ingestion/test_cogneeignore.py` | **New.** Unit tests for the ignore module. |

### Files NOT affected

| File | Reason |
|---|---|
| `cognee/infrastructure/loaders/LoaderEngine.py` | No changes to loader registration or extension handling. |
| `cognee/infrastructure/loaders/core/*.py` | No changes to individual loaders. |
| `cognee/tasks/ingestion/ingest_data.py` | Filtered files never enter the pipeline. |
| `cognee/tasks/code_graph/code_repo.py` | Code-project paths already have their own skip logic. |

### Implementation notes for the `ignore.py` module

```
class CogneeIgnore:
    """Loads and evaluates ignore patterns from built-in defaults,
    global ~/.cognee/.cogneeignore, directory .cogneeignore, and
    inline exclude patterns.

    Pattern syntax follows gitignore conventions:
    - # comments
    - * single-segment wildcard
    - ** recursive wildcard
    - ! negation (overrides earlier match)
    - trailing / matches directories only
    """

    def __init__(
        self,
        ingestion_root: Path,
        exclude: list[str] | None = None,
        use_default_ignores: bool = True,
    ): ...

    def should_skip(self, file_path: Path) -> tuple[bool, str]:
        """Returns (should_skip, reason) for a discovered file.
        reason is one of: 'built-in', 'global-cogneeignore',
        'directory-cogneeignore', 'inline-exclude', 'no-loader'.
        """
        ...

    def summary(self) -> str | None:
        """Returns a one-line summary of skipped files, or None if
        nothing was skipped.
        """
        ...
```

The auto-skip (no registered loader) check requires access to `LoaderEngine`. To avoid a circular dependency, pass a callable `has_loader: Callable[[Path], bool]` into `CogneeIgnore` rather than importing the engine directly.

---

## Acceptance Criteria

- [x] Directory ingestion skips files matching built-in defaults (`.DS_Store`, `.git/`, `__pycache__/`, `*.pyc`, `.env`, `.env.*`, `.venv/`, `venv/`, `node_modules/`, `._*`, `Thumbs.db`, `desktop.ini`)
  - Evidence: `BUILT_IN_PATTERNS` at [cognee/tasks/ingestion/ignore.py](../../cognee/tasks/ingestion/ignore.py#L42); applied by `CogneeIgnore.__init__` at [ignore.py](../../cognee/tasks/ingestion/ignore.py#L183-L185). Tests: `test_built_in_defaults_skip` (every default, parametrized) at [test_cogneeignore.py](../../cognee/tests/unit/tasks/ingestion/test_cogneeignore.py#L172), `test_resolve_skips_built_ins_recursively` at [test_cogneeignore.py](../../cognee/tests/unit/tasks/ingestion/test_cogneeignore.py#L280).
- [x] Directory ingestion auto-skips files with no registered loader (debug-level log per file)
  - Evidence: no-loader check in `CogneeIgnore.should_skip` at [ignore.py](../../cognee/tasks/ingestion/ignore.py#L209-L210); loader probe `_has_registered_loader` (via `LoaderEngine.get_loader`) at [resolve_data_directories.py](../../cognee/tasks/ingestion/resolve_data_directories.py#L14); per-file debug log in `_record`. Tests: `test_auto_skip_when_no_loader` at [test_cogneeignore.py](../../cognee/tests/unit/tasks/ingestion/test_cogneeignore.py#L201), `test_auto_skip_drops_files_without_a_loader` at [test_cogneeignore.py](../../cognee/tests/unit/tasks/ingestion/test_cogneeignore.py#L353), `test_each_skip_is_logged_at_debug` at [test_cogneeignore.py](../../cognee/tests/unit/tasks/ingestion/test_cogneeignore.py#L218). Note: `guess_file_type` falls back to `text/plain`, so `LoaderEngine.get_loader` only returns `None` for content with a recognised, unsupported signature (e.g. zip); unreadable unknown files are what the built-in defaults cover.
- [x] `.cogneeignore` in the ingested directory is parsed and applied (gitignore glob syntax)
  - Evidence: directory file read at [ignore.py](../../cognee/tasks/ingestion/ignore.py#L177-L178); gitignore-to-regex translation `_glob_to_regex` at [ignore.py](../../cognee/tasks/ingestion/ignore.py#L88) and `_parse_rules` at [ignore.py](../../cognee/tasks/ingestion/ignore.py#L131). Tests: `test_pattern_matching` at [test_cogneeignore.py](../../cognee/tests/unit/tasks/ingestion/test_cogneeignore.py#L81), `test_directory_file_is_applied` at [test_cogneeignore.py](../../cognee/tests/unit/tasks/ingestion/test_cogneeignore.py#L111), `test_resolve_applies_cogneeignore_file` at [test_cogneeignore.py](../../cognee/tests/unit/tasks/ingestion/test_cogneeignore.py#L304).
- [x] `~/.cognee/.cogneeignore` is parsed and layered under the directory-level file
  - Evidence: global file read at [ignore.py](../../cognee/tasks/ingestion/ignore.py#L180); rule order built-in, global, directory, inline at [ignore.py](../../cognee/tasks/ingestion/ignore.py#L183-L187) (last match wins). Tests: `test_global_file_is_layered_under_directory_file` at [test_cogneeignore.py](../../cognee/tests/unit/tasks/ingestion/test_cogneeignore.py#L120), `test_inline_exclude_beats_directory_negation` at [test_cogneeignore.py](../../cognee/tests/unit/tasks/ingestion/test_cogneeignore.py#L132).
- [x] `!` negation in `.cogneeignore` overrides built-in defaults
  - Evidence: negation handled in `_ignored_by` at [ignore.py](../../cognee/tasks/ingestion/ignore.py#L191-L200). Tests: `test_directory_file_beats_built_in` at [test_cogneeignore.py](../../cognee/tests/unit/tasks/ingestion/test_cogneeignore.py#L139), `test_resolve_negation_forces_built_in_file_in` at [test_cogneeignore.py](../../cognee/tests/unit/tasks/ingestion/test_cogneeignore.py#L311).
- [x] Explicitly named files bypass all filters
  - Evidence: a file item takes the `elif local_path and local_path.is_file()` branch, which never builds a `CogneeIgnore`, at [resolve_data_directories.py](../../cognee/tasks/ingestion/resolve_data_directories.py#L241); S3 keys equal to the named path are kept in `_filter_s3_files` at [resolve_data_directories.py](../../cognee/tasks/ingestion/resolve_data_directories.py#L49). Tests: `test_explicitly_named_files_bypass_all_filters` at [test_cogneeignore.py](../../cognee/tests/unit/tasks/ingestion/test_cogneeignore.py#L345), `test_s3_file_named_directly_is_not_filtered` at [test_cogneeignore.py](../../cognee/tests/unit/tasks/ingestion/test_cogneeignore.py#L451).
- [x] `--exclude` CLI flag adds patterns for one run
  - Evidence: flag defined at [remember_command.py](../../cognee/cli/commands/remember_command.py#L83) and [add_command.py](../../cognee/cli/commands/add_command.py#L53); forwarded as `exclude=` at [remember_command.py](../../cognee/cli/commands/remember_command.py#L394) and [add_command.py](../../cognee/cli/commands/add_command.py#L93). Rejected in `--api-url` mode at [api_dispatch.py](../../cognee/cli/api_dispatch.py#L49-L53). Tests: `test_flags_are_parsed`, `test_add_command_passes_ignore_options`, `test_remember_command_passes_ignore_options`, `test_api_url_mode_rejects_ignore_flags` in [test_cli_ignore_flags.py](../../cognee/tests/cli_tests/cli_unit_tests/test_cli_ignore_flags.py).
- [x] `--no-default-ignores` CLI flag disables built-in defaults
  - Evidence: flag defined at [remember_command.py](../../cognee/cli/commands/remember_command.py#L92) and [add_command.py](../../cognee/cli/commands/add_command.py#L62); forwarded as `use_default_ignores=False` at [remember_command.py](../../cognee/cli/commands/remember_command.py#L396) and [add_command.py](../../cognee/cli/commands/add_command.py#L95). Tests: same CLI tests in [test_cli_ignore_flags.py](../../cognee/tests/cli_tests/cli_unit_tests/test_cli_ignore_flags.py); `test_use_default_ignores_false_disables_built_ins` at [test_cogneeignore.py](../../cognee/tests/unit/tasks/ingestion/test_cogneeignore.py#L184), `test_resolve_without_default_ignores` at [test_cogneeignore.py](../../cognee/tests/unit/tasks/ingestion/test_cogneeignore.py#L318).
- [x] `exclude=` and `use_default_ignores=` SDK parameters work in `remember()` and `add()`
  - Evidence: `add()` parameters at [add.py](../../cognee/api/v1/add/add.py#L57-L58), applied around every directory walk via `ingest_ignore_scope` at [add.py](../../cognee/api/v1/add/add.py#L322); `remember()` routes both kwargs to `add()` through `_ADD_ONLY` at [remember.py](../../cognee/api/v1/remember/remember.py#L142-L143) and `RememberKwargs` at [remember.py](../../cognee/api/v1/remember/remember.py#L97-L98). The scope reaches the pipeline's resolution points and the update-conflict check ([refuse_changed_existing_documents.py](../../cognee/tasks/ingestion/refuse_changed_existing_documents.py#L60)). Tests: `test_add_accepts_ignore_options`, `test_remember_routes_ignore_options_to_add_only` in [test_cli_ignore_flags.py](../../cognee/tests/cli_tests/cli_unit_tests/test_cli_ignore_flags.py); `test_resolve_uses_scoped_options` at [test_cogneeignore.py](../../cognee/tests/unit/tasks/ingestion/test_cogneeignore.py#L326), `test_update_check_lists_the_same_files_as_ingestion` at [test_cogneeignore.py](../../cognee/tests/unit/tasks/ingestion/test_cogneeignore.py#L378).
- [x] Info-level summary line after directory walk reports count + distinct extensions/patterns skipped
  - Evidence: `CogneeIgnore.summary` at [ignore.py](../../cognee/tasks/ingestion/ignore.py#L221); logged at info once per walk at [resolve_data_directories.py](../../cognee/tasks/ingestion/resolve_data_directories.py#L45). Tests: `test_summary_reports_count_and_distinct_reasons` at [test_cogneeignore.py](../../cognee/tests/unit/tasks/ingestion/test_cogneeignore.py#L236), `test_summary_line_is_logged_once_per_walk` at [test_cogneeignore.py](../../cognee/tests/unit/tasks/ingestion/test_cogneeignore.py#L362), `test_no_summary_when_nothing_is_skipped` at [test_cogneeignore.py](../../cognee/tests/unit/tasks/ingestion/test_cogneeignore.py#L371).
- [x] S3 directory walks apply the same filtering
  - Evidence: `_filter_s3_files` at [resolve_data_directories.py](../../cognee/tasks/ingestion/resolve_data_directories.py#L49) (built-ins, global file, `<prefix>/.cogneeignore`, inline patterns), called from the S3 branch of `resolve_data_directories`. The no-loader probe is skipped for S3 because it would need a download. Test: `test_s3_directory_walk_applies_the_same_filters` at [test_cogneeignore.py](../../cognee/tests/unit/tasks/ingestion/test_cogneeignore.py#L437).
- [x] Code-project paths (`detect_code_project`) are unaffected
  - Evidence: the `detect_code_project(local_path)` branch returns before any filtering at [resolve_data_directories.py](../../cognee/tasks/ingestion/resolve_data_directories.py#L224); it is unchanged. Regression coverage: [test_code_repo.py](../../cognee/tests/unit/tasks/code_graph/test_code_repo.py#L85) (`test_directory_with_project_resolves_to_repo_item_plus_documents` fails in an environment without `LLM_API_KEY` because `code_repo.py` then excludes the project's documents, logged as "No LLM API key configured"; the failure is in the code-project path, which this change does not touch).
- [x] No changes to `LoaderEngine`, loaders, or `ingest_data.py`
  - Evidence: `git diff --stat` touches none of `cognee/infrastructure/loaders/**` or `cognee/tasks/ingestion/ingest_data.py`; the loader engine is only called through `get_loader_engine().get_loader()` at [resolve_data_directories.py](../../cognee/tasks/ingestion/resolve_data_directories.py#L14-L22).

---

## Test Plan

- [x] Unit: pattern matching — wildcards, `**` recursive, negation, directory markers
  - Evidence: `test_pattern_matching` in [test_cogneeignore.py](../../cognee/tests/unit/tasks/ingestion/test_cogneeignore.py#L81).
- [x] Unit: layering — global + directory patterns merge correctly, precedence is correct
  - Evidence: `test_global_file_is_layered_under_directory_file`, `test_inline_exclude_beats_directory_negation` in [test_cogneeignore.py](../../cognee/tests/unit/tasks/ingestion/test_cogneeignore.py#L120).
- [x] Unit: built-in defaults skip `.DS_Store`, `__pycache__/`, `.env` in a temp directory
  - Evidence: `test_built_in_defaults_skip` and recursive walk coverage in [test_cogneeignore.py](../../cognee/tests/unit/tasks/ingestion/test_cogneeignore.py#L172).
- [x] Unit: `use_default_ignores=False` disables built-ins
  - Evidence: `test_use_default_ignores_false_disables_built_ins`, `test_resolve_without_default_ignores` in [test_cogneeignore.py](../../cognee/tests/unit/tasks/ingestion/test_cogneeignore.py#L184).
- [x] Unit: `exclude=["*.pdf"]` skips PDFs in a directory walk
  - Evidence: `test_resolve_applies_inline_exclude` in [test_cogneeignore.py](../../cognee/tests/unit/tasks/ingestion/test_cogneeignore.py#L297).
- [x] Unit: explicitly named files bypass all filters
  - Evidence: `test_explicitly_named_files_bypass_all_filters` in [test_cogneeignore.py](../../cognee/tests/unit/tasks/ingestion/test_cogneeignore.py#L345).
- [x] Unit: negation `!.env` overrides the built-in default
  - Evidence: `test_directory_file_beats_built_in` and `test_resolve_negation_forces_built_in_file_in` in [test_cogneeignore.py](../../cognee/tests/unit/tasks/ingestion/test_cogneeignore.py#L139).
- [x] Unit: auto-skip fires for files with no registered loader
  - Evidence: `test_auto_skip_when_no_loader` and `test_auto_skip_drops_files_without_a_loader` in [test_cogneeignore.py](../../cognee/tests/unit/tasks/ingestion/test_cogneeignore.py#L201).
- [x] Unit: summary log reports correct count and extensions
  - Evidence: `test_summary_reports_count_and_distinct_reasons` and `test_summary_line_is_logged_once_per_walk` in [test_cogneeignore.py](../../cognee/tests/unit/tasks/ingestion/test_cogneeignore.py#L236).
- [x] Integration: `remember("/path/to/dir")` with a `.cogneeignore` file produces no `UnreadableFileContentError`
  - Evidence: fixture ingest run shows clean default ingest and zero unreadable errors in [evidence.json](../../tmp/tests/artifacts/evidence.json) (`cognee-cli add (default)` has `unreadable_file_errors: 0`, exit code 0), with summary line in [ingest_default.log](../../tmp/tests/artifacts/ingest_default.log). This validates the same directory-resolution/filtering path used by `remember()` before cognify.
- [x] Integration: ingested file count matches expected count after filtering
  - Evidence: expected default-ingested set (`keep.md`, `keep.txt`, `notes.pdf`) is recorded as PASS in [evidence.txt](../../tmp/tests/artifacts/evidence.txt) and structured in [evidence.json](../../tmp/tests/artifacts/evidence.json).

---

## Out of Scope

- Cross-format semantic deduplication (PDF vs. markdown of same content)
- `--include` allowlist flag (v2 consideration)
- Changes to loader registration, supported extensions, or content hash dedup
- Archive extraction (`.zip`, `.tar.gz`)
- Recursive `.cogneeignore` files in subdirectories (v2 consideration — v1 reads only the root of the ingested directory)

---

## Cognee Supported File Types Reference

For implementers: the following file types have registered loaders in cognee. Files with extensions not on this list will be auto-skipped during directory walks.

| Loader | Extensions | Extra Required |
|---|---|---|
| text | `txt`, `md`, `json`, `xml`, `yaml`, `yml`, `log` | — |
| PDF (pypdf) | `pdf` | — |
| CSV | `csv` | — |
| image | `png`, `jpg`, `jpeg`, `gif`, `webp`, `tiff`, `bmp`, `heic`, `avif`, `ico`, `psd`, `cr2`, `dwg`, `xcf`, `jpe`, `jpx`, `apng`, `jxr` | — |
| audio | `mp3`, `wav`, `ogg`, `flac`, `aac`, `m4a`, `mid`, `amr`, `aiff` | — |
| video | `mp4`, `mov`, `mkv`, `avi`, `webm`, `m4v` | — |
| code | `py`, `go`, `ts`, `tsx`, `js`, `jsx`, `java`, `rs`, `rb`, `c`, `cpp`, `cc`, `cxx`, `cs`, `swift`, `kt`, `kts`, `scala`, `php`, `dart`, `vue`, `svelte`, `tf`, `hcl`, `proto`, `h`, `hh`, `hpp`, `fs`, `vb`, `rake` | — |
| HTML (BeautifulSoup) | `html` | `scraping` |
| Office (unstructured) | `docx`, `doc`, `xlsx`, `xls`, `pptx`, `ppt`, `odt`, `ods`, `odp`, `rtf`, `html`, `htm`, `eml`, `msg`, `epub` | `docs` |
| docling | broad set: office + PDF + email + LaTeX + markdown | `docling` / `docling-full` |
| PDF (advanced) | `pdf` | `docs` |
| CSV (dlt) | `csv` | `dlt` |

**Notes for common file types:**
- **PDF**: Supported out of the box via pypdf. No conversion to markdown needed.
- **Word (.docx/.doc)**: Requires the `docs` extra (`pip install "cognee[docs]"`). No conversion needed once installed.
- **PowerPoint (.pptx/.ppt)**: Requires the `docs` extra. No conversion needed once installed.
- **HTML**: Requires the `scraping` extra for BeautifulSoup loader. Also covered by the `docs` extra via unstructured.
- **Excel (.xlsx/.xls)**: Requires the `docs` extra.
- **Images**: Supported out of the box. Used for image-based knowledge extraction.
- **Code files**: Supported out of the box. Routed through the enola code graph pipeline.

---

## Design Rationale (grill-me session record)

The following decisions were reached through a structured interview session. This record is preserved for future implementers.

**Q1: Exclude-list, include-list, or both?**
Both. Auto-skip (implicit allowlist via loader registry) eliminates `.DS_Store`-class errors with zero config. `.cogneeignore` (explicit exclude-list) handles user-specific needs. Cross-format semantic dedup is out of scope.

**Q2: Where should `.cogneeignore` be resolved from?**
Layered: global `~/.cognee/.cogneeignore` + directory-level `<ingested-dir>/.cogneeignore`. Matches the `.gitignore` + `core.excludesFile` model.

**Q3: Should auto-skip be silent or report?**
Debug-level log per file + one info-level summary line after the walk completes. Discoverable when needed, quiet otherwise.

**Q4: What are the built-in defaults?**
OS junk (`.DS_Store`, `Thumbs.db`, `desktop.ini`, `._*`), `.git/`, Python artifacts (`__pycache__/`, `*.pyc`, `*.pyo`), secrets (`.env`, `.env.*`), environments (`.venv/`, `venv/`, `node_modules/`). Lock files and archives excluded from defaults — auto-skip handles the archive case.

**Q5: CLI and SDK API surface?**
`--exclude` and `--no-default-ignores` for v1. No `--include` — shell globs cover that use case. Keep v1 simple.

**Q6: Where in the codebase?**
New `cognee/tasks/ingestion/ignore.py` module. Filter applied in `resolve_data_directories` at the `rglob`/`iterdir` loops. No changes to `LoaderEngine`, loaders, or `ingest_data.py`.

**Q7: Should explicit files bypass filters?**
Yes. Matches `git add` behavior. Only directory-discovered files are filtered.
