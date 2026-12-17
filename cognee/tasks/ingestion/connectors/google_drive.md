# Google Drive SDK connector

A Google Drive data-source connector for [cognee](https://github.com/topoteretes/cognee):
sync a Drive folder (Docs, Sheets, Slides, Office files including legacy `.doc`/`.xls`/`.ppt`,
PDFs and plain text) into memory — incrementally, with forget-on-delete.

It exposes a `dlt` source you hand to `cognee.remember(...)`, reusing cognee's existing DLT
ingestion path. Files are ingested as **documents** (routed through normal chunking + LLM graph
extraction) via cognee's self-describing content-column mechanism.

## Requirements

Bundled with the Cognee SDK, including table-scoped document cleanup and deletion
of the final document. No separate connector package is required.

## Install

```bash
uv pip install "cognee[google-drive]"
# or, from this monorepo:
uv sync --extra google-drive
```

Office files need a document loader, the `docling` extra (`pip install "cognee[docling]"`,
Docling 2.116 or newer). The legacy binary formats `.doc`, `.xls` and `.ppt`, and `.rtf`,
are first converted to Open XML by LibreOffice, so they also need `soffice` or `libreoffice`
on PATH, or the macOS application in `/Applications` (on Debian or Ubuntu:
`libreoffice-writer libreoffice-calc libreoffice-impress`).
Python extras do not install system packages. Restart the process after installing a Python
extra so the loader registry is rebuilt; LibreOffice is looked up on every sync and needs
no restart.

## Usage

```python
import cognee
from cognee.tasks.ingestion.connectors import google_drive_source

await cognee.remember(
    google_drive_source(folder_id="<folder id from the Drive URL>"),
    dataset_name="my_drive_folder",
    primary_key="id",
    write_disposition="merge",  # incremental upsert by file id
    max_rows_per_table=0,  # folders often exceed the default 50-row cap
)

answer = await cognee.search(
    query_text="Summarize the design docs in the shared folder.",
    query_type=cognee.SearchType.GRAPH_COMPLETION,
    datasets=["my_drive_folder"],
)
```

See `examples/guides/google_drive.py` for the full flow.

### Host-managed access tokens

For a long-running sync with a host-supplied token, pass its expiry and a synchronous
renewal callback to `build_drive_service_from_access_token`. The callback takes the access
token the client used and returns `(access_token, expires_at)`, with a UTC datetime (a host
serving several clients can return the token another one already renewed). `expires_at` is
required on the client too, and a callback without it is a `ValueError`. Google's
transport invokes it during requests once the token has expired, or when Drive answers
401 (a host that returns the same token then ends the run as an auth failure).
The host keeps refresh secrets and checks that the connection is still authorized.
The callback raises `TokenRenewalError` if it cannot supply a token. Pass
`retryable=True` for temporary failures such as a timeout or HTTP 503. Other exception
types fail the individual file being read.

```python
from cognee.tasks.ingestion.connectors.google_drive import build_drive_service_from_access_token


def service_factory():
    return build_drive_service_from_access_token(
        access_token,
        expires_at=expires_at,
        refresh_access_token=renew_access_token,
    )


source = google_drive_source(
    folder_id=folder_id,
    resource_name=resource_name,
    service_factory=service_factory,
)
```

Worker clients call the same callback, so the host must serialize renewal and share the
replacement token. A token without a callback cannot renew during ingestion.
The built-in SDK sync also renews a rejected token during shared drive discovery and
repeats the rejected page once. A second rejection stops discovery before any folder
is ingested or retired.

## Upgrading format support

Each folder records a `format_version` alongside its Changes cursor in DLT state. On the
first sync after upgrading from an older connector, it scans the selected folder again to
discover unchanged files that the old connector skipped: Slides and Office files (version 1)
and the legacy `.doc`, `.xls` and `.ppt` (version 2).
The resource name, document IDs and staging table stay the same. No reset or reconnect is
needed. A later expansion of supported formats increments `FORMAT_SUPPORT_VERSION`.

The scan reuses recorded successful `modifiedTime` values, downloading only files without
a matching successful version. SDK 1.6.5 did not record those versions, so its first upgrade
scan downloads existing supported files too; unchanged rows retain their content-based IDs.
The new format version, the cursor and the set of formats that could be read are recorded
only when the scan completes without a transient failure. A rate limit or auth interruption
retains partial progress and does not delete files absent from the incomplete listing. An
extraction or load failure uses DLT's existing rollback/retry mechanism.

A file whose format has no registered loader, or a legacy `.doc`, `.xls` or `.ppt` or an
`.rtf` without LibreOffice, is skipped without a download and counted as
`failed_loader_unavailable`; it
does not hold the cursor or the upgrade marker. The folder records which of the formats above
could be read when it was scanned. When a sync finds that one which could not be read now can,
for instance after `cognee[docling]` or LibreOffice was installed, it scans the folder once
more and reads the files it skipped, reusing successful versions. A format that nothing
installed can read therefore never keeps the folder in full-scan mode. Unsupported formats
and permanently unreadable files do not prevent the upgrade either.

A file whose loader is registered but fails because one of its dependencies cannot be
imported is reported the same way, and installing the dependency registers nothing new. A
folder with such files therefore also records a hash of the installed packages (names and
versions). When a sync finds it changed, the folder is scanned once more: the failed files
have no stored version, so they are read again, and every other file is skipped by its
version, which costs one folder listing. A folder with no such files stores no hash, so a
package change costs it nothing.

A file the loader fails on for any other reason, such as a corrupt or password protected
`.doc` or `.docx`, is a transient failure: neither loader tells such a failure from a passing
one by exception type. It holds the cursor and the upgrade marker, so while that file exists
the folder is listed in full on every sync and that file is downloaded again. Healthy files
still load and existing content is retained. Docling converts legacy files with an isolated
temporary LibreOffice profile per conversion, so concurrent workers do not share a profile
lock. LibreOffice rewrites legacy files as Open XML
before parsing, which can change formatting and formula values: the connector ingests
extracted text, not a formula-preserving copy.

## How sync + forget-on-delete work

Deletion propagation requires a successful foreground sync (the default).
`cognee.add(..., run_in_background=True)` skips orphan cleanup to preserve existing
memory if the detached ingestion fails. To purge deletions already staged by a
background run, the affected source tables must be loaded again in the foreground;
a no-change incremental retry alone does not guarantee reconciliation.

Incremental sync uses the Drive Changes API page token (persisted in dlt's per-resource state):
the first run captures a start token + does a full folder listing; later runs emit only
added/changed files plus hard-delete tombstones for removed/trashed files. Deletes are emitted
with the `_deleted` hard-delete marker; dlt drops them on `merge` and cognee's `orphan_cleanup`
purges them from the graph, vector, and relational stores. Google Docs/Sheets export to
text/CSV, PDFs are parsed with cognee's core `pypdf`, and text files download as-is (the formats
are listed below). A PDF that pypdf cannot read (password protected or corrupt) is counted as
`failed_unreadable`; the other ways a file can fail are in the table below.

Every run fetches file content on `max_workers` threads (default 8, env
`GOOGLE_DRIVE_MAX_WORKERS`), each with its own Drive client, and retries rate-limit and server
errors with backoff. The sync state also records each fetched file's `modifiedTime`, so when a
run ends with a failed file (the Changes cursor is then not advanced, unless the failure is one
that a rerun cannot cure, see below) the next run downloads
only the failed and the changed files, not the whole folder again. A host that passes its own
`service` gets sequential fetching; pass `service_factory` (a callable returning a fresh
client) to parallelise.

## NUL characters in documents

PostgreSQL rejects NUL (`U+0000`) in text, so one document with it fails the load of its whole
DLT package. `ingest_dlt_source` removes NUL from every row of every document connector before
staging, with the rule the graph and vector writes already use (`sanitize_relational_payload`),
so the text around the character is kept and the file ID is preserved. The document is not
counted as skipped or failed. A document that held only NUL is staged with empty text.

A document with NUL that was staged before this fix is handled by the store that held it.
On PostgreSQL it was never stored: its load failed together with its neighbours, and an
ordinary sync keeps failing until the pending package is aborted (see below). On SQLite it was
stored with the NUL and keeps that text until it is extracted again (it changes in Drive, or
the folder is fully re-synced). The cleaned text then has a new content hash, so the document
is re-ingested like any edited one.

## Which files are not ingested, and how each is reported

There is no file size limit by default. A download is streamed to a temporary file, so memory
depends on the extracted text, not on the file size (the text itself is held in memory by the
staging load, roughly twelve times its size in a measurement with 25 to 300 MB of text).
`max_file_size_mb` (or `GOOGLE_DRIVE_MAX_FILE_SIZE_MB`) is an opt-in limit, checked against the
size Drive reports; a file for which Drive reports no size (Google Docs, Sheets and Slides in
practice) is never left out by it.
A changed limit applies to a file when it is next fetched: on its next change in Drive, or on a
full scan (the first run, or a run after the first one that could not finish its listing). Neither
lowering nor raising it re-reads unedited files by itself; clear the source's state for that.

A file that is in memory from an earlier run and now yields nothing to keep is forgotten, like a
file that left the folder: it grew past your limit, was edited to blank, changed to an
unsupported type, became password protected or corrupt, or became a Google Doc over Google's
export limit. A file that was never
ingested is only counted. A file whose loader is not installed keeps its old content, because
that is a problem with the environment, not with the file.

Formats read: Google Docs (text), Sheets (CSV, first sheet only) and Slides (text), PDF, every
`text/*` file plus JSON and XML, and Office and document files (`.docx`, `.xlsx`, `.pptx`, `.odt`,
`.ods`, `.odp`, `.rtf`, `.html`, `.epub`, and the legacy `.doc`, `.xls`, `.ppt`). They go through
cognee's loader engine, the same loaders `add()` uses. Office files, `.rtf` and `.epub` need the
`docling` extra, and the legacy binary formats and `.rtf` also LibreOffice; `.html` is
read as plain text without it. Images, audio and video are not read.

Other files are counted in `cognee_sync_stats`. The log names a file that fails or is over your
size limit; unsupported and empty files are only counted, because a folder of images would log once
per file on every full scan:

| Count | Meaning | Counts as failure |
|---|---|---|
| `skipped_unsupported_type` | Drawings, Forms, images, audio, video, archives | no |
| `skipped_empty_content` | the extracted text is empty | no |
| `skipped_too_large` | over the `max_file_size_mb` you set | no |
| `failed_rate_limit` | Drive kept answering 429 or a rate-limit 403 after the retries; the run stopped and resumes | yes |
| `failed_auth` | Drive refused the token or credential renewal failed. The run stopped and can resume. | yes |
| `retryable_auth` | How many of the `failed_auth` interruptions came from a temporary renewal failure | already counted |
| `failed_unreadable` | a PDF that downloaded but that pypdf cannot read: password protected, corrupt, or a feature pypdf lacks. The same bytes give the same answer, so it is reported and the cursor still moves. Only memory, the disk and a missing `cryptography` package are treated as passing | yes |
| `failed_loader_unavailable` | an Office or document file and no loader installed (install `cognee[docling]`), or a legacy `.doc`, `.xls` or `.ppt` and no LibreOffice (on PATH or in `/Applications` on macOS) | yes |
| `failed_export_too_large` | a Google Doc or Sheet over Google's export limit (about 10 MB) | yes |
| `failed_content_extraction` | the download failed, or the loader failed (a model download, a bug), for a reason that may pass; the file is tried again and a loader failure never forgets what was ingested | yes |

A run that hits a rate limit or an expired token stops cleanly instead of raising: the rows it
fetched are kept (by their `modifiedTime`), nothing is reconciled as absent from the incomplete
listing, the Changes cursor stays, and the next run goes on from there. A refused token before
the run produced anything raises a `DriveAuthError`. When all authentication failures
were temporary, `failure_reason` reports `provider_unavailable`. A refused grant requires
reconnecting. If Google revokes access during extraction, the SDK stops and keeps only
rows that already passed the authorization check. An owner disconnect or change of
ownership aborts the pending load.

A transient failure (`failed_content_extraction`: a download or loader failure that may pass) keeps the Changes cursor where it was; the next
run fetches only the failed and the changed files. `failed_export_too_large` and
`failed_unreadable` are reported but do not hold the cursor, because a rerun cannot cure
them. `failed_loader_unavailable` does not hold the cursor either and preserves previously
ingested content; installing a loader for the format schedules the scan described above. Fetching is bounded: at most `max_workers` files are in flight, and together at
most 256 MB of reported file size (a larger file runs alone).

The cursor is kept with the folder, shared drive and `include_subfolders` it was taken for. When
any of them changes, the next run lists the whole scope again instead of resuming the old cursor,
so files in a newly included subfolder are read at once. A source synced before this was recorded
has no scope on file and resumes its cursor; it is protected from the first run that ends
normally or stops at Drive's rate limit.

When syncing multiple folders into one dataset, assign each a stable, distinct
`resource_name`. It isolates both the Changes API cursor and cleanup scope. The default
`google_drive_files` is only safe for one folder per dataset.
Previously ingested documents without a table provenance stamp are retained
conservatively; explicitly clear and re-sync the dataset to rebuild legacy data.

## Limits

* Drive's rate limits and server errors are retried with backoff; one that outlasts the retries
  stops the run early (`failed_rate_limit`) and the next run goes on from there.
* A token Drive refuses stops it as `failed_auth`, keeping the rows already read; before any row it
  raises `DriveAuthError`.
* The Changes feed is account wide, so tombstones for files outside the folder are harmless no-ops.
* Fetching is bounded by `max_workers` and 256 MB of reported file size in flight.

## Privacy

File text is sent to the LLM and embedding providers you configured when cognee builds the graph.
`forget()` removes the documents, graph and vectors, but not everything: dlt keeps its staging copy
and the completed load packages, which hold the rendered text of every file, in its own directory
(`~/.dlt` by default, outside cognee's data root), and the next sync under the same dataset and
`resource_name` rebuilds the memory from that state. To erase a file for good, delete it in Drive
(or leave its folder out) and sync, then clear dlt's directory for the source.
The error raised for a failed Drive request carries only its HTTP status, never file names, ids
or tokens. The log lines for a file that was skipped or could not be read do name it (title and
Drive id), so treat the logs as sensitive as the folder itself.

## Recovering a load blocked by NUL before this fix

Upgrading cognee prevents new bad rows but does not rewrite an already extracted DLT
package. DLT retries pending packages before extracting new input, so an ordinary sync can
keep failing on the old NUL value.

Aborting a pending package with state restore needs **dlt 1.30 or newer installed**:
`pipeline.abort_packages()` does not exist in earlier releases, which `pyproject.toml` still
allows. Stop concurrent syncs of the pipeline first. DLT's error names the pipeline and prints
the matching command; cognee uses DLT's default pipelines directory, so
`dlt pipeline <pipeline_name> info` shows the pending packages and
`dlt pipeline <pipeline_name> abort-packages` aborts them. From Python, attach to the pipeline
with its original pipeline directory and destination configuration, inspect
`pipeline.abort_packages(dry_run=True)` (the plan lists the pending packages it will discard)
and then call `pipeline.abort_packages()`. DLT restores the cursor and file versions to the
start of the aborted package. Then run the same folder sync with the fixed cognee and the
original dataset/resource names: `merge` reloads the affected documents while preserving
previously committed documents.

DLT warns that a pending package is "partially loaded" and that completed load jobs may have
modified the destination. For this single-table `merge` source that is safe: the restored
cursor re-fetches the affected documents and `merge` replaces them by file ID. Review the
dry-run plan before applying it anyway.

This procedure is covered by the PostgreSQL recovery test below. It is an explicit operator
action, not an automatic response to an ingestion error. A package created by an older DLT
version may lack a restore snapshot: aborting it alone does not rewind the cursor, and it
needs a separate recovery assessment. Do not delete package files or clear only the cursor;
the persisted file versions must agree with the last successful load as well.

## Setup

1. Enable the Drive API in Google Cloud and create either a **service account** key
   (default, non-interactive) or an **OAuth 2.0 Client ID** (Desktop app). Share the target
   folder with the service account, or authorize the OAuth flow.
2. Point `credentials_path` at the JSON (scope is read-only `drive.readonly`), plus your
   `LLM_API_KEY` like any other cognee run.

## Testing

```bash
uv run --extra google-drive pytest cognee/tests/unit/tasks/connectors/ cognee/tests/integration/tasks/connectors/
```

The unit tests mock the Drive API (no live credentials). They require a cognee build that
includes document-mode (see **Requirements**).

Real Office parsing and upgrade recovery are tested with the slim Docling extra:

```bash
uv run --extra docling pytest cognee/tests/integration/tasks/connectors/test_google_drive_formats.py -v
```

This test downloads fixture bytes through the connector into its temporary files, parses
them with the actual loaders, and merges the rows into a real DLT database seeded with an
older sync checkpoint. It also verifies rollback on an interrupted listing and a no-change
sync after reopening the pipeline. Google Slides exports are mocked; a live Google API
smoke test is still required when validating a Cloud deployment.

The legacy formats are tested separately and need LibreOffice as well:

```bash
uv run --extra docling pytest cognee/tests/integration/tasks/connectors/test_google_drive_legacy_office.py -v
```

They use genuine binary fixtures (`cognee/tests/test_data/legacy_office/`), a real DLT
database, old checkpoints, an interrupted listing, a missing LibreOffice, a corrupt input and
parallel conversions. The Docling slim CI job installs LibreOffice and runs them; elsewhere
the file is skipped when Docling or LibreOffice is missing.

The PostgreSQL staging tests use a disposable schema in the test database of the sibling
tests (default `cognee:cognee@localhost:5432/cognee_db`, overridable with `DB_HOST`, `DB_PORT`,
`DB_USERNAME`, `DB_PASSWORD` and `DB_NAME`) and are skipped when it is unreachable. They cover
the load that one NUL document breaks, mixed documents, NUL-only content, unchanged syncs, an
Obsidian note and recovery of a pre-fix package (the recovery test is skipped on dlt older than
1.30):

```bash
uv run pytest cognee/tests/e2e/postgres/test_google_drive_staging.py -v
```
