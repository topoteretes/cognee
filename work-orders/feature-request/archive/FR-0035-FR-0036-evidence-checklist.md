---
status: Implemented
priority: High
sprint: Q4-2026
assignee: John Castano
---

# Evidence checklist: FR-0035 and FR-0036

Collects the evidence for [FR-0035](FR-0035-documents-only-pin-and-secrets-in-documents.md)
and [FR-0036](FR-0036-ladybug-checkpoint-failure-during-cognify.md) on the default
`team` stack, with its new Docker volume databases. Run the phases in order, from the repository
root, in one `zsh` or `bash` shell.

## Where things stand (checked 2026-12-25)

| Fact | Effect on this run |
| --- | --- |
| `cognee-team_data` and `cognee-team_system` volumes exist; the database holds 0 datasets | Seeding starts from empty. No `reset` is needed |
| `cognee-team:dev` (`sha256:2fb547ccc84b`, built 2026-12-25 19:49 UTC) holds the current code: all 1,848 tracked Python files under `cognee/` outside `cognee/tests/` match `a624fc7f3` | Step 1.2 is done |
| `cognee-team` was recreated on that image on 2026-12-25 at 22:21 UTC, over the same volumes, from the main clone | Step 1.3 is done |
| The clone moved from `~/Documents/GIT-HOME/ProjectMeta` to `~/GIT-HOME/ProjectMeta`; the old folder no longer exists | `up` refuses the old third `--source`. Steps 1.3 and 8.2 use the new one; `/sources/3/OPENSRC/cognee` stays the same |
| `up` refuses to start `team` from a git worktree | Run the live phases from the main clone, `~/GIT-HOME/ProjectMeta/repos/OPENSRC/cognee` |
| `cognee_team.py check` exits 0; gitleaks is 8.30.1 | Baseline is good |
| `~/.cognee/team/gitleaks.ignore` reviews FR-0004 line 247 and FR-0024 line 255 under the old clone path only; gitleaks still reports both in the moved clone, and nothing else in its documents | Reviewed again under the new path on 2026-12-25, before the first preview, so neither preview was `blocked` |
| `.venv` still pointed at an old checkout path; rebuilt with `uv sync --dev --frozen` | Reload the VS Code window so editor tools use the new environment |
| `cognee-fr0036-verify` was stopped (exit code 137), and removed on 2026-12-25 with the other FR-0035 and FR-0036 test images and volumes | Step 1.1 is done |

**Open criteria:** none. On 2026-12-25 the FR-0036 full source run (Phase 6) and the FR-0035 preview
counts (Phases 5 and 7) passed. The 4 audit findings (8.2) were accepted the same day. The
snapshot is deleted (8.3) and the audit report is kept.

**Rules for the whole run**

- Keep evidence in `~/cognee-audit/fr0035-fr0036/`, outside every `/sources` folder. It lists local
  paths, so do not commit it.
- From Phase 5 to Phase 7, do not switch branches or edit documents in this checkout, except where a
  step says to. The stack reads it as `/sources/3/OPENSRC/cognee`.
- Do not paste keys or secret values into evidence files.

## Phase 0: Set up

- [x] **0.1** Create the evidence folder and record the code revision.

  ```bash
  export EV="$HOME/cognee-audit/fr0035-fr0036"; mkdir -p "$EV"; chmod 700 "$HOME/cognee-audit" "$EV"
  { date -u; git rev-parse --abbrev-ref HEAD; git rev-parse HEAD; git status --porcelain; } | tee "$EV/00-revision.txt"
  ```

- [x] **0.2** Define two helpers. `capi` calls the API with the key from the keyring without printing
  it. `export_files` saves every file row of a preview or apply run.

  ```bash
  capi() { uv run --with keyring --with requests python - "$@" <<'PY'
  import json, sys, keyring, requests
  method, path, *rest = sys.argv[1:]
  s = requests.Session(); s.trust_env = False
  s.headers["X-Api-Key"] = keyring.get_password("cognee-team", "COGNEE_WRITE_API_KEY")
  kw, form = {}, {}
  for arg in rest:
      if arg.startswith("json="):
          kw["json"] = json.loads(arg[5:])
      elif arg.startswith("file="):
          kw["files"] = {"data": open(arg[5:], "rb")}
      else:
          key, value = arg.split("=", 1); form[key] = value
  if form:
      kw["data"] = form
      kw.setdefault("files", {"_": (None, "")})
  r = s.request(method, "http://127.0.0.1:8000/api/v1" + path, timeout=7200, **kw)
  print("HTTP", r.status_code, file=sys.stderr); print(r.text)
  PY
  }

  export_files() {
    local off=0 page="$EV/.page.json" all="$EV/.all.jsonl"; : > "$all"
    while :; do
      capi GET "/integrations/local_folder/runs/$1/files?limit=1000&offset=$off" > "$page"
      [ "$(jq '.files | length' "$page")" = 0 ] && break
      jq -c '.files[]' "$page" >> "$all"; off=$((off + 1000))
    done
    jq -s . "$all" > "$2"; rm -f "$page" "$all"
  }
  ```

## Phase 1: Rebuild on the current code

- [x] **1.1** Stop the leftover verification container.

  ```bash
  docker stop cognee-fr0036-verify
  ```

- [x] **1.2** Build the image.

  ```bash
  docker build --build-arg COGNEE_EXTRAS=docs -t cognee-team:dev . 2>&1 | tee "$EV/11-build.txt"
  ```

- [x] **1.3** Recreate the containers over the same volumes. All three `--source` folders are needed.

  ```bash
  COGNIFY_PROCESSING_MODE=sequential \
  COGNIFY_SEQUENTIAL_CHUNKS_PER_BATCH=16 \
  KUZU_BUFFER_POOL_SIZE=4294967296 \
  uv run --with keyring distributed/deploy/team/cognee_team.py up \
    --image cognee-team:dev --timeout-seconds 600 \
    --source "$HOME/Documents/Documents/docs-and-guides" \
    --source "$HOME/GIT-HOME" \
    --source "$HOME/GIT-HOME/ProjectMeta/repos"
  ```

- [x] **1.4** Prove the image holds the current code. The two hashes must match.

  ```bash
  f=cognee/modules/integrations/local_folder/options.py
  { docker image inspect cognee-team:dev --format '{{.Id}} {{.Created}}'
    shasum -a 256 "$f"; docker exec cognee-team sha256sum "/app/$f"; } | tee "$EV/14-image.txt"
  ```

## Phase 2: Deployment policy

- [x] **2.1** Check passes and the pins are set. *(FR-0035: team compose pin)*

  ```bash
  { uv run --with keyring distributed/deploy/team/cognee_team.py check; echo "check exit=$?"
    curl -s http://127.0.0.1:8000/health; echo
    docker exec cognee-team env | grep -E '^COGNEE_(DOCUMENTS_ONLY|STRICT|INGEST)|^COGNIFY|^KUZU'
  } | tee "$EV/21-check.txt"
  ```

  Expect `check exit=0`, `healthy`, `COGNEE_DOCUMENTS_ONLY=true`, `COGNEE_INGEST_PREFLIGHT=gitleaks`.

- [x] **2.2** The environment cannot override the pin. *(FR-0035: team compose pin)*

  ```bash
  COGNEE_DOCUMENTS_ONLY=false COGNEE_INSTANCE=cognee-team docker compose \
    --env-file ~/.cognee/team/compose.env -f distributed/deploy/team/docker-compose.yml config \
    | grep -E 'COGNEE_DOCUMENTS_ONLY|COGNEE_INGEST_PREFLIGHT' | tee "$EV/22-pin.txt"
  ```

  Expect `"true"`.

- [x] **2.3** Startup refuses to run unscanned. *(FR-0035: fail-closed startup)*

  ```bash
  docker run --rm --network none -e COGNEE_DOCUMENTS_ONLY=true -e COGNEE_INGEST_PREFLIGHT= \
    --entrypoint python cognee-team:dev -c \
    'from cognee.modules.integrations.local_folder.preflight import validate_preflight_configuration as v; v()' \
    2>&1 | tail -2 | tee "$EV/23-refuse.txt"
  ```

  Expect `RuntimeError: ... refusing to start unscanned`.

- [x] **2.4** Databases are on volumes, not host folders. *(FR-0036: storage)*

  ```bash
  { docker inspect cognee-team --format '{{range .Mounts}}{{.Type}} {{.Name}} {{.Destination}}{{println}}{{end}}'
    docker volume ls | grep cognee-team; } | tee "$EV/24-volumes.txt"
  ```

  Expect `volume` for `/cognee-storage/data` and `/cognee-storage/system`.

## Phase 3: Document-only refusals

*(FR-0035: `add`, `update`, plain text and code-graph refusals)*

- [x] **3.1** A `.py` upload is refused and creates no dataset.

  ```bash
  printf 'print("probe")\n' > "$EV/probe.py"
  { capi POST /add "datasetName=pin-probe-code" "file=$EV/probe.py"
    capi GET /datasets | jq -r '.[].name'; } 2>&1 | tee "$EV/31-add-py.txt"
  ```

  Expect `HTTP 400`, and no `pin-probe-code` in the list.

- [x] **3.2** Plain dotted text is accepted.

  ```bash
  capi POST /add "datasetName=pin-probe-text" "raw_data=Version 1.2 shipped" 2>&1 | tee "$EV/32-add-text.txt"
  ```

  Expect `HTTP 200`.

- [x] **3.3** A `.py` replacement through `update` is refused.

  ```bash
  TDS=$(capi GET /datasets | jq -r '.[] | select(.name=="pin-probe-text") | .id')
  TID=$(capi GET "/datasets/$TDS/data" | jq -r '.[0].id')
  capi PATCH "/update?data_id=$TID&dataset_id=$TDS" "file=$EV/probe.py" 2>&1 | tee "$EV/33-update-py.txt"
  ```

  Expect `HTTP 400`.

- [x] **3.4** Code-graph ingestion is refused. This one is proven by unit test (Phase 9.1:
  `test_documents_pin_refuses_codegraph_repositories`).

- [x] **3.5** Remove the probe dataset.

  ```bash
  capi DELETE "/datasets/$TDS" 2>&1 | tee "$EV/35-delete-probe.txt"
  ```

## Phase 4: Smoke run, restart and delete

Run this before the long run, because it restarts the container.

- [x] **4.1** Cognify one large Markdown document. *(FR-0036: one-document case)*

  ```bash
  capi POST /add "datasetName=fr0036-smoke" \
    "file=docs/guides-this-custom-fork/cognee-team-local-deployment.md" 2>&1 | tee "$EV/41-add.txt"
  capi POST /cognify 'json={"datasets":["fr0036-smoke"],"chunks_per_batch":16,"processing_mode":"sequential"}' \
    2>&1 | tee "$EV/41-cognify.txt"
  SDS=$(capi GET /datasets | jq -r '.[] | select(.name=="fr0036-smoke") | .id')
  for p in indexing_pipeline cognify_pipeline; do
    capi GET "/datasets/$SDS/processing-status?pipeline=$p" | jq '{total,completed,pending}'
  done | tee "$EV/41-status.txt"
  ```

  Expect `HTTP 200` and `pending: 0` for both pipelines.
  2026-12-25: 1 of 1 completed in both pipelines, about 70 seconds.

- [x] **4.2** The graph survives a restart. *(FR-0036: restart)*

  ```bash
  capi GET "/datasets/graph-summary" > "$EV/42-graph-before.json"
  docker restart cognee-team
  until curl -sf http://127.0.0.1:8000/health >/dev/null; do sleep 5; done
  capi GET "/datasets/graph-summary" > "$EV/42-graph-after.json"
  diff <(jq -S . "$EV/42-graph-before.json") <(jq -S . "$EV/42-graph-after.json") && echo same
  capi POST /search "json={\"search_type\":\"CHUNKS\",\"query\":\"gitleaks review\",\"dataset_ids\":[\"$SDS\"]}" \
    > "$EV/42-search.json"
  capi GET "/datasets/$SDS/graph" | jq -c '{nodes:(.nodes|length),edges:(.edges|length)}' \
    | tee "$EV/42-graph-live-after.json"
  docker restart cognee-team-frontend
  ```

  Expect `same` (or differences only in timestamps) and a non-empty search result. The summary is a
  stored row, so the last count, which reads the graph itself, must match it. The UI container shares
  the API's network and needs its own restart.
  2026-12-25: 411 nodes and 948 edges in both summaries and in the graph read after the restart; the
  search returned 15 chunks.

- [x] **4.3** The dataset deletes with HTTP 200. *(FR-0036: delete after restart)*

  ```bash
  capi DELETE "/datasets/$SDS" 2>&1 | tee "$EV/43-delete.txt"
  ```

  2026-12-25: HTTP 200; the dataset and its three graph and vector files are gone. The container log had
  no checkpoint, panic or `SIGBUS` line from step 1.3 to here.

## Phase 5: Seed the datasets and preview

Two datasets carry over from the old databases: `docs-and-guides` (one PDF) and
`git-repository-prose` (this repository's documents). The `fr0036-*` diagnostic datasets and the
empty `main_dataset` are not reseeded.

- [x] **5.1** Seed `docs-and-guides`.

  ```bash
  uv run --with keyring scripts/cognee_ingest.py /sources/1 --dataset docs-and-guides \
    --cogneeignore default 2>&1 | tee "$EV/51-docs.txt"
  ```

- [x] **5.2** Create `git-repository-prose` and bind this repository to it, documents only.

  ```bash
  DS=$(capi POST /datasets 'json={"name":"git-repository-prose"}' | jq -r .id)
  uv run --with keyring scripts/cognee_ingest.py source add --root /sources/3/OPENSRC/cognee \
    --dataset-id "$DS" --documents-only --exclude ".claude/" | tee "$EV/52-source.json"
  SRC=$(jq -r .id "$EV/52-source.json"); echo "DS=$DS SRC=$SRC" | tee "$EV/52-ids.txt"
  ```

- [x] **5.3** Preview with the source setting off, to show the pin alone keeps code out.
  *(FR-0035: repository-root preview)* **Do not apply this preview.**

  ```bash
  uv run --with keyring scripts/cognee_ingest.py source edit "$SRC" --no-documents-only --exclude ".claude/"
  uv run --with keyring scripts/cognee_ingest.py sync preview "$SRC"
  uv run --with keyring scripts/cognee_ingest.py sync status "$SRC"
  RUN=$(capi GET "/integrations/local_folder/sources/$SRC" | jq -r .last_run.id)
  capi GET "/integrations/local_folder/runs/$RUN" > "$EV/53-run.json"
  export_files "$RUN" "$EV/53-files.json"
  jq -r '.[] | [.class, .skip_reason // "-"] | @tsv' "$EV/53-files.json" | sort | uniq -c
  ```

  Repeat `sync status` until the state is `done` or `blocked` before the `RUN=` line. Expect `done`
  and code files as `skipped` / `non-document`.
  2026-12-25: `done`, 0 findings, 471 new (documents only: md, txt, pdf, html, csv and Office files),
  5,463 `non-document`, 1 `global-cogneeignore`.

- [x] **5.4** Set documents only again and preview. *(FR-0035: preview counts, open)*

  ```bash
  uv run --with keyring scripts/cognee_ingest.py source edit "$SRC" --documents-only --exclude ".claude/"
  uv run --with keyring scripts/cognee_ingest.py sync preview "$SRC"
  uv run --with keyring scripts/cognee_ingest.py sync status "$SRC"
  RUN=$(capi GET "/integrations/local_folder/sources/$SRC" | jq -r .last_run.id)
  capi GET "/integrations/local_folder/runs/$RUN" | tee "$EV/54-run.json" | jq '{state,counts,scan_status,scan_finding_count,error_message}'
  export_files "$RUN" "$EV/54-files.json"
  jq -r '.[] | select(.class!="skipped") | [.class, (.relative_path | ascii_downcase | split(".") | last)] | @tsv' \
    "$EV/54-files.json" | sort | uniq -c
  ```

  Expect `done`; only `md`, `mdx`, `html`; every row `new`. On 2026-12-25 there were 237 new files;
  documents added since (including this checklist) raise the number. Record the actual total.
  2026-12-25, new image: `done`, 0 findings, 239 new (236 `md`, 1 `mdx`, 2 `html`) and nothing else
  ingestible.

- [x] **5.5** When a preview in 5.3 or 5.4 is `blocked`: save `error_message` as evidence that it names the
  rule, file and line *(FR-0035: blocked-run messages)*. Review each finding as in the
  [runbook](../../docs/guides-this-custom-fork/cognee-team-local-deployment.md#review-a-gitleaks-finding),
  then repeat the blocked step. If neither is blocked, the unit tests in Phase 9.1 cover this criterion.

## Phase 6: Apply the full source (about 35 minutes)

*(FR-0036: full source run, open)*

- [x] **6.1** Keep the Mac awake and capture the container log from the start.

  ```bash
  caffeinate -dims & CAFF=$!
  docker logs -f --since 1m cognee-team > "$EV/61-container.log" 2>&1 & LOGS=$!
  ```

- [x] **6.2** Apply.

  ```bash
  date -u | tee "$EV/62-start.txt"
  uv run --with keyring scripts/cognee_ingest.py sync run "$SRC" | tee "$EV/62-apply.json"
  ```

- [x] **6.3** Watch progress. Stop the loop with `Ctrl-C` when `pending` is 0.

  ```bash
  while :; do
    date -u +%FT%TZ
    capi GET "/datasets/$DS/processing-status?pipeline=cognify_pipeline" 2>/dev/null | jq -c '{total,completed,pending}'
    sleep 300
  done | tee -a "$EV/63-progress.log"
  ```

- [x] **6.4** Record the result.

  ```bash
  RUN=$(capi GET "/integrations/local_folder/sources/$SRC" | jq -r .last_run.id)
  capi GET "/integrations/local_folder/runs/$RUN" > "$EV/64-run.json"
  for p in indexing_pipeline cognify_pipeline; do
    echo "$p"; capi GET "/datasets/$DS/processing-status?pipeline=$p" | jq -c '{total,completed,pending}'
  done | tee "$EV/64-status.txt"
  { echo "matching lines: $(grep -cE 'Checkpoint failed|panic state|SIGBUS|numBytesRead: 0' "$EV/61-container.log")"
    docker inspect cognee-team --format 'OOMKilled={{.State.OOMKilled}} restarts={{.RestartCount}}'
  } | tee "$EV/64-errors.txt"
  kill $CAFF $LOGS
  ```

  Pass: `completed` equals `total`, `pending=0`, `matching lines: 0`, `OOMKilled=false`.
  2026-12-25: passed. 239 of 239 in both pipelines, 34 min 27 s, `matching lines: 0`,
  `OOMKilled=false`, no restart.

## Phase 7: Show a "changed" preview

*(FR-0035: preview counts, "changed" set)*

- [x] **7.1** Edit one document **in the main clone**, then preview. The source indexes
  `/sources/3/OPENSRC/cognee`, which is the main clone, so an edit in a worktree does not show up.
  Ticking a box in the main clone's copy of this file is enough.

  In a new terminal, run the setup block that defines `EV`, `capi` and `export_files` again, then
  reload the ids. With `SRC` empty, `sync preview` fails with "Ingestion path must be under
  /sources/1, /sources/2, or /sources/3."

  ```bash
  SRC=$(sed 's/.*SRC=//' "$EV/52-ids.txt"); echo "SRC=$SRC"
  uv run --with keyring scripts/cognee_ingest.py sync preview "$SRC"
  uv run --with keyring scripts/cognee_ingest.py sync status "$SRC"
  RUN=$(capi GET "/integrations/local_folder/sources/$SRC" | jq -r .last_run.id)
  capi GET "/integrations/local_folder/runs/$RUN" | tee "$EV/71-run.json" | jq '{state,counts}'
  export_files "$RUN" "$EV/71-files.json"
  jq -r '.[] | select(.class=="changed" or .class=="missing" or .class=="new") | [.class,.relative_path] | @tsv' "$EV/71-files.json"
  ```

  Expect the edited file as `changed` and no code file anywhere.
  2026-12-25: passed. 1 changed (this file), 238 unchanged, 0 new, 0 missing, no code file.

- [x] **7.2** Apply, and confirm `pending` returns to 0.

  ```bash
  uv run --with keyring scripts/cognee_ingest.py sync run "$SRC"
  ```

  2026-12-25: passed in about 35 seconds. 1 updated, 239 of 239 in both pipelines, `pending=0`, no
  failure line, no restart.

## Phase 8: Legacy audit

*(FR-0035: read-only audit)* The new databases live in a volume, so audit a copy. Run while no
ingest is active.

- [x] **8.1** Copy the relational database and stored documents out.

  ```bash
  SNAP="$EV/snapshot"; mkdir -p "$SNAP/system/databases"; chmod 700 "$SNAP"
  docker cp cognee-team:/cognee-storage/data "$SNAP/data"
  for f in cognee_db cognee_db-wal; do
    docker cp "cognee-team:/cognee-storage/system/databases/$f" "$SNAP/system/databases/$f" 2>/dev/null
  done
  ```

- [x] **8.2** Run the audit.

  ```bash
  uv run python scripts/audit_legacy_document_leaks.py \
    --db "$SNAP/system/databases/cognee_db" --storage-root "$SNAP" \
    --slot 1="$HOME/Documents/Documents/docs-and-guides" --slot 2="$HOME/GIT-HOME" \
    --slot 3="$HOME/GIT-HOME/ProjectMeta/repos" \
    --reviewed ~/.cognee/team/gitleaks.ignore --report "$EV/82-audit.json"
  echo "exit=$?" | tee "$EV/82-exit.txt"
  ```

  Exit 0: all reviewed. Exit 1: record a decision for each finding. The stored copies of the two
  reviewed fixtures have new paths, so expect them to show as unreviewed.

  2026-12-25: exit 1. 477 files scanned, 0 unscannable, 4 unreviewed findings. They are the two
  reviewed fixtures, each in the stored original and the stored text copy. All four files are
  byte-identical to the reviewed work orders in the main clone.

  | Finding | Copies | Decision |
  | --- | --- | --- |
  | FR-0004 line 247, `generic-api-key` | original, text copy | Accepted 2026-12-25, John Castano: reviewed test fixture |
  | FR-0024 line 255, `private-key` | original, text copy | Accepted 2026-12-25, John Castano: reviewed test fixture |

- [x] **8.3** Delete the copy; it holds document content. Keep the report.

  ```bash
  rm -rf "$EV/snapshot"
  ```

## Phase 9: Tests and write-up

- [x] **9.1** Run the suites. *(Both FRs: existing tests pass)*
  2026-12-25, `a624fc7f3`, macOS, Python 3.14.11: 1,238 passed, 2 skipped.

  ```bash
  uv sync --dev
  uv run pytest \
    cognee/tests/unit/modules/integrations/local_folder cognee/tests/unit/tasks/ingestion \
    cognee/tests/unit/deploy cognee/tests/unit/api/v1/test_datasets_delete_resilient.py \
    cognee/tests/integration/datasets/test_delete_corrupt_graph_dataset.py \
    cognee/tests/integration/infrastructure/graph/test_ladybug_multibatch_checkpoint.py \
    2>&1 | tail -30 | tee "$EV/91-tests.txt"
  ```

  Baseline for the whole unit suite (2026-12-25, `ced8af79b`, Python 3.13, CI extras and mock keys,
  without the `gliner` extra): 18,990 passed, 14 failed, 236 skipped. All 14 failures also appear in
  the [`Test Suites` run on `main` at `e22bd82ac`](https://github.com/gh-jcastano/cognee/actions/runs/51827279015),
  which failed. None is in the local-folder, ingestion or deployment suites on this Mac, but that CI
  run also lists local-folder failures, so do not report CI as green.

- [x] **9.2** Link the `Architecture (enola)` CI report of the pull request. *(FR-0035)*
  Pull requests [#5](https://github.com/gh-jcastano/cognee/actions/runs/51833632933/job/160247939929) and
  [#6](https://github.com/gh-jcastano/cognee/actions/runs/51854046955/job/160313376530) both read
  `PASS — no structural regression`, `law: 4 rules · no breaches`.

- [x] **9.3** Carried over, not repeated here: the failing reproducer on the unfixed image, the
  three-new-datasets run, the corrupt-store deletes and the two-stacks check. Their dated evidence is
  in FR-0036. Repeating the reproducer needs a host-folder stack, which `up` no longer creates.

- [x] **9.4** Update the FRs.
  - FR-0036: done on 2026-12-25: tick the full source run with the date, total, duration and `64-*` results; set
    `status`, `completed_on`, `completion_evidence`.
  - FR-0035: done on 2026-12-25: tick the preview-count criterion with the results of 5.4 and 7.1. Its text was amended on
    2026-12-25, because the old 1,380 figure and "changed" set cannot be reproduced: *"With the pin on and `documents_only=true`, the first preview of a
    new dataset lists only md/mdx/html as new; after Apply and an edit to one document, the next
    preview lists it as changed; no code or configuration file is in any ingestible class."*
  - FR-0035: done on 2026-12-25: the note about `5ecee5401` now says that it is in `main` and in the
    built image.
