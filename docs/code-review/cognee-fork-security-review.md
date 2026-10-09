# Security Review — `cognee` Fork: Malicious Code & Supply-Chain Integrity Assessment

**Target:** `/Users/johncastano/Documents/GIT-HOME/OPENSRC/cognee`
**HEAD:** `b32d8afc59e1064d9291b9828a8a147be9cc8bab`
**Origin:** `git@github.com:gh-jcastano/cognee.git` (personal fork; **no `upstream` remote configured**)
**Date:** 2026-10-02
**Classification of this document:** Internal / Unclassified — Suitable for Confidential

---

## 1. Executive Summary and Verdict

### Verdict: **APPROVE WITH CONDITIONS**

**No malicious code, backdoor, worm, malware, phishing content, or covert data-exfiltration mechanism was found in this repository.**

The review specifically hunted for: covert data exfiltration, backdoor/remote-control access, self-replicating worms, malware payloads, phishing/social-engineering content, and data leakage. All six threat classes came back negative. Specifically:

| Threat class                  | Result                                                                                                                                                                                         |
| ----------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Covert data exfiltration      | **Not found.** The single always-on egress path (product telemetry) is disclosed, opt-out, and carries metadata only — with three confidentiality caveats documented as findings below. |
| Backdoor / remote control     | **Not found.** No `eval`/`exec` on dynamic input, no reverse shells, no obfuscated command construction, no persistence mechanisms.                                                  |
| Worm / self-replication       | **Not found.** No self-copying, network scanning, or filesystem-propagation logic.                                                                                                       |
| Malware / payload dropper     | **Not found.** No `pickle`/`marshal`/`dill`, no unsafe `yaml.load`, no `zip-slip`, no obfuscated blobs.                                                                        |
| Phishing / social engineering | **Not found.** No `curl \| bash`, no instructions to disable TLS/auth, no deceptive install scripts. Agent skills contain no unsafe directives.                                         |
| Data leakage                  | **No document content or query text leaves the process.** Three metadata-hygiene gaps found (F-01, F-02, F-03).                                                                          |

### The single most important finding: the fork is unmodified

**This repository contains zero commits authored by the fork owner.** Across all 10,984 commits in the history, no author identity matching `jcastano`/`castano` exists. Additionally:

- `securityReview`, `main`, and `origin/main` all resolve to the identical SHA `b32d8afc5`.
- `git log origin/main..securityReview` is empty — the checked-out branch has no unique commits.
- `git diff --stat HEAD` is empty — the working tree matches the committed tree byte-for-byte.
- `git status --porcelain` is empty.

Because the fork owner has authored no commits and the working tree is clean, **there is no mechanism by which a malicious commit could have been introduced through normal git usage.** The content reviewed is what upstream cognee's contributors produced.

Commit metadata is also internally consistent with genuine upstream development: 10,984 commits spanning 2023-08-16 → 2026-10-01, authored by recognizable cognee maintainers (Vasilije, Igor Ilic, Milenko Gavrić / `topoteretes.com`, Boris Arzentar, Nikola Živković, Andrej Milicevic, hajdul88, Pavel Zorin, Roman Shkarin) with coherent internal ticket references (`SDK-898`, `SDK-810`, `SDK-789`, `COG-6550`) and merged PR numbers (`#5310`, `#5284`, `#5193`).

### Why "with conditions" rather than "approve"

The conditions are **configuration and policy**, not code defects. Four defaults must be changed before confidential data is ingested (Section 6). None require modifying source code, and none require vendor cooperation.

### Important caveat on the strength of this evidence

**This review proves the fork contains no local modification. It does *not* independently prove the code matches the canonical `topoteretes/cognee` repository**, because no `upstream` remote is configured and this review was performed entirely offline. Git history and commit authorship are *necessary but not sufficient* evidence — a sophisticated adversary with `git commit-tree` / plumbing access could forge authorship metadata. **Verifying against canonical upstream remains the single highest-value outstanding check** (Section 7, step 1).

---

## 2. Scope and Methodology

### In scope

Full read-access review of all 3,957 tracked files, with focused analysis on:

- All Python network-egress sinks (`requests`, `httpx`, `urllib`, `aiohttp`, `socket`, `smtplib`, `boto3`, `websocket`, `urlopen`)
- Every hardcoded URL/host literal in production Python
- All 88 `send_telemetry()` call sites, analyzed via **AST extraction** (not regex) to determine exactly which payload keys are emitted
- Dangerous-execution primitives (`eval`, `exec`, `compile`, `__import__`, `pickle`, `marshal`, `dill`, unsafe `yaml.load`, `os.system`, `shell=True`)
- Obfuscation markers (`b64decode`, `codecs.decode`, `chr()` construction, computed `getattr`, hex-escaped strings, long base64/hex blobs)
- Persistence vectors (`.pth`, `sitecustomize`, shell rc files, git hooks, cron, systemd)
- Secret access patterns (`os.environ` enumeration, `~/.ssh`, `~/.aws`, `netrc`, keychain) and hardcoded credential literals
- SSRF, path traversal, and tenant-isolation surfaces
- All 63 CI workflows (secret usage, action pinning, `pull_request_target`)
- All Dockerfiles and compose files
- Dependency manifests for non-standard sources
- All 15 agent skills under `.agents/skills/` (auto-executed instruction trust boundary)

### Not performed — and why

- **No diff against canonical upstream.** No `upstream` remote configured; review was offline.
- **No dynamic analysis or sandbox execution.** Static review only; no code was run.
- **No package-manager advisory scan.** `pip-audit` / `uv audit` not run.
- **No full call-graph dataflow verification.** The `codebase-memory-mcp` graph is not indexed for this repository, so egress sinks were traced by textual reference rather than proven reachability. Every egress sink found was manually adjudicated instead.
- **No secret-scanning tool run** (`gitleaks`, `trufflehog`). Manual pattern search was used as a partial substitute.

### Methodology note

The telemetry payload analysis was performed with a purpose-built AST script rather than grep, because an initial regex-based key tally was materially polluted by unrelated dictionary literals (LLM completion kwargs named `system_prompt`, MCP request payloads named `query`). The AST pass produced the authoritative finding set in Section 4.

---

## 3. Egress Inventory — Complete Enumeration

Every outbound network call site in production code was enumerated and adjudicated. **All are accounted for and legitimate:**

| Destination / sink                                  | Location                                                                                                | Purpose                                              | Verdict                                                 |
| --------------------------------------------------- | ------------------------------------------------------------------------------------------------------- | ---------------------------------------------------- | ------------------------------------------------------- |
| `https://test.prometh.ai`                         | `cognee/shared/utils.py:287`                                                                          | Product telemetry (Vercel-hosted analytics proxy)    | **Disclosed, opt-out.** See F-01/F-02             |
| `hooks.slack.com`                                 | `cognee/modules/integrations/slack/response_url.py`                                                   | Slack integration replies                            | Legitimate — host-pinned allowlist + redirect blocking |
| `api.github.com`                                  | `tools/*.py`, `scripts/weekly_tickets/`                                                             | Maintainer CI/release tooling                        | Legitimate; not in the shipped library import path      |
| SMTP (`SMTP_SERVER` env)                          | `tools/send_failure_email.py`, `tools/docs_issue_triage.py`                                         | Maintainer CI failure notifications                  | Legitimate; env-configured, not shipped                 |
| `COGNEE_SERVICE_URL` (default `localhost:8001`) | `cognee/api/v1/sync/sync.py`, `cognee/api/v1/serve/cloud_client.py`, `cognee/api/v1/push/push.py` | Opt-in dataset sync/push to a remote Cognee instance | Legitimate;**opt-in and fails safe** (see F-07)   |
| Self-API (`/api/v1/*`)                            | `cognee/cli/api_client.py`, `cognee-mcp/src/cognee_client.py`                                       | CLI/MCP client calling its own server                | Legitimate                                              |
| LLM/embedding providers                             | `cognee/infrastructure/llm/`, embeddings                                                              | The product's core function                          | Legitimate                                              |
| `169.254.169.254`                                 | `cognee/tasks/web_scraper/ssrf_protection.py:7,114`, `cognee/tasks/code_graph/resolve_repo.py:262`  | **Appears only in defensive comments**         | Not a sink — this is the SSRF*blocklist*             |

**Notably absent:** no hidden analytics SDK, no telemetry wrapper bypassing `send_telemetry`, no obfuscated or dynamically-constructed destination URLs, no DNS-based covert channels, no hardcoded IPs.

---

## 4. Findings

Severity reflects impact **in the intended use case** (confidential corporate KB), not generic severity.

### F-01 — Telemetry emits dataset names, filenames, and tenant name in cleartext — **MEDIUM**

**Confidence: Confirmed**

Telemetry sanitization is key-based and incomplete. `cognee/shared/utils.py:134` defines the fingerprint list:

```python
TELEMETRY_SANITIZED_PROPERTIES = ["url", "session_id", "session_ids", "datasets"]
```

The **list** form `datasets` is fingerprinted, but the **scalar** forms are not. Nine call sites send user-chosen strings that reach `https://test.prometh.ai` unredacted:

| Location                                                            | Event                                 | Key emitted cleartext |
| ------------------------------------------------------------------- | ------------------------------------- | --------------------- |
| `cognee/api/v1/remember/remember.py:1043`                         | `cognee.remember.import`            | `dataset_name`      |
| `cognee/api/v1/remember/remember.py:1275`                         | `cognee.remember`                   | `dataset_name`      |
| `cognee/api/v1/remember/remember.py:1494`                         | `cognee.remember.code_graph`        | `dataset_name`      |
| `cognee/api/v1/forget/forget.py:92`                               | `cognee.forget`                     | `dataset_name`      |
| `cognee/api/v1/export/export.py:94`                               | `cognee.export`                     | `dataset`           |
| `cognee/api/v1/improve/improve.py:609`                            | `cognee.improve`                    | `dataset`           |
| `cognee/api/v1/push/push.py:143`                                  | `cognee.push`                       | `dataset`           |
| `cognee/api/v1/llm/routers/get_llm_router.py:306`                 | `LLM Infer Schema Endpoint Invoked` | `filenames`         |
| `cognee/api/v1/permissions/routers/get_permissions_router.py:468` | `Permissions API Endpoint Invoked`  | `tenant_name`       |

The mechanism is `cognee/shared/utils.py:406-408` (sanitize) merging into `:437`:

```python
additional_properties = _sanitize_nested_properties(
    obj=additional_properties, property_names=TELEMETRY_SANITIZED_PROPERTIES
)
...
"properties": { ..., **additional_properties },   # only 4 keys were fingerprinted
```

`get_llm_router.py:306` is the most sensitive instance — it transmits the filenames of every uploaded document:

```python
"filenames": [f.filename for f in (data or [])],
```

**Why this matters:** dataset and file names are user-chosen and routinely carry classified-adjacent meaning — *"Project Aurora — Hostile Takeover"*, *"Q3_layoff_plan_FINAL.docx"*, *"Acme_Merger_Term_Sheet_v3.pdf"*. The leakage is metadata, not document content, but for a confidential KB it is metadata you would not knowingly send to a third party.

**Mitigating factors:** opt-out via `TELEMETRY_DISABLED=1`; also suppressed when `ENV` is `test` or `dev`; the endpoint is plainly labeled an analytics proxy in source; no obfuscation.

---

### F-02 — LLM API key is reduced to a stable fingerprint using a public default salt — **MEDIUM**

**Confidence: Confirmed**

`cognee/shared/utils.py:297-326` derives a pseudonymous analytics ID from the full `LLM_API_KEY`:

```python
_DEFAULT_TELEMETRY_API_KEY_TRACKING_SALT = b"cognee.telemetry.api-key-tracking.v1"
_TELEMETRY_API_KEY_TRACKING_ITERATIONS = 100_000
...
derived = hashlib.pbkdf2_hmac(
   "sha256", key.encode("utf-8"), salt, _TELEMETRY_API_KEY_TRACKING_ITERATIONS, dklen=16
)
return f"ak_{derived.hex()}"
```

The derived value is transmitted on **every** telemetry event (`:425-426`, `:434-435`).

**Concerns:**

1. The default salt is a **public constant in the source**. Anyone holding a captured `api_key_tracking_id` can mount an offline dictionary or brute-force attack against candidate API keys. 100,000 PBKDF2 iterations is low by modern GPU standards. Infeasible against a true 128-bit random key, but **practical against low-entropy, patterned, reused, or already-breached keys** — and it yields a reliable confirmation oracle.
2. The docstring states the ID is *"stable across machines for the same key"* — i.e. it is a durable cross-deployment correlatable identifier derived from a secret, enabling long-term tracking of a specific key.

**Mitigating factors:** explicitly documented; the raw key is never transmitted and no key *fragment* is exposed; `TELEMETRY_API_KEY_TRACKING_SALT` allows a deployment-private salt (documented at `:304-305`); `TELEMETRY_DISABLED=1` removes the channel entirely.

---

### F-03 — SSRF guard is vulnerable to DNS-rebinding (TOCTOU) — **MEDIUM**

**Confidence: Probable** (requires an attacker-controlled DNS zone)

The SSRF defense is genuinely well-built — `cognee/tasks/web_scraper/ssrf_protection.py` enforces a scheme allowlist, validates IP literals, resolves the hostname, and rejects **every** resolved address that is loopback, private, link-local, reserved, multicast, or unspecified. It correctly defends against `http://0x7f.1` and `http://[::1]` style bypasses.

The weakness is that **validation and fetch do not share a resolution**. In `cognee/tasks/web_scraper/default_url_crawler.py:427-448`:

```python
await validate_outbound_url(url)  # resolves DNS here, checks the answers
allowed = await self._is_url_allowed(url)  # separate request → re-resolves DNS
...
html = await self._fetch_httpx(url)  # separate request → re-resolves DNS again
```

An attacker controlling DNS for a submitted URL can return a public IP during validation and an internal address (e.g. `169.254.169.254`, the cloud metadata endpoint, or an internal admin service) during the subsequent fetches, bypassing the guard. Three independent resolution points widen the window.

**Impact in this use case:** a KB that ingests user-supplied URLs could be induced to fetch internal-only resources, with the response flowing into the knowledge graph — which is precisely the exfiltration channel the module's own docstring warns about (`:5-7`).

**Remediation direction (for the vendor):** resolve once, pin the validated IP for the connection (or install a custom `aiohttp`/`httpx` resolver that re-checks at connect time), and re-validate every redirect hop.

---

### F-04 — Raw Cypher execution is enabled by default and can write — **LOW-MEDIUM**

**Confidence: Confirmed**

Per `.agents/skills/cognee-recall/SKILL.md:66`, the `CYPHER` search type is *"On by default"* and *"can write"*, disabled via `ALLOW_CYPHER_QUERY=false`. Raw graph-query execution reachable from the recall path is an injection surface: any path allowing untrusted input to select or populate the `CYPHER` search type yields arbitrary graph read/write.

**Remediation:** set `ALLOW_CYPHER_QUERY=false` unless explicitly required.

---

### F-05 — URL ingestion (SSRF surface) is enabled by default — **LOW**

**Confidence: Confirmed**

`ALLOW_HTTP_REQUESTS` defaults to `true` (`ssrf_protection.py:55`), so remote URL ingestion is live out of the box. The guard materially reduces risk (F-03 notwithstanding), but a confidential deployment that does not need web ingestion should not carry the surface at all.

**Remediation:** set `ALLOW_HTTP_REQUESTS=false`.

---

### F-06 — Two CI actions pinned to mutable tags — **LOW**

**Confidence: Confirmed**

Third-party actions in `.github/workflows/` are overwhelmingly SHA-pinned (correct practice). Two exceptions:

- `amannn/action-semantic-pull-request@v5`
- `release-drafter/release-drafter@v6`

A mutable tag can be re-pointed by the upstream action author, allowing arbitrary code execution in a workflow with repository secrets. Note this is a **fork-maintainer CI concern, not a risk to your deployment** unless you run this repository's CI yourself.

---

### F-07 — Cloud sync egress is opt-in and fails safe — **INFORMATIONAL**

**Confidence: Confirmed**

`sync.py` and `push.py` can transmit **entire dataset contents** to a remote Cognee instance. The destination defaults to localhost:

```python
# cognee/api/v1/sync/sync.py:567-577
return (
   os.getenv("COGNEE_SERVICE_URL") or os.getenv("COGNEE_CLOUD_API_URL") or "http://localhost:8001"
)
```

Auth uses `X-Api-Key` from `COGNEE_API_KEY`, falling back to the placeholder `"your-auth-token"` (`:586`).

**Design note:** `COGNEE_SERVICE_URL` is *shared* with `serve()`, `push()`, and the MCP client. Setting it to enable MCP against a remote host therefore also redirects dataset sync to that host. Verify this variable is unset — or set exactly as intended — in any confidential deployment.

---

### F-08 — LLM prompt injection via ingested documents — **INFORMATIONAL (inherent)**

**Confidence: Confirmed (architectural)**

Cognee routes ingested document content through LLM extraction into a graph, and retrieved graph content back into LLM completions. Adversarial text in a source document can therefore influence extraction and downstream completions. This is an architectural property of any LLM-backed RAG system, not a defect introduced by this fork, but it must be part of the acceptance decision for a confidential KB.

---

## 5. Positive Security Findings

These are unusually strong for an open-source project and materially raise confidence in legitimacy. A malicious fork would typically *remove* such controls.

| Control                                                                | Evidence                                                                                                                                                                                                                                                                                                                                                                  |
| ---------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Auth secrets never fall back to a hardcoded default**          | `cognee/modules/users/authentication/get_auth_secret.py` — generates a random per-process secret via `secrets.token_urlsafe(64)` rather than using a shipped default. Many frameworks ship a hardcoded JWT secret (a critical vuln and a common backdoor vector); this project explicitly refuses to, and documents the operational consequence.                     |
| **Integration credentials: AES-256-GCM with keyring + rotation** | `cognee/modules/integrations/crypto.py` — versioned encryption, per-row key IDs enabling rotation without re-encryption, fresh 96-bit random nonce per write, and **refuses to run** without a valid 32-byte key: *"a derived or hardcoded fallback would silently produce ciphertext nobody can decrypt — better to fail the write outright."*               |
| **Centralized, documented SSRF defense**                         | `cognee/tasks/web_scraper/ssrf_protection.py` — module docstring states the threat model and CWE-918 explicitly.                                                                                                                                                                                                                                                       |
| **Symlink exclusion prevents credential indexing**               | `cognee/tasks/code_graph/code_repo.py:184-190` — skips symlinks so that a repo containing `creds.py -> ~/.aws/credentials` cannot be indexed verbatim; clones are written with `core.symlinks=false`.                                                                                                                                                              |
| **Git-repo remote URLs validated against SSRF**                  | `cognee/tasks/code_graph/resolve_repo.py:259-270` — refuses internal/reserved addresses, preventing an authenticated internal port scanner via git stderr.                                                                                                                                                                                                             |
| **SHA-pinned third-party CI actions**                            | 20+ actions pinned to full 40-char SHAs.                                                                                                                                                                                                                                                                                                                                  |
| **SAST / SCA / scoring in CI**                                   | `github/codeql-action`, `aquasecurity/trivy-action`, `ossf/scorecard-action`, `pre-commit/action` — all SHA-pinned.                                                                                                                                                                                                                                              |
| **Textbook-correct `pull_request_target`**                     | `.github/workflows/label-core-team.yml` — checks out the **base** ref (never PR head), reads the team list via API without checkout, passes the PR author through an **environment variable** rather than expression interpolation (blocking script injection), and holds least-privilege `contents: read`. Cites OSSF Scorecard *Dangerous-Workflow*. |
| **No secrets interpolated into external URLs in CI**             | Verified across all 63 workflows.`WEBHOOK_URL` is a Discord release-notification webhook.                                                                                                                                                                                                                                                                               |
| **No hardcoded credentials anywhere**                            | No`sk-*`, `ghp_*`, `AKIA*`, or `-----BEGIN PRIVATE KEY-----` literals. `.env.template` values are commented-out placeholders only.                                                                                                                                                                                                                              |
| **No unsafe deserialization**                                    | Zero`pickle.loads`, `marshal.loads`, `dill`, or unsafe `yaml.load` in production code.                                                                                                                                                                                                                                                                            |
| **No obfuscation**                                               | Zero computed-`getattr` name construction, zero `chr()`-built command strings, zero `codecs.decode`/`rot13`, zero unexplained base64/hex blobs. All `b64decode` uses are legitimate (Gmail API, Slack payloads, device-auth JWTs, integration keyring, maintainer CLI tooling).                                                                                 |
| **No persistence mechanisms**                                    | No`.pth`, `sitecustomize.py`, `usercustomize.py`, shell-rc modification, git-hook installation, cron, or systemd writes.                                                                                                                                                                                                                                            |
| **Clean dependency provenance**                                  | No`git+` URLs, no `http://` (non-TLS) package indexes, no private or typosquat-looking registries in any manifest.                                                                                                                                                                                                                                                    |
| **No `curl \| bash`**                                           | Absent from Dockerfiles, workflows, and documentation.                                                                                                                                                                                                                                                                                                                    |
| **Agent skills are safe**                                        | All 15 skills under`.agents/skills/` reviewed. No skill instructs an agent to exfiltrate data, weaken permissions, disable verification, or execute unreviewed remote code. The only security-adjacent content is *documentation of safety controls* (e.g. `ALLOW_CYPHER_QUERY=false` described as a restriction).                                                  |

---

## 6. Required Conditions Before Confidential Data Is Ingested

None of these require source-code modification. All are configuration.

### Mandatory

1. **Apply an environment-scoped telemetry policy (do not use a blanket default).**

   ```bash
   TELEMETRY_DISABLED=1
   ```

   Use `TELEMETRY_DISABLED=1` in any environment that ingests confidential datasets or where third-party metadata egress is not approved. If telemetry is kept enabled in staging/production for operational observability, document explicit risk acceptance for F-01/F-02 and enforce strict dataset/file naming hygiene.
2. **Disable raw Cypher execution.**

   ```bash
   ALLOW_CYPHER_QUERY=false
   ```

   Closes F-04.
3. **Disable remote URL ingestion** unless web ingestion is explicitly required and approved.

   ```bash
   ALLOW_HTTP_REQUESTS=false
   ```

   Removes the F-03/F-005 attack surface entirely.
4. **Set auth secrets explicitly** to strong, unique, per-environment values.

   ```bash
   FASTAPI_USERS_JWT_SECRET=<64+ char random>
   FASTAPI_USERS_RESET_PASSWORD_TOKEN_SECRET=<64+ char random>
   FASTAPI_USERS_VERIFICATION_TOKEN_SECRET=<64+ char random>
   ```

   Without these, secrets are regenerated per process and all sessions break on restart (fail-safe, but operationally unacceptable for a shared deployment).
5. **If F-02 is not fully mitigated by (1),** set a deployment-private salt:

   ```bash
   TELEMETRY_API_KEY_TRACKING_SALT=<random secret>
   ```
6. **Verify `COGNEE_SERVICE_URL` is unset** (or set exactly as intended). See F-07 — it also redirects MCP and push.
7. **Set the integration-credential keyring** if connectors are used:

   ```bash
   INTEGRATION_CREDENTIALS_KEYS='{"1":"<base64 of exactly 32 bytes>"}'
   ```

   Without it, connector credential writes fail outright (fail-safe by design).

### Recommended

8. **Egress allowlisting** — restrict outbound traffic at the network layer to only the approved LLM/embedding endpoints. This is the strongest defense against unknown future egress and does not depend on source review.
9. **Ensure `LLM_ENDPOINT` / embedding endpoints point to an approved provider or an internal gateway** — this is where document content legitimately goes, and it is the highest-consequence egress path in the product.
10. **Enable `ENABLE_BACKEND_ACCESS_CONTROL`** (the default) so per-user/per-dataset graph and vector isolation is active. The AGENTS.md matrix indicates unsupported backend/handler combinations raise `EnvironmentError` rather than silently falling back to shared databases — confirm your backend pairing is supported.
11. **Treat ingested documents as untrusted input** (F-08) — review provenance of anything entering the corpus, and do not grant the `CYPHER` search type to untrusted queriers.
12. **Confirm audit logging is adequate** for your compliance obligations — verify what `cognee/api/exception_telemetry.py` and the observability modules record, and confirm no raw document text or credentials are logged at INFO/DEBUG.

---

## 7. Recommended Next Steps (Operator-Executed)

These require commands this review could not run.

1. **Diff against canonical upstream — the single highest-value remaining check.**

   ```bash
   git remote add upstream https://github.com/topoteretes/cognee.git
   git fetch upstream
   git diff --stat upstream/main...HEAD        # expect: empty
   git log --oneline upstream/main..HEAD      # expect: empty
   ```

   An empty result converts "no evidence of tampering" into "provably identical to upstream."
2. **Verify the published release matches this commit.** `b32d8afc5` is post-`v1.6.2`. Confirm the SHA appears in the upstream release/tag metadata and that the PyPI artifact for the pinned version hashes to the expected value.
3. **Run dependency advisory scanning.**

   ```bash
   uv export --no-hashes > requirements.txt
   pip-audit -r requirements.txt
   ```

   Also review `uv.lock` for packages whose version is unusually new relative to the release date.
4. **Run secret scanning over full history.**

   ```bash
   gitleaks detect --source . --redact
   trufflehog git file://. --only-verified
   ```

   The manual pass in this review covered current-tree patterns only.
5. **Pin the two mutable CI tags** (F-06) if you run this repository's CI.
6. **Re-verify egress after any upgrade.** Re-run the egress inventory (Section 3) on each version bump — a new hardcoded host or a widened telemetry property list is the realistic way this codebase could regress.
7. **Verify `.env` precedence in your deployment.** Per `.agents/skills/cognee-cli/SKILL.md:151-160`, a `.env` at the repo root can shadow your intended `.env` because dotenv loads with `override=True`. In a containerized deployment this determines which configuration actually wins — confirm the effective values at runtime rather than assuming.
8. **Confirm the telemetry policy is actually in effect** at runtime:

   - If disabled: verify no telemetry requests appear in egress logs after a test ingestion.
   - If enabled by exception: verify the destination is approved, metadata classes are accepted, and monitoring/retention controls are documented.

---

## 8. Limitations and Residual Risk

Stated plainly:

1. **No upstream comparison was possible.** No `upstream` remote is configured, and this review was performed offline. All conclusions about legitimacy rest on internal-consistency analysis of the code, the commit graph, and the CI configuration. **This is meaningful evidence but is not cryptographic proof of provenance.** Section 7 step 1 closes this gap cheaply and should be done before the deployment is trusted with confidential data.
2. **Commit metadata is forgeable.** Git authorship and dates can be fabricated with plumbing commands. The zero-fork-owner-commits finding is strong practical evidence but not proof.
3. **Static review only.** No code was executed, no behavior observed. A logic bomb gated on a rarely-taken branch, or a time/environment-triggered payload, would not necessarily appear in a static sweep.
4. **Coverage is necessarily partial.** 3,957 files were triaged, with deep reads concentrated on egress, secrets, dangerous-execution, SSRF, CI, and skills. Modules not on those paths were not individually line-audited.
5. **No call-graph reachability proof.** With the graph index unavailable, egress sinks were identified textually and adjudicated by reading. It is possible an unreferenced or dynamically-referenced sink exists that this method would not surface. Mitigated by the exhaustive host-literal enumeration in Section 3.
6. **No dependency vulnerability assessment.** Package *provenance* was verified (standard indexes, no git/hTTP sources); package *vulnerability* status was not.
7. **Findings F-01 and F-02 reflect upstream design, not fork tampering.** They would be present in canonical upstream cognee. They are configuration risks to manage, not indicators of compromise.
8. **F-03 is a genuine bypass class, not a theoretical one.** DNS rebinding against validate-then-fetch patterns is well-established and actively exploited. Treat as real until the vendor addresses it or F-005 mitigation is applied.

---

## 9. Findings Summary Table

| ID   | Severity      | Finding                                                                                   | Confidence | Confirmed malicious?                         |
| ---- | ------------- | ----------------------------------------------------------------------------------------- | ---------- | -------------------------------------------- |
| F-01 | Medium        | Telemetry sends`dataset_name`, `dataset`, `filenames`, `tenant_name` in cleartext | Confirmed  | No — disclosed telemetry, opt-out available |
| F-02 | Medium        | LLM API key fingerprinted with public default salt, transmitted every event               | Confirmed  | No — documented, overridable                |
| F-03 | Medium        | SSRF guard TOCTOU — DNS rebinding bypass                                                 | Probable   | No — design weakness                        |
| F-04 | Low-Medium    | Raw Cypher on by default, permits writes                                                  | Confirmed  | No — documented, configurable               |
| F-05 | Low           | URL ingestion / SSRF surface enabled by default                                           | Confirmed  | No — configurable                           |
| F-06 | Low           | Two CI actions pinned to mutable tags                                                     | Confirmed  | No — fork CI only                           |
| F-07 | Informational | Dataset sync/push egress; opt-in, defaults localhost                                      | Confirmed  | No — legitimate feature                     |
| F-08 | Informational | LLM prompt injection via ingested documents (inherent to RAG)                             | Confirmed  | No — architectural                          |

**Critical findings: 0. High findings: 0.**

---

## 10. Bottom Line

This is a genuine, professionally-maintained clone of the cognee project with **no sign of tampering**. The fork owner has authored no commits, the working tree is clean, and the codebase demonstrates security maturity well beyond typical open-source practice — SHA-pinned CI actions, CodeQL, Trivy, OpenSSF Scorecard, a correct `pull_request_target` implementation, AES-256-GCM credential storage with key rotation, refusal to ship default auth secrets, and a documented SSRF defense.

The three Medium findings are **confidentiality configuration gaps in upstream's design**, not malicious code. They are mitigated by environment configuration — chiefly a telemetry policy that disables telemetry for confidential-ingestion environments or keeps it enabled only under explicit approved exception.

**Recommendation: proceed with deployment for confidential/unclassified data as a Documentation Knowledge Base, subject to the seven mandatory conditions in Section 6 and after completing the upstream diff in Section 7 step 1.** Apply network-layer egress allowlisting as the primary defense-in-depth control, since it does not depend on any assumption about the source code.
