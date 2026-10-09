---
name: FR-0001-keyed-telemetry-pseudonymization
primary: cognee/shared/utils.py
tests: cognee/tests/unit/shared/test_telemetry_pseudonymization.py
skills: security-review, lint-compliance, cognee-cli
status: implemented
priority: High
sprint: Q4-2026
assignee: John Castano
completed_on: 2026-10-02
completion_evidence: "Targeted FR-0001 telemetry/CLI suite passed locally: 57 passed in 0.83s (54 original + 3 new: salt deprecation, pbkdf2 guard, fail-closed unwritable key). TELEMETRY_CLEARTEXT_KEYS built from AST scan of 88 call sites."
workstream_action_item_ref:
---

# Feature Request: Pseudonymize telemetry with a local key so it can stay on for confidential use

**ID:** FR-0001
**Status:** Implemented
**Priority:** High
**Raised by:** Security review of the `securityReview` branch ([docs/code-review/cognee-fork-security-review.md](../../docs/code-review/cognee-fork-security-review.md), findings F-01 and F-02)
**Date:** 2026-10-02
**Target milestone:**
**Sprint:**
**Assignee:**

---

## Problem

Operators running cognee as a confidential knowledge base must choose between observability and confidentiality. Product telemetry sends user-chosen names in cleartext to `https://test.prometh.ai`, including dataset names, uploaded filenames and tenant names (F-01, 9 call sites). It also sends a PBKDF2 fingerprint of the full `LLM_API_KEY` built with a public default salt (F-02). The security review's only complete mitigation is `TELEMETRY_DISABLED=1`, which removes all usage and error telemetry. That includes the API error events from `cognee/api/exception_telemetry.py`, which exist because self-hosted logs are never seen.

Code inspection found two more weaknesses that make the current "sanitized" fields unreliable:

1. **Fingerprints can be reversed.** `_fingerprint()` is `uuid5(NAMESPACE_OID, value)`, an unkeyed hash. Anyone can hash a guessed name such as `main_dataset` or `Q3_layoff_plan.docx` and match it against captured telemetry.
2. **Sanitizing uses a list of blocked field names.** Only the keys in `TELEMETRY_SANITIZED_PROPERTIES = ["url", "session_id", "session_ids", "datasets"]` are hashed. Any new call site that adds a differently named field leaks it by default. That is how F-01's scalar `dataset_name`, `dataset`, `filenames` and `tenant_name` got through.

Without this change, confidential deployments must disable telemetry entirely, and every upstream release can add a new cleartext field without anyone noticing.

---

## Proposed Solution

Replace both the unkeyed fingerprint and the PBKDF2 API-key ID with an **HMAC-SHA256 keyed by a secret that never leaves the deployment**. Switch to a **list of allowed fields that fails closed**: any string value not explicitly allowed is pseudonymized. The real names stay on local disk in cognee's relational DB, as they do today. The operator links a dashboard pseudonym back to a real name by recomputing the HMAC locally. **No reverse-map file is created or stored.**

### Decisions (settled in planning)

| # | Decision |
| --- | --- |
| D1 | Obfuscation is unconditional whenever an event is sent, with no on/off setting. `ENV=test`/`dev` and `TELEMETRY_DISABLED` already prevent sending, so local dev is unaffected. |
| D2 | Use a list of allowed fields, not blocked ones. Strings not on the list are pseudonymized. |
| D3 | `api_key_tracking_id = HMAC(local key, LLM_API_KEY)`. Keep `api_key_hash` as an alias of the new value. Remove the PBKDF2 derivation. |
| D4 | Key resolution order: `TELEMETRY_PSEUDONYM_KEY` env var, then an auto-generated `~/.cognee/.telemetry_key` (0600), then **drop the event**. Never fall back to the unkeyed hash or cleartext. Deprecate `TELEMETRY_API_KEY_TRACKING_SALT`: ignore it and log a warning once. |
| D5 | Cleartext rule: numbers, booleans and `None` pass. UUID strings pass. Strings pass only if the key is in `TELEMETRY_CLEARTEXT_KEYS` **and** the value matches `^[A-Za-z0-9_.:/{} -]{0,64}$`. Everything else is pseudonymized. Lists and dicts are processed recursively. A unit test pins the contents of the allowed list. |
| D6 | Shape the change as an upstream PR to `topoteretes/cognee`, with a fork fallback (see Architecture Notes). |
| D7 | Local lookup is an SDK function plus a CLI subcommand. No HTTP endpoint. Reverse lookup is out of scope. |

### Interfaces

- **Env var (new):** `TELEMETRY_PSEUDONYM_KEY`, a base64 string that decodes to at least 32 bytes.
- **Env var (deprecated):** `TELEMETRY_API_KEY_TRACKING_SALT` is ignored, with a one-time warning.
- **SDK (new):** `cognee.telemetry_pseudonym(value: str) -> str` returns the exact value telemetry would send for `value`.
- **CLI (new):** `cognee-cli telemetry pseudonym <value>` prints the same value.
- **Payload format:** pseudonymized strings are `hmac:<32 hex chars>` (HMAC-SHA256, truncated to 16 bytes).

---

## User Stories

- As a **security owner of a confidential cognee deployment**, I want **telemetry to carry no recoverable dataset names, filenames, tenant names or API-key-derived identifiers** so that **I can keep telemetry enabled without accepting F-01 and F-02.**
- As an **operator investigating an incident**, I want to **compute the telemetry pseudonym of a known dataset or filename on my own host** so that **I can find its activity and errors in the analytics data without a stored reverse map.**
- As a **platform engineer running several replicas or ephemeral containers**, I want to **inject one shared pseudonym key from my secret manager** so that **pseudonyms stay stable across restarts and replicas.**
- As a **cognee maintainer**, I want **new telemetry fields to be pseudonymized by default** so that **a new call site cannot reintroduce a cleartext leak without an explicit, reviewed allowed-list change.**

---

## Acceptance Criteria

Implementation evidence from this branch:
- `cognee/shared/utils.py` now uses keyed HMAC pseudonyms with fail-closed telemetry behavior and API-key domain separation.
- `cognee/cli/commands/telemetry_command.py` adds `cognee-cli telemetry pseudonym <value>`.
- `cognee/__init__.py` exports `telemetry_pseudonym`.
- New and updated tests passed in a targeted run:
  `cognee/tests/unit/shared/test_telemetry_dataset_names.py`,
  `cognee/tests/unit/shared/test_telemetry_tracking.py`,
  `cognee/tests/unit/shared/test_telemetry_identity.py`,
  `cognee/tests/unit/shared/test_telemetry_pseudonymization.py`,
  `cognee/tests/test_telemetry.py`,
  `cognee/tests/unit/api/v1/improve/test_improve_orchestration.py::test_telemetry_puts_session_ids_under_the_sanitized_key`,
  `cognee/tests/unit/api/v1/remember/test_remember_improve_result.py::test_telemetry_never_carries_raw_session_ids`,
  `cognee/tests/cli_tests/cli_unit_tests/test_cli_main.py`,
  `cognee/tests/cli_tests/cli_unit_tests/test_telemetry_command.py`.

- [x] For every call site listed in F-01, `send_telemetry()` sends no string value of `dataset_name`, `dataset`, `filenames` (each element) or `tenant_name` in cleartext. Each sent value matches `^hmac:[0-9a-f]{32}$`.
- [x] `_fingerprint()`'s unkeyed `uuid5` is removed from the telemetry path. Grepping `cognee/shared/utils.py` for `uuid5(` finds no use inside sanitization.
- [x] A string under a key not in `TELEMETRY_CLEARTEXT_KEYS` is pseudonymized. A string under an allowed key that fails the shape regex is also pseudonymized.
- [x] `int`, `float`, `bool`, `None` and UUID-shaped strings pass unchanged under any key.
- [x] A unit test asserts the exact set in `TELEMETRY_CLEARTEXT_KEYS`.
- [x] `api_key_tracking_id` equals `"ak_" + HMAC-SHA256(api-key subkey, LLM_API_KEY)[:16].hex()`. `api_key_hash` equals the same value. With an empty `LLM_API_KEY` both are `""`. `hashlib.pbkdf2_hmac` is no longer called.
- [x] Same input and same key always give the same pseudonym. Changing the key changes every pseudonym.
- [x] With `TELEMETRY_PSEUDONYM_KEY` set, that key is used and no key file is created.
- [x] With the env var unset and a writable home directory, `~/.cognee/.telemetry_key` is created with mode `0o600`, written atomically, and reused on the next call and in the next process.
- [x] With the env var unset and the key file impossible to read or create, `send_telemetry()` schedules **no** HTTP request and logs at debug level. It never raises to the caller.
- [x] A `TELEMETRY_PSEUDONYM_KEY` that is not valid base64 or decodes to fewer than 32 bytes is treated as unavailable: the event is dropped and a warning is logged once.
- [x] Setting `TELEMETRY_API_KEY_TRACKING_SALT` logs one deprecation warning per process and does not change any output.
- [x] `cognee.telemetry_pseudonym("x")` equals the value `send_telemetry()` sends for a non-allowed key holding `"x"`.
- [x] `cognee-cli telemetry pseudonym "Q3_layoff_plan_FINAL.docx"` prints exactly one line, `hmac:<32 hex>`, and exits 0. It works when `TELEMETRY_DISABLED=1` is set.
- [x] No HTTP route exposes pseudonym computation.
- [x] Every property that `send_api_exception_telemetry()` emits (`endpoint`, `exception_type`, `status_code`, `cognee_version`, `error_name`, `improperly_defined_exception`) arrives unchanged for the existing exception-telemetry tests.
- [x] `uv run ruff check .`, `uv run ruff format --check .` and `uv run pytest cognee/tests/unit/ -v` pass.

---

## Scope

### In scope

- HMAC-based pseudonymization and the allowed-list sanitizer in `cognee/shared/utils.py`.
- Key resolution from the env var, then the 0600 file, then dropping the event, with domain-separated subkeys for value pseudonyms and the API-key ID.
- Replacing the PBKDF2 `api_key_tracking_id` with the HMAC version and deprecating the salt env var.
- A baseline `TELEMETRY_CLEARTEXT_KEYS` built by an AST scan of every `send_telemetry(` call site, with each allowed key justified in the PR description.
- `cognee.telemetry_pseudonym()` and `cognee-cli telemetry pseudonym`.
- `.env.template` documentation for the new and deprecated variables.
- A minimal example under `examples/guides/` and its `examples/README.md` entry (AGENTS.md rule for new public APIs).
- Updating existing tests that import `TELEMETRY_SANITIZED_PROPERTIES` or test the salt behaviour.

### Out of scope

- Reverse lookup (listing a user's datasets and data items and matching against a pasted `hmac:` value). This is a possible follow-up FR.
- Any HTTP endpoint for pseudonyms.
- Changing the telemetry destination, transport or event set.
- Pseudonymizing identity fields that `send_telemetry()` builds itself: `user_id`, `tenant_id`, `anonymous_id` and `persistent_id` are UUIDs or constants, and `telemetry_origin` is operator-set.
- OpenTelemetry tracing (`tracing` extra) and logs.
- Rotating the key. A rotation is simply a new key; old pseudonyms stop matching.
- The F-03 to F-08 findings.

---

## Affected Components

| File or module | Change type | Notes |
| --- | --- | --- |
| `cognee/shared/utils.py` | Modify | Replace `TELEMETRY_SANITIZED_PROPERTIES`/`_fingerprint`/`_sanitize_nested_properties` with the allowed-list sanitizer, `TELEMETRY_CLEARTEXT_KEYS`, key resolution and HMAC helpers. Rewrite `_get_api_key_tracking_id()` and keep its name, since `cognee/tests/test_telemetry.py` patches it. Drop the event in `send_telemetry()` when no key is available. |
| `cognee/__init__.py` | Modify | Export `telemetry_pseudonym`. |
| `cognee/cli/commands/telemetry_command.py` | New | `telemetry` command with a `pseudonym` subcommand. Must not import the heavy cognee runtime. |
| `cognee/cli/_cognee.py` | Modify | Register the command in `_discover_commands()`. |
| `.env.template` | Modify | Document `TELEMETRY_PSEUDONYM_KEY` next to `#TELEMETRY_DISABLED=1` (around L514), and the salt deprecation. |
| `cognee/tests/unit/shared/test_telemetry_pseudonymization.py` | New | Sanitizer, key resolution, fail-closed and allowed-list pin tests. |
| `cognee/tests/unit/shared/test_telemetry_dataset_names.py` | Modify | Assert the `hmac:` format instead of the `fp:` uuid5 format. |
| `cognee/tests/unit/shared/test_telemetry_tracking.py` | Modify | Replace the salt test with key-based tests. |
| `cognee/tests/unit/api/v1/improve/test_improve_orchestration.py` (~L515) | Modify | Imports `TELEMETRY_SANITIZED_PROPERTIES`. |
| `cognee/tests/unit/api/v1/remember/test_remember_improve_result.py` (~L255) | Modify | Imports `TELEMETRY_SANITIZED_PROPERTIES`. |
| `cognee/tests/test_telemetry.py` | Verify | Patches `_get_api_key_tracking_id`, which must still exist. |
| `cognee/tests/cli_tests/` | New test | CLI subcommand output and exit code. |
| `examples/guides/telemetry_pseudonym.py`, `examples/README.md` | New / Modify | Minimal usage example. |

F-01 call sites; their code stays unchanged, and they should be covered by tests or verified manually:
`cognee/api/v1/remember/remember.py` (dataset_name ×3), `cognee/api/v1/forget/forget.py`, `cognee/api/v1/export/export.py`, `cognee/api/v1/improve/improve.py`, `cognee/api/v1/push/push.py`, `cognee/api/v1/llm/routers/get_llm_router.py` (`filenames`), `cognee/api/v1/permissions/routers/get_permissions_router.py` (`tenant_name`).

---

## Architecture Notes

- **Data flow:** unchanged apart from sanitizing. `send_telemetry()` → sanitize `additional_properties` with the keyed HMAC → build the payload → fire-and-forget POST. A new early return happens when no key is available.
- **Key derivation:** derive two subkeys from the one local secret for domain separation, so a value pseudonym can never equal an API-key ID: `k_value = HMAC(secret, b"cognee.telemetry.pseudonym.v1")` and `k_apikey = HMAC(secret, b"cognee.telemetry.api-key.v1")`. Use only the standard library (`hmac`, `hashlib`, `secrets`, `base64`).
- **Key file:** `~/.cognee/.telemetry_key`, next to the existing `.persistent_id`. Create it atomically (`os.open` with `O_CREAT | O_EXCL | O_WRONLY`, mode `0o600`). If two processes race to create it, the loser reads the winner's file. Cache the resolved key per process. Do **not** copy the `.persistent_id` write pattern, which uses default permissions.
- **Cost:** HMAC replaces 100,000 PBKDF2 iterations per event, so telemetry gets cheaper.
- **No new dependencies.**
- **Public API:** adds one SDK function, one CLI subcommand and one env var, and deprecates one env var. No changes to MCP tool schemas or HTTP routes.
- **Upstream compatibility (D6):**
  - Pseudonymized strings change from `fp:<uuid5>` (lists) or bare uuid5 (scalars) to `hmac:<hex>`. Consumers that read the `fp:` prefix to tell fingerprints from IDs must also accept `hmac:`. Call this out in the PR and changelog.
  - Upstream loses grouping by API key across *all* installs. Grouping across a fleet remains available when an operator shares one `TELEMETRY_PSEUDONYM_KEY`. This is the main point to negotiate with maintainers.
  - Follow CLAUDE.md: branch from `dev`, conventional PR title (for example `fix(telemetry): pseudonymize properties with local HMAC key`), DCO sign-off. Fork PRs are exempt from the Linear `COG-` key check.
  - **Fork fallback:** if upstream declines, carry the same patch in the fork, limited to `cognee/shared/utils.py`, the new CLI command and tests, so rebasing stays cheap.
- **ADR:** not required for the upstream PR. If the fork carries the patch long-term, record that decision in an ADR.

---

## Security Considerations

- **User-supplied input:** dataset names, filenames and tenant names are attacker-influenced strings. They are only hashed, never interpolated or executed. The shape regex stops allowed fields from carrying free text.
- **Secrets:** introduces a new local secret. It must never be logged, sent or included in error messages. The file must be 0600, and the env var must be documented as a secret. The `LLM_API_KEY` goes only into HMAC input, never anywhere else.
- **Fail closed:** a missing or invalid key drops the event. No code path falls back to the unkeyed hash or cleartext. Add a test for this.
- **Guessing attacks:** without the key, a captured pseudonym can't be tested against guessed names or API keys. With the key, an operator can test names locally, which is intended. No network endpoint computes pseudonyms, so API access does not grant that ability.
- **Correlation across deployments:** removed by default because each deployment has its own key. Operators bring it back only within their own fleet by sharing a key.
- **Outbound requests:** none added. The destination is unchanged.
- **File system:** writes one file under `~/.cognee`. The path is fixed, so there is no path-traversal surface.
- **Supply chain:** no new dependencies.
- **Residual risk:** pseudonyms are still stable identifiers within a deployment, so the frequency and timing of activity on one dataset remain visible. Event names, counts and allowed enum values remain cleartext by design.

---

## Testing Requirements

### Unit tests

- Sanitizer: a key not on the allowed list holding a string → `hmac:`; an allowed key with an identifier-shaped value → passes; an allowed key with `"Project Aurora — Hostile Takeover"` → `hmac:`; numbers, booleans, `None` and UUID strings pass under any key; nested lists and dicts are processed recursively; a list mixing UUIDs and names (the existing `test_telemetry_dataset_names.py` case).
- Pin test: `TELEMETRY_CLEARTEXT_KEYS == {…exact baseline…}`.
- Determinism: same value and key → same output; different key → different output; value pseudonym ≠ API-key ID for the same input (domain separation).
- Key resolution: env var wins; generated file has mode `0o600` and is reused across calls and simulated processes; unreadable file or read-only home → event dropped with no task scheduled (patch `asyncio` loop `create_task` or `_send_telemetry_request`); invalid base64 or a short key → dropped with one warning.
- `api_key_tracking_id`: matches the HMAC formula; `api_key_hash` equals it; `""` when `LLM_API_KEY` is unset; `pbkdf2_hmac` is not called (patch it to raise).
- Salt deprecation: setting `TELEMETRY_API_KEY_TRACKING_SALT` logs one warning and changes no output.
- Every F-01 call site: build the `additional_properties` dict the site produces, sanitize it, and assert no sensitive field is cleartext.
- `telemetry_pseudonym()` matches what `send_telemetry()` sends for the same value.
- Exception telemetry: existing `cognee/tests/unit/api/test_exception_telemetry.py` passes unchanged.

### Integration tests

- CLI: `cognee-cli telemetry pseudonym <value>` with `TELEMETRY_PSEUDONYM_KEY` set prints the expected `hmac:` line and exits 0, including with `TELEMETRY_DISABLED=1`.
- End to end with a patched sender: run `remember()` on a dataset named `Q3_layoff_plan_FINAL` with `ENV` unset and capture the payload passed to `_send_telemetry_request`. The name must not appear anywhere in `json.dumps(payload)`.

### Manual verification steps

1. Set `TELEMETRY_PSEUDONYM_KEY=$(python -c "import secrets,base64;print(base64.b64encode(secrets.token_bytes(32)).decode())")` and unset `ENV` and `TELEMETRY_DISABLED`.
2. Run `uv run cognee-cli remember "test" -d "Project Aurora"` while capturing egress with a local proxy or a patched `proxy_url`.
3. Confirm the captured body contains no `Project Aurora`, and that its dataset field equals the output of `uv run cognee-cli telemetry pseudonym "Project Aurora"`.
4. Confirm `api_key_tracking_id` changes when `TELEMETRY_PSEUDONYM_KEY` changes and the `LLM_API_KEY` does not.
5. Unset `TELEMETRY_PSEUDONYM_KEY`, run step 2, and confirm `~/.cognee/.telemetry_key` exists with `-rw-------` permissions.
6. Make `~/.cognee/.telemetry_key` unreadable, rerun step 2, and confirm no telemetry request is sent and the command still succeeds.
7. Update F-01 and F-02 in [docs/code-review/cognee-fork-security-review.md](../../docs/code-review/cognee-fork-security-review.md) to reference this FR once it is merged.

---

## Open Questions

| Question | Best guess / status |
| --- | --- |
| Exact baseline for `TELEMETRY_CLEARTEXT_KEYS` | **Resolved.** Built via AST scan of all 88 `send_telemetry()` call sites (2026-10-02). 52 keys allowed; sensitive keys (`dataset_name`, `dataset`, `filenames`, `tenant_name`, `session_id`, `session_ids`, `query`, `url`, etc.) excluded. Exception-telemetry keys (`endpoint`, `exception_type`, `status_code`, `cognee_version`, `error_name`, `improperly_defined_exception`) included. Pin test updated. |
| Will upstream accept losing grouping by API key across all installs? | [unresolved] Negotiate in the PR. The fallback is a fork-only patch (D6). |
| Should `user_properties` (`user_id`, `tenant_id`) also go through the sanitizer for defence in depth? | Best guess: no. They are UUIDs or the constant `"Single User Tenant"`, which already pass the UUID or allowed-list rule. Add a test that asserts this. |
| Pseudonym length: 16 bytes (32 hex) enough? | Best guess: yes. Collisions are negligible at telemetry volumes, and the value stays short in dashboards. |
| Does `cognee-cli` have a nested-subcommand pattern to copy for `telemetry pseudonym`? | [unresolved] Check `datasets_command.py` and `sessions_command.py` for an existing subparser pattern before writing a new one. |

---

## References

- [docs/code-review/cognee-fork-security-review.md](../../docs/code-review/cognee-fork-security-review.md): F-01, F-02, Section 6 telemetry policy
- [cognee/shared/utils.py](../../cognee/shared/utils.py): `TELEMETRY_SANITIZED_PROPERTIES`, `_fingerprint`, `_sanitize_nested_properties`, `_get_api_key_tracking_id`, `send_telemetry`
- [cognee/api/exception_telemetry.py](../../cognee/api/exception_telemetry.py): existing policy of leaving messages out of error telemetry
- RFC 2104: HMAC
