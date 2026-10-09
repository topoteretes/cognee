# Bug report: unrecoverable daemon-endpoint wedge blocks all indexing with a non-actionable error

**Date:** 2026-10-03
**Reported by:** user session (indexing a new repo, `cognee`)
**Status:** diagnosed, operator-recovered, **not fixed** — no code change made
**Build:** `dev`, fingerprint `ab28b2e56a5cd7c5abb2ff8ca31d9c962623fa53f011469e1b5fd14843c68974`
**Platform:** macOS 26.6.2, arm64, 16 GB RAM
**Repo state:** `main` @ `4237c8c7`, clean working tree
**Severity:** high — total loss of function, indefinite, no self-recovery, no actionable diagnostic

---

## 1. Summary

A long-lived daemon can lose its socket-identity marker file while continuing to
run. Once that happens, **every** CBM entry point — MCP `index_repository`, the
graph-UI `POST /api/index` route, and `codebase-memory-mcp cli` — fails
permanently with an error that names neither the cause nor a remedy. The
condition is unrecoverable without manually killing the daemon and deleting
socket files out from under it.

The failure is **not** specific to the repository being indexed. It blocks all
indexing machine-wide, which makes it look like a per-repo problem to the user.

## 2. What the user sees

Three different surfaces, three different messages, none actionable:

| Surface | Message |
|---|---|
| Graph UI | `Indexing failed` / `daemon index operation failed` |
| MCP `index_repository` | (same job result, surfaced via `/api/index-status`) |
| `cli index_repository` | `CBM CLI could not start because a pre-coordination or unverified CBM generation is active; close all CBM sessions and commands, then retry` |
| daemon log | `index.supervisor.worker_failed outcome=exit_nonzero exit_code=1` |
| worker log | `CBM index worker could not start: a pre-coordination or unverified CBM generation is active` |

The CLI message is actively misleading: it instructs the user to "close all CBM
sessions and commands." At the time of the report there was exactly one daemon
and the user had done nothing wrong. Following the instruction does not help,
because there is no session left to close.

## 3. Reproduction

Deterministic once the endpoint directory reaches the bad state.

### 3.1 Observed timeline

Worker logs in `~/.cache/codebase-memory-mcp/logs/.worker-log-*` show the
failure is repo-independent — it began affecting *all* repos:

| First seen | Target repo |
|---|---|
| 2026-10-02 14:26 | `kiro-ecosystem-graph` |
| 2026-10-02 14:47 | `cognee` |
| 2026-10-03 12:32 | `cognee` |
| 2026-10-03 14:15 | `cognee` |
| 2026-10-03 14:35 | `cognee` |

Every one of these is the same build fingerprint, so this is runtime state, not
a version-skew problem.

### 3.2 Minimal reproduction of the wedge

```sh
# Terminal A — establish a live daemon
codebase-memory-mcp daemon start

# Inspect the endpoint namespace
ls -la /private/tmp/cbm-daemon-501/
# healthy:
#   srw-------  2 ... cbm-<key>.anc
#   srw-------  2 ... cbm-<key>.sock
#   -rw-------  1 ... cbm-<key>.sock.identity      <-- PRESENT when healthy
#   -rw-------  1 ... cbm-<key>.lifetime.lock

# Remove only the identity marker, leaving the daemon running
rm /private/tmp/cbm-daemon-501/cbm-<key>.sock.identity

# Terminal B — any entry point now fails, forever
codebase-memory-mcp cli index_repository '{"repo_path":"/tmp/tiny-repo"}'
# codebase-memory-mcp: CBM CLI could not start because a pre-coordination or
# unverified CBM generation is active; close all CBM sessions and commands, then retry
```

### 3.3 Confirming the state

```sh
stat -f '%N links=%l type=%HT inode=%i' /private/tmp/cbm-daemon-501/cbm-*.sock \
                                                 /private/tmp/cbm-daemon-501/cbm-*.anc
```

Broken state — both names point at one inode, and the marker is absent:

```
cbm-c888acc3ae367a1e.anc  links=2 type=Socket inode=209984041
cbm-c888acc3ae367a1e.sock links=2 type=Socket inode=209984041
# cbm-c888acc3ae367a1e.sock.identity  -> does not exist
# cbm-c888acc3ae367a1e.sock.pending   -> does not exist
```

Healthy state, after recovery — same `nlink=2` coupling, but the marker exists:

```
cbm-c888acc3ae367a1e.anc  links=2 type=Socket inode=217594199
cbm-c888acc3ae367a1e.sock links=2 type=Socket inode=217594199
# cbm-c888acc3ae367a1e.sock.identity  -> present, 104 bytes
```

The lifetime reservation must also be flock-held by the live daemon. In the
broken state it was present on disk but **unheld** by any process — verified by
attempting `flock(LOCK_SH|LOCK_NB)` from an independent process, which succeeded,
versus post-recovery where it returned `EWOULDBLOCK`.

## 4. Root cause

### 4.1 The refusal path

`cbm_daemon_ipc_local_transition_seal_legacy()` (`src/daemon/ipc.c:3264`) is the
gate every process passes through before doing daemon work. It probes the
lifetime reservation and, if unheld, delegates to
`posix_stale_generation_cleanup_locked()`:

```c
int lifetime = cbm_daemon_ipc_lifetime_reservation_probe(transition->endpoint);
int result = lifetime == 1   ? 1
             : lifetime == 0 ? posix_stale_generation_cleanup_locked(transition->endpoint)
                             : -1;
```

Cleanup can reconstruct a missing identity marker only from a surviving
`sock.pending` record. With **both** records absent, control reaches the anchor
branch (`src/daemon/ipc.c:2448`):

```c
if (anchor_state == 1) {
    if (anchor_status.st_nlink != 1 || ...) {
        result = -1;
        goto cleanup_done;
    }
}
```

The `.anc` anchor is hard-linked to `.sock` in the committed publication, so
`st_nlink == 2`. Cleanup requires `nlink == 1` because it expects to own a
single unlinked link, and correctly refuses to guess. It returns `-1`, the gate
fails closed, and each caller prints its own generic message:

- `src/main.c:2781` — index worker
- `src/main.c:2640` — local CLI
- `src/ui/http_server.c:1116` — graph UI job thread

### 4.2 Why it never self-heals

The daemon at fault was still alive and still listening on the socket inode
(`lsof` showed it holding the `.anc` socket, started 2026-09-24 11:13, i.e. nine
days before the report). A live process never re-publishes or re-validates its
own marker, so the missing file is never noticed, and no code path re-creates
it.

Meanwhile every new client and worker independently reaches the same `-1` and
refuses. Because the daemon holds the socket open, even deleting the socket
files by hand does not release it — the daemon must be killed first. The
recovery therefore requires knowledge that is not present in any error message,
which is the core of the defect.

### 4.3 Contributing factor: the marker has no integrity guarantee

The marker is an ordinary 104-byte regular file in a world-writable directory
(`/private/tmp`). Its deletion is not detectable by the daemon, and nothing
guards the invariant. Any of the following removes it: OS temp-directory
reaping, a cleanup script, a second tool sharing `/private/tmp`, or an operator.
The symptom is identical in every case and is indistinguishable from a
protocol-level attack.

## 5. Impact

- **Total, indefinite loss of indexing** for every project, with no in-product
  recovery.
- **Misattribution.** The failure surfaces against whichever repo the user
  happened to try, so it reads as a per-repo problem. In this report the user
  reasonably believed `cognee` was the problem.
- **Recovery cost.** Requires `ps`/`lsof` forensics plus manual deletion of
  internal socket files, then acceptance that all live MCP sessions drop.
- **Silent and permanent.** Nothing degrades gracefully; there is no degraded
  mode and no retry.

## 6. Operator recovery (verified)

```sh
# 1. Find the holder
ps aux | grep cbm-daemon-internal
lsof -U | grep cbm-daemon-501

# 2. Stop the wedged daemon (clean SIGTERM; exited in ~400ms)
kill <daemon-pid>

# 3. Remove the orphaned publication. The daemon must already be dead —
#    it holds the socket inode open and will not rebind.
rm -f /private/tmp/cbm-daemon-501/cbm-<key>.sock \
      /private/tmp/cbm-daemon-501/cbm-<key>.anc

# 4. Republish cleanly
codebase-memory-mcp daemon start
```

Do **not** delete `.lock`, `.startup-v2.lock`, or `.lifetime.lock`; they are
correctly reusable and their removal is unnecessary.

### Verification after recovery

| Check | Before | After |
|---|---|---|
| `sock.identity` | missing | present, 104 B |
| `sock` / `anc` | shared inode, orphaned | shared inode 217594199, live |
| `lifetime.lock` flock | free | held by new daemon |
| `lock`, `startup-v2.lock` | free | free (correctly released post-startup) |
| `cli index_repository` | `pre-coordination or unverified CBM generation is active` | `status: indexed`, 19 nodes / 20 edges |
| `index.supervisor.reap` | `exit_nonzero exit_code=1` + `worker_failed` | `clean exit_code=0` |

New daemon: `pid 19535`, `permanent`, build `ab28b2e56a5c...` — matching the
fingerprint of the workers that had been failing, confirming runtime state as
the sole variable.

## 7. Suggested fixes

Not implemented. In rough priority order.

1. **Make the daemon notice and repair its own marker.** On a periodic tick or
   before each accept, verify that `sock.identity` still exists and matches the
   listening inode; if not, republish. This converts a permanent outage into a
   transient blip and removes the operator step entirely.

2. **Never let cleanup fail closed without a route forward.** The
   `anchor_status.st_nlink != 1` branch is correct as a security decision — it
   refuses to unlink an inode it cannot prove it owns. But it should be paired
   with a distinct, actionable diagnostic rather than the shared
   "pre-coordination or unverified generation" string, e.g. naming the endpoint
   path and the exact recovery command. Distinguish at least:
   - lifetime reservation actively held by another generation (genuinely busy),
   - marker absent and reconstruction impossible (this bug),
   - namespace state unverifiable (permissions/ownership).

3. **Report the reason at the surface the user is looking at.** The UI collapses
   every non-zero return to `daemon index operation failed`
   (`src/ui/http_server.c:1116`), discarding the worker's actual message, which
   *is* specific. Propagating it would have made this a five-minute diagnosis.

4. **Harden marker durability.** Write the marker and `fsync` it before the
   socket is published, so it cannot be observed missing after a crash. Consider
   holding the marker on an open fd for the daemon's lifetime so it is never a
   deletable pathname.

5. **Offer a supported repair command.** `codebase-memory-mcp daemon repair`
   (or extend `daemon status`) to detect this exact state and perform recovery,
   rather than requiring the operator to derive it.

### Tests to add

- Marker removed while daemon is live → next worker starts successfully (no
  operator intervention) once fix 1 lands.
- Endpoint in the `nlink == 2` + no-marker + no-pending state → error message
  names the endpoint path and the recovery command, rather than the generic
  string.
- UI `POST /api/index` failure → response body carries the worker's message,
  not the fixed placeholder.
- Regression guard: `cbm_gitignore_match_result` semantics are unrelated but see
  §9 — do not conflate the two.

## 8. Open questions

- **What removed the marker?** Undetermined. `/private/tmp` reaping, external
  cleanup tooling, and operator action are all consistent with the evidence. No
  deletion audit exists, so this cannot be answered after the fact. Worth
  deciding whether the product needs one.
- **Did other endpoints wedge?** Only `cbm-daemon-501` was inspected. A
  per-endpoint sweep of `$TMPDIR` on other machines would establish prevalence.
- **Is `locks=2` on `.anc` itself correct long-term?** It is the committed
  publication as designed, but it is also the exact condition that trips the
  `nlink != 1` guard. The two are in tension and deserve an explicit comment.

---

## 9. Related finding: unanchored `.cbmignore` pattern silently drops source

Found during triage of the same index attempt; **not** a defect in this codebase
— the behavior is documented and correct. Recorded because the failure mode is
easy to hit and expensive to notice.

`.cbmignore` follows gitignore semantics. Per `docs/cbmignore.md:35`, a pattern
containing no `/` **matches at any depth**. A repo's `.cbmignore` contained:

```gitignore
data/
```

intended to exclude one top-level runtime directory. Because the pattern is
unanchored, it excluded **every** directory named `data` at any depth — silently
discarding **84 tracked code files** (83 `.py`, 1 `.ts`), including
`cognee/infrastructure/data/chunking/*.py` (the Default/Haystack/Langchain
chunk engines) and `cognee-frontend/src/data/prompts.ts`.

The indexing run still **succeeded** and reported healthy node/edge counts, so
the loss is invisible without deliberately cross-checking
`check_index_coverage` against the file list.

Fix is to anchor the pattern:

```gitignore
/data/
```

Two supporting notes for the docs:

- **Case sensitivity is undocumented.** `src/discover/gitignore.c:181` compares
  bytes exactly (`if (*pat != *str) return false;`), and
  `glob_match_charclass` (line 112) uses raw `>=`/`<=` on `char`. Pattern
  matching is therefore **case-sensitive**, and `[a-z]` does not match `A-Z`.
  `docs/cbmignore.md` does not state this, so users cannot know whether to write
  `*.pdf` or `*.pdf` + `*.PDF`. Worth documenting; a repo author had explicitly
  flagged it as unverified in a comment.
- **`examples/demos/**/data/` becomes redundant** once `data/` is anchored.
  Harmless, but worth pruning.