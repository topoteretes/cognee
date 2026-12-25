# ADR-0005: Keep the team stack's databases on Docker volumes, one stack per name

## Status

Accepted (FR-0036, 2026-12-24)

## Context

The team stack kept its SQLite, Ladybug and LanceDB files in a host folder,
`~/.cognee/team-local/`, mounted into the container. On macOS, Docker Desktop
shares host folders with containers over virtiofs.

Building a graph from a multi-chunk document failed there with `Checkpoint failed`:
a read of the `.lbug.shadow` file returned 0 of 4,096 bytes. Ladybug then refuses all
writes until it is reopened.

- The same image and synthetic document failed in 4 of 5 fresh datasets on the host
  folder and in none of 7 on a Docker volume.
- In the failure examined byte by byte, the read was at position 122,880 of a file that
  held 135,432 bytes when read from macOS. The bytes existed; the container was told
  that the file had ended.
- The five stores kept from failed runs opened and read without errors on macOS, from
  copies.
- With this decision in place, three new datasets of about 105 KB each, one with a second
  document of 109 KB, completed at the same time on 2026-12-24 without a checkpoint error.
- About 3,294 checkpoints of a Ladybug-only write test on virtiofs did not fail. What in
  the full pipeline triggers the short read is not known.

Stacks also shared state by accident. The Compose project name came from the folder name
`team`, the container was always `cognee-team`, and settings were written into the
checkout. A second clone or git worktree therefore replaced the first one's containers,
whatever `--env-name` it was given.

## Decision

1. The databases and stored documents live on two Docker volumes, `system` and `data`. The
   upstream Compose file does the same. No setting moves them back to a host folder.
2. The stack name (`--env-name`, default `team`) decides everything a stack owns: Compose
   project, container names, volumes, keyring service and the state folder
   `~/.cognee/<name>`. Nothing is written to, or mounted from, the checkout.
3. A linked git worktree may not start the default stack.
4. `check` reads the container's mounts and fails if either database folder is not on a
   volume or is on a file system shared from the host.
5. `reset --yes` deletes one stack's volumes and API keys, so a worktree can be cleaned up.

The Ladybug adapter is unchanged.

## Rejected alternatives

- **Fewer checkpoints in the adapter.** The probes with the same write pattern passed, and
  it would change durability to avoid a file-system fault.
- **Retry the read or the checkpoint.** It hides the fault, and Ladybug has already stopped
  accepting writes.
- **A smaller Ladybug buffer pool.** One run passed and the next failed with the same
  setting.
- **Move only the graph files.** SQLite uses a write-ahead log on the same mount, and one
  rule for all databases is simpler.
- **Import the old host folders.** It is a migration with one user, whose data is for
  testing. `up` stops when it finds them instead of starting an empty stack.

## Consequences

- Database files cannot be opened from Finder or a host tool. Use `docker exec`, or the
  backup command in the
  [runbook](../guides-this-custom-fork/cognee-team-local-deployment.md#backup-and-restore).
- Resetting Docker Desktop, or `docker volume prune --all` while a stack is down, deletes the
  databases. A backup of `~/.cognee` no longer contains them.
- Source folders are still host folders. They are mounted read-only and never hold a database.
- Two stacks can run together if their ports differ and the computer has the memory. The
  UI port is fixed, so one stack at a time has the UI.
- If a Ladybug checkpoint fails on a volume, this decision did not find the whole cause.
  Reopen FR-0036.
