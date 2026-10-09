# ADR-0001: Use Architecture Decision Records

## Status

Accepted

## Context

We need a way to document architectural decisions so the team understands not just *what* was decided, but *why*. This is especially important for AI/LLM projects where technology choices evolve rapidly.

## Decision

Use lightweight Architecture Decision Records (ADRs) in `docs/adr/`. Each ADR is a short markdown file following this template.

## Consequences

- Decisions are discoverable and searchable
- New team members can understand historical context
- AI agents can read ADRs for project context
- Small overhead per decision (5-10 minutes to write)

---

## ADR Template

Use this format for new ADRs:

```markdown
# ADR-NNNN: [Title]

## Status
[Proposed | Accepted | Deprecated | Superseded by ADR-XXXX]

## Context
[What is the problem or decision we need to make? What constraints exist?]

## Decision
[What did we decide? Be specific.]

## Consequences
[What are the positive and negative outcomes of this decision?]
```

Name files: `NNNN-adr-<short-description>.md` (e.g., `0014-adr-use-pydanticai-for-agents.md`)

The `adr-` prefix distinguishes ADRs from feature requests in the same numbering namespace.
