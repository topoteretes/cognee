"""Store what enola said about a repository's architecture rules next to its code graph.

Two analyses leave their answer on the graph, as ``check`` leaves its verdict
(``review.py``), so it can be read later without running enola:

- ``constraints_mine``: the candidate rules, as one ``CodeRuleProposals`` node
  per repository. ``SearchType.CODE``'s ``rule_proposals`` operation ranks and
  filters them.
- ``plan`` of paths: the declared rules governing each path, as one
  ``CodeRulePlan`` node per repository. The ``rules_for_file`` operation reads
  it. Deciding which rules govern a file is enola's work (component selectors,
  21 rule forms, the declaration files of the working tree); the graph holds
  the compiled declarations but not that decision, so it is stored, not derived.
"""

from datetime import datetime, timezone

from cognee.tasks.code_graph.extract_code_graph import fact_node_id
from cognee.tasks.code_graph.models import CodeRulePlan, CodeRuleProposals

PROPOSES_RULES_EDGE = "proposes_rules"
PLANS_RULES_EDGE = "plans_rules"


def _records(output: list, record_type: str) -> list[dict]:
    return [
        record
        for record in output
        if isinstance(record, dict) and record.get("type") == record_type
    ]


def build_rule_proposals(
    repo: str, output: list, enola_version: str, graph_snapshot_id: str
) -> CodeRuleProposals:
    """The proposals record of one ``constraints_mine`` run: its JSONL records, by type."""
    report = _records(output, "mining-report")
    return CodeRuleProposals(
        id=fact_node_id(repo, "rule_proposals", repo),
        name=repo,
        repo=repo,
        mined_at=datetime.now(timezone.utc).isoformat(),
        enola_version=enola_version,
        graph_snapshot_id=graph_snapshot_id,
        report=report[0] if report else {},
        candidates=_records(output, "candidate"),
        suppressed=_records(output, "suppressed"),
    )


def build_rule_plan(
    repo: str, output: dict, enola_version: str, graph_snapshot_id: str
) -> CodeRulePlan:
    """The plan record of one ``plan`` of paths: enola's answer for each path.

    Only path targets are kept (a symbol target names no file), each without
    its ``target`` and ``kind``, which the key and the record already say.
    """
    files = {
        target["target"]: {
            key: value for key, value in target.items() if key not in ("target", "kind")
        }
        for target in output.get("targets") or []
        if isinstance(target, dict) and target.get("kind") == "path" and target.get("target")
    }
    return CodeRulePlan(
        id=fact_node_id(repo, "rule_plan", repo),
        name=repo,
        repo=repo,
        planned_at=datetime.now(timezone.utc).isoformat(),
        enola_version=enola_version,
        graph_snapshot_id=graph_snapshot_id,
        constraints_declared=bool(output.get("constraints_declared")),
        snapshot=output.get("snapshot") if isinstance(output.get("snapshot"), dict) else {},
        files=files,
    )
