"""Review a change to a repository with enola + cognee, before it is committed.

What it shows:
    - Indexing a git checkout as a code graph (remember, content_type="code")
    - cognee.analyze_code_repo("check", ...): what the working tree, uncommitted
      edits included, did to the architecture since it left a git ref
    - Reading the stored verdict back with SearchType.CODE's `review` operation,
      which never runs enola; given the change as a diff it also says where to look
    - SearchType.CODE's `test_plan` operation: for the same diff, the changed
      symbols, the test files that reference each and what to run first, who
      depends on the change by area, and what the graph did not see
    - Diagrams of the change and of the declared rules (Mermaid), bounded, with
      what the bound left out counted
    - Mining candidate architecture rules (`constraints_mine`) and reading them
      back, ranked, with the `rule_proposals` operation
    - The architecture history cognee keeps in the graph: every index that
      changes the repository stores a revision, read back with the `history`,
      `revision`, `delta` and `blame` operations
    - One of the other read-only analyses (`impact`) through the same call

Requirements:
    - The enola binary included with cognee, or an explicit binary set through
      ENOLA_PATH
    - A local git checkout with its history (not a shallow clone)

No LLM API key or embedding model is needed.

Run it:
    CODE_GRAPH_REPO_PATH=/path/to/checkout CODE_REVIEW_BASE=main \\
        uv run python examples/guides/code_review_example.py
"""

import asyncio
import json
import os
import subprocess

import cognee
from cognee import SearchType
from cognee.shared.logging_utils import ERROR, setup_logging

DATASET = "code_review_demo"


async def main():
    repo_path = os.getenv("CODE_GRAPH_REPO_PATH", os.getcwd())
    base = os.getenv("CODE_REVIEW_BASE", "HEAD")

    # Start clean so the example is reproducible.
    await cognee.prune.prune_data()
    await cognee.prune.prune_system(metadata=True)

    print(f"Indexing {repo_path}")
    await cognee.remember(repo_path, dataset_name=DATASET, content_type="code")

    # Grade the working tree against where it left `base`. enola snapshots both
    # sides itself and writes nothing into the repository. Nothing fails unless
    # a policy says so: {"base": base, "fail_on": ["cycles", "layers"]}.
    print(f"Reviewing the working tree against {base}")
    result = await cognee.analyze_code_repo("check", {"base": base}, dataset=DATASET)
    verdict = result.output
    print(f"enola {result.enola_version}, exit code {result.exit_code}: {verdict['status']}")
    print(f"edges added: {verdict['edges_added']}, removed: {verdict['edges_removed']}")
    for edge in verdict["diff"].get("edges_added") or []:
        print(f"  + {edge['source']} --{edge['kind']}--> {edge['target']}")
    if result.review.rule_files_changed:
        # These files decide the grade, so a change to them needs a human look.
        print(f"the change touches its own rules: {result.review.rule_files_changed}")

    # The verdict is stored with the code graph; this reads it, enola is not run.
    # Given the change, the answer also ranks the changed symbols by what depends
    # on them and names the verdict's findings about each ("where_to_look").
    diff = subprocess.run(
        ["git", "diff", result.review.base_commit],
        cwd=repo_path,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    change = {"diff": diff} if diff.strip() else {}

    async def code(code_query: dict):
        return await cognee.search(
            query_type=SearchType.CODE, query_text="", datasets=[DATASET], code_query=code_query
        )

    stored = await code({"operation": "review", **change})
    print(json.dumps(stored, indent=2, default=str)[:1500])

    if change:
        # What to test for the same change, from the graph alone: the test files
        # that reference each changed symbol (nearest first), the endpoints and
        # flows through it, and what the graph cannot tell ("not_determined").
        # search() returns one {dataset_id, dataset_name, search_result} per dataset.
        answer = await code({"operation": "test_plan", "diagram": "mermaid", **change})
        plan = answer[0]["search_result"]
        diagram = plan.pop("diagram")
        print(json.dumps(plan, indent=2, default=str)[:1500])
        # Who depends on the change, by area (a repository and its first
        # directory), and what the graph did not see of the repository.
        print("dependents by area:", plan["impact"]["dependents_by"]["area"])
        print("blind spots:", json.dumps(plan["blind_spots"], default=str)[:600])
        # The change as a Mermaid flowchart (paste it into a GitHub comment):
        # changed symbols, their direct dependents, tests and endpoints. The
        # picture is bounded, and the block counts what it left out.
        print(diagram["source"])
        print("not drawn:", diagram.get("not_drawn"))

    # The declared components and rules as a diagram, with the rules the
    # stored verdict reports as violated drawn in red.
    answer = await code({"operation": "review", "diagram": "mermaid", "view": "rules"})
    rules = answer[0]["search_result"]["diagram"]
    print(rules["source"] or rules["note"])

    # Candidate rules the code almost follows. The mining run stores them with
    # the graph; `rule_proposals` ranks them and returns each rule's YAML, which
    # a person accepts and a client then writes under enola/constraints/.
    await cognee.analyze_code_repo("constraints_mine", dataset=DATASET)
    proposals = await code({"operation": "rule_proposals", "limit": 3})
    print(json.dumps(proposals, indent=2, default=str)[:1500])

    # Every index that changes the repository's graph leaves a revision record
    # in the graph. This index is the first, so it is the baseline; index again
    # after a commit and `history` lists what each one changed, newest first.
    history = await code({"operation": "history"})
    print(json.dumps(history, indent=2, default=str)[:1500])
    # With two or more revisions:
    #   await code({"operation": "revision", "revision": "<commit or snapshot id>"})
    #     (the symbols and relations that revision added, removed, changed, moved)
    #   await code({"operation": "delta", "from_revision": "latest~3", "to_revision": "latest"})
    #   await code({"operation": "blame", "name": "pkg.auth.login"})
    #     (the revision and commit that introduced it, last changed it, removed it;
    #      "present since the first recorded revision" for what the baseline held)
    #   await code({"operation": "blame", "source": "handler", "target": "login",
    #               "relation": "calls"})

    # The other analyses take the same shape. See
    # cognee.tasks.code_graph.analysis.ANALYSES for the list and their parameters:
    #   await cognee.analyze_code_repo("locate", {"diff": unified_diff}, dataset=DATASET)
    #   await cognee.analyze_code_repo("plan", {"paths": ["pkg/auth.py"]}, dataset=DATASET)
    #     (stores the declared rules governing each path; read them back with
    #      code_query={"operation": "rules_for_file", "file": "pkg/auth.py"})
    #   await cognee.analyze_code_repo("constraints_lint", {"declaration": draft}, dataset=DATASET)
    target = os.getenv("CODE_REVIEW_IMPACT_TARGET")
    if target:
        impact = await cognee.analyze_code_repo("impact", {"target": target}, dataset=DATASET)
        print(json.dumps(impact.output, indent=2)[:1500])


if __name__ == "__main__":
    logger = setup_logging(log_level=ERROR)
    asyncio.run(main())
