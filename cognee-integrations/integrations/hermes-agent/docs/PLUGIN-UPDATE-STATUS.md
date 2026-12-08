# Plugin update status — alias-meta-orchestrator
Checked 2026-12-08 on Hermes v0.23.6. The checks below cover local registration and tool behavior, not live voice calls or persistent memory operations.

## Cognee 1.4.3 — catalog current, disabled in this profile
The profile uses the catalog copy pinned at `4021292a`. `hermes plugins doctor` passed. All 60 tests in `tests/test_tool_contract.py` passed against a fake backend. A separate shared pip installation of `cognee-integration-hermes-agent` remains at 1.2.2; Hermes reports 1.4.1 available for that installation but does not upgrade it.

Local test correction: `plugins/cognee/tests/test_tool_contract.py` now expects `[m1 · Cognee recall]` when `COGNEE_PLUGIN_CITE_MEMORY` is on and no `tag` when off. Both cases require a null `score` to be omitted. Runtime code and profile settings were not changed. A catalog reinstall or update may replace the test correction. After an update, rerun:

```sh
hermes --run-module unittest discover -s "$HOME/.hermes/profiles/alias-meta-orchestrator/plugins/cognee/tests" -p test_tool_contract.py
```

## hermes-os 0.1.0 — enabled and adopted, update status unknown
Tracked revision `a3ccd39ef757`. The recorded Git origin was a temporary installer directory that no longer exists. The upstream plugin lives in `packages/hermes-plugin`, not at the repository root. A durable plugin-only update source is still needed. Registration passed (6 tools, 1 hook); both local tests passed using a mocked app catalog.

## hermes-s2s 0.5.2 — enabled, update status unknown
Hermes finds no PyPI release; the configured Git origin returned “repository not found.” The checkout contains local voice-provider changes. Preserve those changes before switching to a verified upstream or fork. Registration passed (4 tools, 1 hook), with a manifest mismatch: `on_session_start` is declared, but `pre_gateway_dispatch` is registered instead. Local checks passed for provider registration, status JSON, and invalid-mode rejection; no audio session was opened.
