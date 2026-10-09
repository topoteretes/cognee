# Cognee client integrations

One folder per client. Each folder holds one guide and an `images/` subfolder for its
screenshots.

| Client | Guide | Status |
| --- | --- | --- |
| Claude Code (VS Code extension and terminal) | [claudeCode/cognee-integration-claudeCode.md](claudeCode/cognee-integration-claudeCode.md) | macOS verified (both), Windows not verified |
| GitHub Copilot CLI (terminal) | [copilotCLI/cognee-integration-copilotCLI.md](copilotCLI/cognee-integration-copilotCLI.md) | macOS verified, Windows not verified |
| GitHub Copilot Chat (VS Code) | [copilotChat/cognee-integration-copilotChat.md](copilotChat/cognee-integration-copilotChat.md) | macOS verified, Windows not verified |
| Claude Desktop | [claudeDesktop/cognee-integration-claudeDesktop.md](claudeDesktop/cognee-integration-claudeDesktop.md) | macOS verified, Windows not verified |
| Kiro Crew | [kiroCrew/cognee-integration-kiroCrew.md](kiroCrew/cognee-integration-kiroCrew.md) | macOS verified, Windows not verified |

Every guide connects to the same team service through `cognee-mcp-launch`. Setting up the service
itself is in [cognee-team-local-deployment.md](../cognee-team-local-deployment.md).

## Guide template

Keep this section order in every guide:

1. Title, one-paragraph purpose, and a status table (macOS and Windows, date verified).
2. How it connects: a short diagram.
3. Before you start: prerequisites shared by both operating systems.
4. `## macOS`: numbered steps, then a troubleshooting table.
5. `## Windows`: the same numbered steps, then a troubleshooting table. Do not mix the two
   operating systems in one step.
6. Using it.
7. After you change the fork.
8. Remove the integration.
9. References.

Rules:

- Mark an operating system "Not verified" until someone has run the steps on it.
- Each step has one action and an expected result.
- End every step and troubleshooting heading with its OS, for example
  `### Step 1. Install the tools (macOS)`, so headings and their links stay unique.
- Never show a real key. Keys go in the OS keyring only.
- Screenshots go in the guide's `images/` folder, named `<os>-<step>-<topic>.png`, and are
  referenced as `images/<name>.png`. Until a screenshot exists, leave an HTML comment
  placeholder where it belongs.
