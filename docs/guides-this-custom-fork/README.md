# Fork Guides

Guides for this team fork of cognee. For a one-page entry point and the current status of each
work item, see [../../FORK-SETUP.md](../../FORK-SETUP.md).

## Team setup (start here)

| Guide | Use it to |
| ----- | --------- |
| [cognee-team-new-laptop-setup.md](cognee-team-new-laptop-setup.md) | Set up the service on a new Mac: one checklist from installing the tools to connecting an MCP client. |
| [cognee-team-local-deployment.md](cognee-team-local-deployment.md) | Build the image, start the headless API service in Docker, and connect MCP clients. Separate macOS and Windows sections. This is the canonical setup guide. |
| [integrations/README.md](integrations/README.md) | Connect an MCP client (Claude Code, Claude Desktop, Copilot CLI, Copilot Chat, Kiro Crew) to the running service. |

## Maintenance and developer guides

| Guide | Use it to |
| ----- | --------- |
| [cognee-fork-upstream-sync.md](cognee-fork-upstream-sync.md) | Bring upstream changes into the fork. Lists the actual git remotes. |
| [local-macos-securityreview-setup.md](local-macos-securityreview-setup.md) | Optional: build and test the fork from source on a Mac. Not needed to run the team service. |
| [cognee-anthropic-enterprise-api-setup.md](cognee-anthropic-enterprise-api-setup.md) | Configure the Anthropic provider for key-bearing operation. |
| [../divergence-register.md](../divergence-register.md) | See what the fork changed and which upstream files conflict. |

## Upstream installation references (upstream-only, not team setup)

These files come from upstream cognee and are left unedited so upstream merges do not conflict.
They describe upstream's own setup and may contradict the fork's secure local deployment (for
example by assuming the Web UI, a published image, or an embedded database). Do not use them to
set up the team service.

- [../../README.md](../../README.md)
- [../minimal-docker-compose.md](../minimal-docker-compose.md)
- [../docker-colima-setup.md](../docker-colima-setup.md)
- [../../cognee-mcp/README.md](../../cognee-mcp/README.md)
