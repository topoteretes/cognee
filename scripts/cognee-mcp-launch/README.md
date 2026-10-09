# cognee-mcp-launch

Small wrapper that reads `COGNEE_API_KEY` from the system keyring and then
execs `cognee-mcp` in stdio mode.

## Install

```bash
uv tool install ./scripts/cognee-mcp-launch
```

## Usage

```bash
cognee-mcp-launch
```

Optional environment variables:

- `COGNEE_HTTP_PORT` (default `8000`)
- `COGNEE_KEYRING_SERVICE` (default `cognee-team`)
- `COGNEE_MCP_API_URL` (overrides `http://127.0.0.1:${COGNEE_HTTP_PORT}`)
