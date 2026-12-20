<div align="center">
  <a href="https://github.com/topoteretes/cognee">
    <img src="https://raw.githubusercontent.com/topoteretes/cognee/refs/heads/dev/assets/cognee-logo-transparent.png" alt="Cognee Logo" height="60">
  </a>

  <br />

  cognee‑mcp - Run cognee’s memory engine as a Model Context Protocol server

  <p align="center">
  <a href="https://www.youtube.com/watch?v=1bezuvLwJmw&t=2s">Demo</a>
  .
  <a href="https://cognee.ai">Learn more</a>
  ·
  <a href="https://discord.gg/NQPKmU5CCg">Join Discord</a>
  ·
  <a href="https://www.reddit.com/r/AIMemory/">Join r/AIMemory</a>
  </p>


  [![GitHub forks](https://img.shields.io/github/forks/topoteretes/cognee.svg?style=social&label=Fork&maxAge=2592000)](https://GitHub.com/topoteretes/cognee/network/)
  [![GitHub stars](https://img.shields.io/github/stars/topoteretes/cognee.svg?style=social&label=Star&maxAge=2592000)](https://GitHub.com/topoteretes/cognee/stargazers/)
  [![GitHub commits](https://badgen.net/github/commits/topoteretes/cognee)](https://GitHub.com/topoteretes/cognee/commit/)
  [![Github tag](https://badgen.net/github/tag/topoteretes/cognee)](https://github.com/topoteretes/cognee/tags/)
  [![Downloads](https://static.pepy.tech/badge/cognee)](https://pepy.tech/project/cognee)
  [![License](https://img.shields.io/github/license/topoteretes/cognee?colorA=00C586&colorB=000000)](https://github.com/topoteretes/cognee/blob/main/LICENSE)
  [![Contributors](https://img.shields.io/github/contributors/topoteretes/cognee?colorA=00C586&colorB=000000)](https://github.com/topoteretes/cognee/graphs/contributors)

<a href="https://www.producthunt.com/posts/cognee?embed=true&utm_source=badge-top-post-badge&utm_medium=badge&utm_souce=badge-cognee" target="_blank"><img src="https://api.producthunt.com/widgets/embed-image/v1/top-post-badge.svg?post_id=946346&theme=light&period=daily&t=1744472480704" alt="cognee - Memory&#0032;for&#0032;AI&#0032;Agents&#0032;&#0032;in&#0032;5&#0032;lines&#0032;of&#0032;code | Product Hunt" style="width: 250px; height: 54px;" width="250" height="54" /></a>

<a href="https://trendshift.io/repositories/13955" target="_blank"><img src="https://trendshift.io/api/badge/repositories/13955" alt="topoteretes%2Fcognee | Trendshift" style="width: 250px; height: 55px;" width="250" height="55"/></a>


Build memory for Agents and query from any client that speaks MCP – in your terminal or IDE.

</div>

## ✨ Features

- Multiple transports – choose Streamable HTTP --transport http (recommended for web deployments), SSE --transport sse (real‑time streaming), or stdio (classic pipe, default)
- **Cloud Mode** – connect to [Cognee Cloud](https://www.cognee.ai) via `--serve-url` or `COGNEE_SERVICE_URL` env var (see [Connection Modes](#-connection-modes))
- **API Mode** – connect to an already running Cognee FastAPI server (see [Connection Modes](#-connection-modes))
- **Focused Memory API** – `remember`, `recall`, and `forget` for agent memory workflows
- **Sessions, like the Claude Code plugin** – start a session, store each turn, rate answers and `improve` the session into the graph (see [Sessions](#sessions-the-claude-code-plugins-memory-loop))
- Integrated logging – all actions written to a rotating file (see get_log_file_location()) and mirrored to console in dev
- Session-aware memory – store fast session cache entries or permanent graph memory through one `remember` tool
- Focused recall – query memory through one `recall` tool with optional session and search controls
- **Code graph search** – inspect indexed symbols, dependencies, architecture, and change impact with `code_search`
- Simple deletion – remove one data item, a dataset, one session, or all owned memory through one `forget` tool

Please refer to our documentation [here](https://docs.cognee.ai/how-to-guides/deployment/mcp) for further information.

### Code graph search

Use `code_search` for deterministic queries against an indexed code dataset. Get the dataset UUID with `list_datasets`. Pass it in `dataset_ids` alongside the operation and its `arguments`.

```json
{
  "operation": "query_facts",
  "arguments": {"kinds": ["module", "symbol"], "limit": 100},
  "dataset_ids": "11111111-1111-4111-8111-111111111111"
}
```

Supported operations are `query_facts`, `explore`, `traverse`, `find_path`, `impact_analysis`, `insights`, `architecture` and `delta`, plus the navigation operations `capabilities`, `search`, `neighbors`, `subgraph`, `flows`, `hubs` and `ask`. `search` and `ask` take a question in plain words as `query`.

## 🚀 Quick Start

1. Clone cognee repo
    ```
    git clone https://github.com/topoteretes/cognee.git
    ```
2. Navigate to cognee-mcp subdirectory
    ```
    cd cognee/cognee-mcp
    ```
3. Install uv if you don't have one
    ```
    pip install uv
    ```
4. Install all the dependencies you need for cognee mcp server with uv
    ```
    uv sync --dev --all-extras --reinstall
    ```
5. Activate the virtual environment in cognee mcp directory
    ```
    source .venv/bin/activate
    ```
6. Start the local HTTP server. You can try local memory without an LLM API key.
    ```
    python src/server.py --transport http --host 127.0.0.1 --port 8000 --path /mcp
    ```
7. Add `http://localhost:8000/mcp` in your MCP client. For Codex, run this in a second terminal.
    ```
    codex mcp add cognee-local --url http://localhost:8000/mcp
    ```
    In the browser, choose **Create an account** and enter your email and a new
    password. Choose **Create account and connect** to return to the client.
    You can also sign in with an existing account or use a Cognee API key.

For **stdio** (the default), have the client launch `python src/server.py`. Only
the parent process can use it, so there's no browser sign-in. For **SSE**, run
`python src/server.py --transport sse` and connect to `http://localhost:8000/sse`.
See [Authentication](#-authentication-http-and-sse-transports).

To use OpenAI for model-generated answers, set `LLM_API_KEY` in `.env`.
The browser asks for your Cognee credentials. Keep model provider keys in the server configuration.

You can do more advanced configurations by creating .env file using our <a href="https://github.com/topoteretes/cognee/blob/main/.env.template">template.</a>
To use different LLM providers / database configurations, and for more info check out our <a href="https://docs.cognee.ai">documentation</a>.

> **Host-model sampling.** If your MCP host grants the `sampling` capability, `LLM_PROVIDER="mcp-sampling"`
> delegates completions to the host's own model, so no `LLM_API_KEY` is needed (embeddings still
> need a provider). Host support varies — as of early 2026 Claude Code does not yet grant sampling
> ([anthropics/claude-code#1785](https://github.com/anthropics/claude-code/issues/1785)). Sampling
> also needs a connection on which the server can send requests to the client: stdio, or a client
> that speaks a protocol revision before 2026-07-28. See the "MCP sampling" section of the .env template.
>
> **Host-model sampling with cognee 1.6.13–1.6.15.** These releases use an MCP SDK 1.x
> interface that SDK 2.x removed. Cognify uses the keyless extractor and recall returns
> context only. Sampling requires the Cognee build that reads the FastMCP request context.
> For development, install Cognee from this checkout as described below.
>
> **Using `cognee-cli -ui` with cognee-mcp 1.0.0.** Launchers through Cognee 1.6.15 start
> the newest `cognee/cognee-mcp:main` image without the API key setting. Clients using API
> keys get `401 Unauthorized`. Use a Cognee build that sets `COGNEE_API_AUTH_SCHEME=x-api-key`,
> restart `cognee-cli -ui`, and send a key from the API Keys page as
> `Authorization: Bearer <key>`.


## 🔼 Upgrading to v1.0.0

From 1.0.0 the **http** and **sse** transports answer no caller that has not signed in (see
[Authentication](#-authentication-http-and-sse-transports)). Earlier versions ran every http
and sse call as cognee's default user (`default_user@example.com`, or `DEFAULT_USER_EMAIL`),
with no credential. For a server you upgrade, two things follow:

- **Clients need a credential.** A client configured with only the URL now gets
  `401 Unauthorized`. Clients that support MCP sign-in open the browser; the others send an
  API key as `Authorization: Bearer <key>`.
- **The memory you already stored belongs to the default user.** The upgrade deletes and
  changes nothing, but an account created on the sign-in page starts empty and sees none of
  it. If the default user owns datasets and still has no password or the old public password,
  the server logs a warning at startup. On the sign-in and registration pages, select
  **migration instructions** to see how to keep that memory before you register.

Only the **http and sse transports in direct mode** are affected:

| How you run cognee-mcp | What to do |
| --- | --- |
| stdio | Nothing. It still runs as the default user, with no sign-in. |
| http or sse, direct mode | Run the migration script below. |
| API mode (`--api-url`) | Nothing to migrate: the memory lives in the cognee API. Each caller now sends their own credential of that API. |
| Cloud mode (`--serve-url`) | Nothing to migrate. Callers send the Cognee Cloud API key the server uses. |

### Migrating the default user's memory to your own sign-in

`migrations/migrate_default_user_data.py` asks for an email and a password and gives them to
the default account. Nothing is copied or moved: datasets, sessions and stored files are
keyed by the account's id, which stays the same. The account that holds the memory becomes
the one you sign in with.

Stop the server, then run the script the way you run the server: same directory, same
`.env`, same data directories.

```bash
cd cognee-mcp
uv run python migrations/migrate_default_user_data.py
```

With Docker, run it in the image, against the volume that holds your data:

```bash
docker run -it --rm --env-file ./.env -v cognee-mcp-storage:/cognee-storage --entrypoint python cognee/cognee-mcp:main migrations/migrate_default_user_data.py
```

Enter your email and type your new password twice. Both password prompts show one
asterisk (`*`) per character. Then start the server and sign in with that email and password.

- **The email must not belong to another account.** The memory of two accounts cannot be
  merged, so the script refuses an email that is already in use.
- **stdio, the cognee SDK and the CLI run as the default user.** After the migration that
  is a new, empty account. To keep them on the same memory, set
  `DEFAULT_USER_EMAIL=<your email>` in the `.env` they use.
- **The public `default_password` goes too.** A default user from before cognee 1.6.0, or
  one docker compose or `cognee-cli -ui` created, has a password everyone knows, and a
  server in Docker does not start with it. The script replaces it with yours.


## 🐳 Docker Usage

If you'd rather run cognee-mcp in a container, you have two options:

1. **Build locally**
   1. Make sure you are in /cognee root directory and have a fresh `.env` containing only your `LLM_API_KEY` (and your chosen settings).
   2. Remove any old image and rebuild:
      ```bash
      docker rmi cognee/cognee-mcp:main || true
      docker build --no-cache -f cognee-mcp/Dockerfile -t cognee/cognee-mcp:main .
      ```
   3. Run it. These Docker examples use `DEFAULT_USER_PASSWORD` to give the
      default user (`default_user@example.com`) a password. To let users create
      accounts from the browser on a fresh install, use `-e MCP_ALLOW_REGISTRATION=true`
      in place of the password flag. The volume keeps users, API keys and
      sign-ins across restarts, and `127.0.0.1:` keeps the port on this machine (see
      [Authentication](#-authentication-http-and-sse-transports)).
      ```bash
      # For HTTP transport (recommended for web deployments)
      docker run -e TRANSPORT_MODE=http -e MCP_BASE_URL=http://localhost:8000 -e DEFAULT_USER_PASSWORD=choose-a-password -v cognee-mcp-storage:/cognee-storage --env-file ./.env -p 127.0.0.1:8000:8000 --rm -it cognee/cognee-mcp:main
      # For SSE transport
      docker run -e TRANSPORT_MODE=sse -e MCP_BASE_URL=http://localhost:8000 -e DEFAULT_USER_PASSWORD=choose-a-password -v cognee-mcp-storage:/cognee-storage --env-file ./.env -p 127.0.0.1:8000:8000 --rm -it cognee/cognee-mcp:main
      # For stdio transport (default)
      docker run -e TRANSPORT_MODE=stdio --env-file ./.env --rm -it cognee/cognee-mcp:main
      ```

      **Installing optional dependencies at runtime:**

      You can install optional dependencies when running the container by setting the `EXTRAS` environment variable:
      ```bash
      # Install a single optional dependency group at runtime
      docker run \
        -e TRANSPORT_MODE=http \
        -e MCP_BASE_URL=http://localhost:8000 \
        -e DEFAULT_USER_PASSWORD=choose-a-password \
        -v cognee-mcp-storage:/cognee-storage \
        -e EXTRAS=aws \
        --env-file ./.env \
        -p 127.0.0.1:8000:8000 \
        --rm -it cognee/cognee-mcp:main

      # Install multiple optional dependency groups at runtime (comma-separated)
      docker run \
        -e TRANSPORT_MODE=sse \
        -e MCP_BASE_URL=http://localhost:8000 \
        -e DEFAULT_USER_PASSWORD=choose-a-password \
        -v cognee-mcp-storage:/cognee-storage \
        -e EXTRAS=aws,postgres,neo4j \
        --env-file ./.env \
        -p 127.0.0.1:8000:8000 \
        --rm -it cognee/cognee-mcp:main
      ```

      **Available optional dependency groups:**
      - `aws` - S3 storage support
      - `postgres` / `postgres-binary` - PostgreSQL database support
      - `neo4j` - Neo4j graph database support
      - `turso` - Turso vector/graph store support
      - `scraping` - Web scraping capabilities
      - `langchain` - LangChain integration
      - `llama-index` - LlamaIndex integration
      - `anthropic` - Anthropic models
      - `groq` - Groq models
      - `mistral` - Mistral models
      - `ollama` / `huggingface` - Local model support
      - `docs` - Document processing
      - `tracing` - OpenTelemetry tracing
      - `redis` - Redis support
      - And more (see [pyproject.toml](https://github.com/topoteretes/cognee/blob/main/pyproject.toml) for full list)
2. **Pull from Docker Hub** (no build required):

   The image is published to Docker Hub on every push to `main`. If you have **not** cloned the
   repo, create the `.env` file the run commands expect first — it needs at least your LLM key:
   ```bash
   # Pull the prebuilt image
   docker pull cognee/cognee-mcp:main

   # Create a minimal .env in the current directory (no repo checkout required)
   echo 'LLM_API_KEY="YOUR_OPENAI_API_KEY"' > .env
   ```
   ```bash
   # With HTTP transport (recommended for web deployments)
   docker run -e TRANSPORT_MODE=http -e MCP_BASE_URL=http://localhost:8000 -e DEFAULT_USER_PASSWORD=choose-a-password -v cognee-mcp-storage:/cognee-storage --env-file ./.env -p 127.0.0.1:8000:8000 --rm -it cognee/cognee-mcp:main
   # With SSE transport
   docker run -e TRANSPORT_MODE=sse -e MCP_BASE_URL=http://localhost:8000 -e DEFAULT_USER_PASSWORD=choose-a-password -v cognee-mcp-storage:/cognee-storage --env-file ./.env -p 127.0.0.1:8000:8000 --rm -it cognee/cognee-mcp:main
   # With stdio transport (default)
   docker run -e TRANSPORT_MODE=stdio --env-file ./.env --rm -it cognee/cognee-mcp:main
   ```

   **With runtime installation of optional dependencies:**
   ```bash
   # Install optional dependencies from Docker Hub image
   docker run \
     -e TRANSPORT_MODE=http \
     -e MCP_BASE_URL=http://localhost:8000 \
     -e DEFAULT_USER_PASSWORD=choose-a-password \
     -v cognee-mcp-storage:/cognee-storage \
     -e EXTRAS=aws,postgres \
     --env-file ./.env \
     -p 127.0.0.1:8000:8000 \
     --rm -it cognee/cognee-mcp:main
   ```

### **Important: Docker vs Direct Usage**
**Docker uses environment variables**, not command line arguments:
- ✅ Docker: `-e TRANSPORT_MODE=http`
- ❌ Docker: `--transport http` (won't work)

**Direct Python usage** uses command line arguments:
- ✅ Direct: `python src/server.py --transport http`
- ❌ Direct: `-e TRANSPORT_MODE=http` (won't work)

### **Docker API Mode**

> Over `sse` and `http` each MCP client sends its own API credential (see
> [Authentication](#-authentication-http-and-sse-transports)), so the examples below set
> no `API_TOKEN`: that one is used by the `stdio` transport only.
> `COGNEE_API_AUTH_SCHEME=x-api-key` makes the server pass a client's cognee API key to
> the API the way the API reads it; without it a client that sends an API key gets 401.
> The port is published on `127.0.0.1`: to serve other machines, put it behind https.

To connect the MCP Docker container to a Cognee API server running on your host machine:

#### **Simple Usage (Automatic localhost handling):**
```bash
# Start your Cognee API server on the host
python -m cognee.api.client

# Run MCP container in API mode - localhost is automatically converted!
docker run \
  -e TRANSPORT_MODE=sse \
  -e API_URL=http://localhost:8000 \
  -e COGNEE_API_AUTH_SCHEME=x-api-key \
  -p 127.0.0.1:8001:8000 \
  --rm -it cognee/cognee-mcp:main
```
Each client then sends its own key:
```bash
claude mcp add cognee-sse -t sse http://localhost:8001/sse \
  --header "Authorization: Bearer <your cognee API key>"
```
**Note:** The container will automatically convert `localhost` to `host.docker.internal` on Mac/Windows/Docker Desktop. You'll see a message in the logs showing the conversion.

#### **Explicit host.docker.internal (Mac/Windows):**
```bash
# Or explicitly use host.docker.internal
docker run \
  -e TRANSPORT_MODE=sse \
  -e API_URL=http://host.docker.internal:8000 \
  -e COGNEE_API_AUTH_SCHEME=x-api-key \
  -p 127.0.0.1:8001:8000 \
  --rm -it cognee/cognee-mcp:main
```

#### **On Linux (use host network or container IP):**
```bash
# Option 1: Use host network (simplest)
docker run \
  --network host \
  -e TRANSPORT_MODE=sse \
  -e API_URL=http://localhost:8000 \
  -e COGNEE_API_AUTH_SCHEME=x-api-key \
  --rm -it cognee/cognee-mcp:main

# Option 2: Use host IP address
# First, get your host IP: ip addr show docker0
docker run \
  -e TRANSPORT_MODE=sse \
  -e API_URL=http://172.17.0.1:8000 \
  -e COGNEE_API_AUTH_SCHEME=x-api-key \
  -p 127.0.0.1:8001:8000 \
  --rm -it cognee/cognee-mcp:main
```

**Environment variables for API mode:**
- `API_URL`: URL of the running Cognee API server
- `COGNEE_API_AUTH_SCHEME`: `x-api-key` when clients send a cognee API key; unset when they send a login token
- `API_TOKEN`: The server's own credential, used over `stdio` only (over `sse` and `http` each client sends its own)

**Note:** When running in API mode:
- Database migrations are automatically skipped (API server handles its own DB)
- Some features are limited (see [API Mode Limitations](#api-mode))


## 🔗 MCP Client Configuration

After starting your Cognee MCP server with Docker, you need to configure your MCP client to connect to it.

### 🔐 Authentication (HTTP and SSE transports)

Over **http** and **sse** the server answers no caller that has not authenticated: a
request without a valid `Authorization: Bearer` token gets **`401 Unauthorized`** and no
tool runs. The **stdio** transport is unchanged, since its only caller is the local
process that started it. `/health` stays open.

What a caller authenticates with depends on the connection mode:

| Mode | The caller presents | Tool calls run as |
| --- | --- | --- |
| Direct (default) | A sign-in with a cognee account, or one of that account's API keys | That user |
| API (`--api-url`) | An API key of the cognee API with `--api-auth-scheme x-api-key`, otherwise a login token | That user, checked by the API on every request |
| Cloud (`--serve-url`) | The Cognee Cloud API key the server itself uses | The server's cloud account |

**Signing in (direct mode).** An OAuth client opens the browser when it needs
credentials. Use an account or API key from **this Cognee server**. An API key
sent in the client's bearer header skips the browser.

| Routes available on the Cognee API | What you can do in the browser |
| --- | --- |
| Login and registration | Sign in, create an account and connect in one step, or use a key |
| Login only | Sign in with an existing account or use a key |
| Registration only | Use a key. Creating an account still requires a key to connect. |
| Neither | Enter a Cognee API key. Ask the server administrator for one if needed. |

MCP checks `OPTIONS` on `/api/v1/auth/login` and `/api/v1/auth/register` before
displaying and submitting the form. Proxies must preserve the API's `Allow: POST`
response for supported routes. Registration sends only email and password to
`POST /api/v1/auth/register`. The API must authenticate the account through
`POST /api/v1/auth/login` before MCP grants access with a password.
Standalone MCP calls the Cognee FastAPI app in process. Compose
sets `MCP_AUTH_API_URL=http://cognee:8000` to use its API service instead.
For a separate deployment, set `MCP_AUTH_API_URL` to the trusted API base URL
that shares the MCP user database. Use HTTPS outside loopback or the private
Compose network. Keep `--api-url` unset to run tools in direct mode.

MCP checks the login token or submitted key with `GET /api/v1/users/me` and
closes the password session. Only MCP OAuth credentials go to the client.
Deleting a key also invalidates sessions started with that key. If Cognee
is unreachable, retry from the same page while the request is valid.
The session lasts `REFRESH_TOKEN_LIFETIME_SECONDS` after its last use
(7 days by default) and `REFRESH_TOKEN_MAX_LIFETIME_SECONDS` in total (30 days).

**Account creation.** Self-registration defaults to on when both the bind address
and public URL are loopback. The local Compose stack enables it explicitly.
Other deployments require `MCP_ALLOW_REGISTRATION=true` to let anyone who can
reach MCP create a Cognee account. Set `MCP_ALLOW_REGISTRATION=false` for an
invitation-only deployment. The backend must still offer registration.
When users cannot both register and sign in, provision an active account with
a password or API key first. `DEFAULT_USER_PASSWORD` sets a password for
the default account (`DEFAULT_USER_EMAIL`, normally `default_user@example.com`).
Compose still requires this setting for its API service.

A default user whose password is the public `default_password` (databases from before
`DEFAULT_USER_PASSWORD` existed, or ones `cognee-cli -ui` or docker-compose ran on) is a
superuser anyone can sign in as. The server starts with it, with a warning, only when it
binds a loopback address (`--host 127.0.0.1`, the default outside Docker) and its
`MCP_BASE_URL` is a loopback address too. Any other bind does not start with it, which
includes every Docker container (they bind `0.0.0.0`, and the server cannot see on which
address the port is published). Cognee checks every active superuser, including accounts
created under earlier values of `DEFAULT_USER_EMAIL`. Startup messages omit account emails.
Sign in as each affected superuser and send `PATCH /api/v1/users/me` with the body
`{"password": "<new password>"}`. `DEFAULT_USER_PASSWORD` never replaces a password the
account already has. Without an API server, the migration script in
[Upgrading to v1.0.0](#-upgrading-to-v100) sets a password of your own on that account.
On a docker compose stack with no data to keep, `docker compose down -v` and a
`DEFAULT_USER_PASSWORD` of your own in `.env` start over instead.

The loopback exception assumes that only you reach the port. The server cannot see what
forwards requests to it, so with the public password still in place do not put a reverse
proxy or a tunnel (nginx, `ssh -R`, ngrok, cloudflared) in front of it, and do not run it on
a machine other people use: change the password first.

**Which clients may register (`MCP_ALLOWED_REDIRECT_URIS`).** An MCP client registers itself
with the server before the first sign-in, naming the address the browser is sent back to
afterwards. By default any client may register, as MCP clients expect; addresses that carry
user information or use a script or `file:` scheme are refused, and the login page names
where you will be sent. On a server other people can reach, list the addresses of the
clients you use and no other client can register, so the server sends a browser nowhere
else:

```bash
# Claude Code and other local clients (any port on this machine), and claude.ai
MCP_ALLOWED_REDIRECT_URIS="http://localhost:*,http://127.0.0.1:*,https://claude.ai/api/mcp/auth_callback"
```

Comma-separated; `*` matches any port, or any path under the one given. A client that
registered earlier with another address is no longer known to the server and registers again.

Sign-in state that expired unused (a login nobody completed, the tokens of a login nobody
renewed) is removed at start and then hourly. Client registrations do not expire, and the
login page is not rate-limited: put a server that strangers can reach behind a proxy that
limits requests.

**Using an API key.** For scripts, CI, and clients that cannot open a browser, send a
key as a header:

```bash
claude mcp add cognee-http -t http http://localhost:8000/mcp \
  --header "Authorization: Bearer <your cognee API key>"
```

```json
{
  "mcpServers": {
    "cognee": {
      "type": "http",
      "url": "http://localhost:8000/mcp",
      "headers": { "Authorization": "Bearer <your cognee API key>" }
    }
  }
}
```

Create a key in the cognee UI, or with `POST /api/v1/auth/api-keys` on a cognee API
server that uses the same databases.

**`MCP_BASE_URL`.** In direct mode, sign-in redirects the browser to the server's own
address, so the server has to know the address clients reach it at. Bound to loopback
(the default, `--host 127.0.0.1`) it is `http://localhost:<port>`: configure your client
with `localhost`, not `127.0.0.1`, because MCP clients refuse a server that announces a
different host than the one they connected to. Behind any other bind, which includes the
Docker image (`0.0.0.0`), set it or the server refuses to start:

```bash
-e MCP_BASE_URL=http://localhost:8000        # the published host port
-e MCP_BASE_URL=https://mcp.example.com      # behind a reverse proxy
```

Sign-in sends your password and tokens to this address, so it has to be **https** unless
its host is `localhost`, `127.0.0.1` or `[::1]`; a plain-http address elsewhere stops the
server at start. Its host and origin pass the Host/Origin guard below without also being
listed in `MCP_ALLOWED_HOSTS`.

**In API mode `API_TOKEN` is not lent to network callers.** Each caller's own credential
is sent to the API, in the scheme `--api-auth-scheme` (`COGNEE_API_AUTH_SCHEME`) selects.
The cognee API reads API keys only from the `X-Api-Key` header, so for clients that send an
API key start the server with `--api-auth-scheme x-api-key`. Without it the credential goes
as `Authorization: Bearer`, which the API accepts only for a login token (valid for
`JWT_LIFETIME_SECONDS`, one hour by default, and not renewed by the MCP server). `API_TOKEN`
is used over stdio only. API and Cloud modes take a credential in the header; they have no
sign-in page.

**In API mode the API decides who a caller is.** On every request the server asks the API's
`GET /api/v1/users/me` with the caller's credential, a route both the cognee API and a
Cognee Cloud tenant serve. Both refuse it without a valid credential, also when the API has
authentication off, so a made-up token is never taken for the API's default user.

**Cloud mode serves one account.** Every caller presents the Cognee Cloud API key the
server is connected with, and all of them share that account. To give people separate
cloud accounts, run one server per key.

**A login ends when the account does.** A deactivated account's tokens and API keys stop
working at the next request. Revoking either token of a login ends the whole login. A
refresh token is good for one use: if a used one shows up again, the whole login is ended
and the client has to sign in again.

**`cognee-cli -ui` / `cognee.start_ui(start_mcp=True)`** publishes its MCP container on
`127.0.0.1` only. Started with the backend, the container runs in API mode with
`COGNEE_API_AUTH_SCHEME=x-api-key`, and each client sends an API key of that backend as
`Authorization: Bearer <key>` (it has no sign-in page). Started without it, the container
runs in direct mode with your `.env`. On a fresh install, set `MCP_ALLOW_REGISTRATION=true`
to allow signup or set `DEFAULT_USER_PASSWORD` to sign in as the default user.

> ### ⚠️ Host/Origin protection (why you might get HTTP 421 or 403)
>
> Both the **http** and **sse** transports validate the `Host` and `Origin` headers to
> block DNS-rebinding attacks, on every bind address including loopback — rebinding
> targets loopback services specifically, so `127.0.0.1` is not a mitigation.
>
> * A `Host` the server does not recognise returns **`421 Misdirected Request`**
> * An `Origin` it does not recognise returns **`403 Forbidden`**
>
> When you bind a non-loopback address (`--host 0.0.0.0`, which is what the Docker
> entrypoint does), only `localhost` / `127.0.0.1` / `[::1]` are accepted by default, so
> reaching the server by **LAN IP or a custom hostname returns 421** — the guard working,
> not a bug.
>
> Allow specific hosts (the `:*` port glob is required):
> ```bash
> -e MCP_ALLOWED_HOSTS="192.168.1.50:*,myserver.local:*"
> ```
> Or turn the guard off entirely (only on a trusted network):
> ```bash
> -e MCP_DISABLE_DNS_REBINDING_PROTECTION=true
> ```
>
> **Implementation note.** FastMCP installs this guard on its streamable-http app only —
> `create_sse_app()` accepts no such option, so the allow-lists were silently dropped for
> SSE. cognee-mcp mounts the same middleware on the SSE app itself, with the same
> allow-lists, so both transports behave identically.

### **SSE Transport Configuration** (Legacy — prefer HTTP below; both are guarded)

**Start the server with SSE transport:**
```bash
docker run -e TRANSPORT_MODE=sse -e MCP_BASE_URL=http://localhost:8000 -e DEFAULT_USER_PASSWORD=choose-a-password -v cognee-mcp-storage:/cognee-storage --env-file ./.env -p 127.0.0.1:8000:8000 --rm -it cognee/cognee-mcp:main
```

**Configure your MCP client** (it signs in on first use, see [Authentication](#-authentication-http-and-sse-transports)):

#### **Claude CLI (Easiest)**
```bash
claude mcp add cognee-sse -t sse http://localhost:8000/sse
```

**Verify the connection:**
```bash
claude mcp list
```

You should see your server connected:
```
Checking MCP server health...

cognee-sse: http://localhost:8000/sse (SSE) - ✓ Connected
```

#### **Manual Configuration**

**Claude (`~/.claude.json`)**
```json
{
  "mcpServers": {
    "cognee": {
      "type": "sse",
      "url": "http://localhost:8000/sse"
    }
  }
}
```

**Cursor (`~/.cursor/mcp.json`)**
```json
{
  "mcpServers": {
    "cognee-sse": {
      "url": "http://localhost:8000/sse"
    }
  }
}
```

### **HTTP Transport Configuration** (Recommended)

**Start the server with HTTP transport:**
```bash
docker run -e TRANSPORT_MODE=http -e MCP_BASE_URL=http://localhost:8000 -e DEFAULT_USER_PASSWORD=choose-a-password -v cognee-mcp-storage:/cognee-storage --env-file ./.env -p 127.0.0.1:8000:8000 --rm -it cognee/cognee-mcp:main
```

**Configure your MCP client** (it signs in on first use, see [Authentication](#-authentication-http-and-sse-transports)):

#### **Claude CLI (Easiest)**
```bash
claude mcp add cognee-http -t http http://localhost:8000/mcp
```

**Verify the connection:**
```bash
claude mcp list
```

You should see your server connected:
```
Checking MCP server health...

cognee-http: http://localhost:8000/mcp (HTTP) - ✓ Connected
```

#### **Manual Configuration**

**Claude (`~/.claude.json`)**
```json
{
  "mcpServers": {
    "cognee": {
      "type": "http",
      "url": "http://localhost:8000/mcp"
    }
  }
}
```

**Cursor (`~/.cursor/mcp.json`)**
```json
{
  "mcpServers": {
    "cognee-http": {
      "url": "http://localhost:8000/mcp"
    }
  }
}
```

### **Dual Configuration Example**
You can configure both transports simultaneously for testing:

```json
{
  "mcpServers": {
    "cognee-sse": {
      "type": "sse",
      "url": "http://localhost:8000/sse"
    },
    "cognee-http": {
      "type": "http",
      "url": "http://localhost:8000/mcp"
    }
  }
}
```

**Note:** Only enable the server you're actually running to avoid connection errors.

## 🌐 Connection Modes

The MCP server supports three connection modes:

### **Direct Mode** (Default)
The MCP server directly imports and uses the cognee library with local databases (SQLite, LanceDB, Ladybug). This is the default mode with full feature support.

### **Cloud Mode**
Connect to [Cognee Cloud](https://www.cognee.ai) or a remote Cognee instance. The server calls `cognee.serve()` at startup, and all SDK operations transparently route to the cloud. No local databases needed.

**Via CLI flags:**
```bash
python src/server.py --serve-url https://your-instance.cognee.ai --serve-api-key ck_...
```

**Via environment variables (zero-config):**
```bash
export COGNEE_SERVICE_URL="https://your-instance.cognee.ai"
export COGNEE_API_KEY="ck_..."
python src/server.py
```

**Cloud Mode with Docker:**
```bash
docker run \
  -e TRANSPORT_MODE=sse \
  -e COGNEE_SERVICE_URL=https://your-instance.cognee.ai \
  -e COGNEE_API_KEY=ck_... \
  -p 8000:8000 \
  --rm -it cognee/cognee-mcp:main
```

**Cloud Mode arguments / environment variables:**
- `--serve-url` / `COGNEE_SERVICE_URL`: Cognee Cloud or remote instance URL
- `--serve-api-key` / `COGNEE_API_KEY`: API key for the instance. Over http and sse it is
  also the key every caller has to present (see [Authentication](#-authentication-http-and-sse-transports)).

Database migrations are automatically skipped in Cloud mode.

### **API Mode**
The MCP server connects to an already running Cognee FastAPI server via HTTP requests. This is useful when:
- You have a centralized Cognee API server running
- You want to separate the MCP server from the knowledge graph backend
- You need multiple MCP servers to share the same knowledge graph

**Starting the MCP server in API mode:**
```bash
# Start your Cognee FastAPI server first (default port 8000)
cd /path/to/cognee
python -m cognee.api.client

# Then start the MCP server in API mode (stdio: the server's own token is used)
cd cognee-mcp
python src/server.py --api-url http://localhost:8000 --api-token YOUR_AUTH_TOKEN
```

**API Mode with different transports:**

Over SSE and HTTP each client sends its own credential, so no `--api-token` is needed.
`--api-auth-scheme x-api-key` is for clients that send a cognee API key.
```bash
# With SSE transport
python src/server.py --transport sse --api-url http://localhost:8000 --api-auth-scheme x-api-key

# With HTTP transport
python src/server.py --transport http --api-url http://localhost:8000 --api-auth-scheme x-api-key

# A client, with its own key
claude mcp add cognee-http -t http http://localhost:8000/mcp \
  --header "Authorization: Bearer <your cognee API key>"
```

**API Mode with Docker:**
```bash
# On Mac/Windows (use host.docker.internal to access host)
docker run \
  -e TRANSPORT_MODE=sse \
  -e API_URL=http://host.docker.internal:8000 \
  -e COGNEE_API_AUTH_SCHEME=x-api-key \
  -p 127.0.0.1:8001:8000 \
  --rm -it cognee/cognee-mcp:main

# On Linux (use host network)
docker run \
  --network host \
  -e TRANSPORT_MODE=sse \
  -e API_URL=http://localhost:8000 \
  -e COGNEE_API_AUTH_SCHEME=x-api-key \
  --rm -it cognee/cognee-mcp:main
```

**Command-line arguments for API mode:**
- `--api-url`: Base URL of the running Cognee FastAPI server (e.g., `http://localhost:8000`)
- `--api-token`: Authentication token for the API, used over stdio (optional, required if API has authentication enabled). Over http and sse each caller sends their own credential.

**Docker environment variables for API mode:**
- `API_URL`: Base URL of the running Cognee FastAPI server
- `API_TOKEN`: Authentication token, used over stdio (optional, required if API has authentication enabled)

**API Mode behavior:**
The MCP server exposes the memory API (`remember`, `recall`, `forget`), the session tools the Claude Code plugin's loop needs (`create_session`, `remember_turn`, `add_feedback`, `improve`, `list_sessions`, `get_session`), `list_datasets`, `create_dataset`, `code_search`, and the `cognify_status` progress check.
In API mode these tools call the Cognee API server endpoints directly. Operational helpers such as
`cognify`, `search`, `list_data`, `delete`, `prune`, and document retrieval helpers are
kept internal and are not exposed as MCP tools.

## 💻 Basic Usage

The MCP server exposes its functionality through tools. Call them from any MCP client (Cursor, Claude Desktop, Cline, Roo and more).


### Available Tools

The MCP server exposes thirteen tools. By default, clients see `remember`, `recall`, `forget`, `list_datasets`, `code_search`, `create_session`, `remember_turn` and `improve`. The other five tools are discoverable through `search_tools`.

- **remember**: Store data in memory. Pass `data` for text, or `filename` + `content_base64` to ingest an uploaded file (up to 10 MB). With `session_id`: fast session cache (text only). Without `session_id`: permanent graph memory
- **recall**: Search memory with auto-routing. Searches session cache first when `session_id` is provided, then falls through to the permanent graph. `only_context=True` returns the retrieved context instead of the answer. `retriever_specific_config` passes retriever options such as `max_subqueries` for `HYBRID_COMPLETION_DECOMPOSITION`; see [Recall defaults](#recall-defaults) for server-side defaults
- **forget**: Delete memory by dataset UUID, a single data item by `data_id` (paired with its `dataset_id`, both shown by `recall` with `include_references=True`), one session with `session_id`, or delete all owned memory with `everything=True`
- **cognify_status**: Check the progress of background ingestion started by `remember(background=True)`. Unadvertised by default; discoverable via `search_tools` and callable by name
- **memory_usage**: How memory was used over the last `days` days (default 7): calls, failures, latency and tokens per day, operation, user and dataset. Pass `dataset_id` to report on one dataset. Unadvertised by default; discoverable via `search_tools` and callable by name
- **memory_coverage**: How much of what was asked memory could answer over the last `days` days: the hit rate of recall and search, the misses per cause, and the questions that missed or were asked again. Questions are only the caller's own and its agents'. Unadvertised by default; discoverable via `search_tools` and callable by name
- **memory_health**: Whether memory is in a state to answer and its data is fresh: each connected data source with its last sync, how long ago, and its issues (`stale` when older than `stale_after_hours`), the memory state of each dataset and when it was last built, and the runs that failed in the last `days` days. Unadvertised by default; discoverable via `search_tools` and callable by name
- **improve**: Run the improve loop over a dataset and report each stage. With `session_ids` it writes those sessions into the graph: their Q&A turns, and lessons distilled from them and from the comments `add_feedback` stored. Without a dataset, sessions are improved in the dataset they belong to. Pass `dataset_id` to select a dataset. It must match the sessions’ existing dataset. With `run_in_background=True` it returns at once and the run goes on; its outcome is then only in the log
- **create_session**: Start a session for the conversation and return its `session_id` (prefixed with the client's name, e.g. `cursor_vscode_<id>`). Nothing is stored until the first turn
- **remember_turn**: Store one turn (the user's `question` and the agent's `answer`, optional `context`) in a session, and return its `qa_id`
- **add_feedback**: Rate one answer of a session by its `qa_id`: a score from 1 to 5 and a comment, which is what `improve` learns from. Unadvertised by default
- **list_sessions**: List sessions by last activity (`time_range` 24h, 7d, 30d or all; optional `status`). Sessions of your agents (the Claude Code plugin's on Cognee Cloud) and of datasets shared with you are listed read-only. Unadvertised by default
- **get_session**: Read a session's latest turns with their `qa_id`s and ratings. Unadvertised by default
- **list_datasets** lists the datasets you can read, their UUIDs and whether each is owned or shared.
- **create_dataset** creates an empty dataset under your account and returns its UUID. Find it through `search_tools`.

### Shared datasets

**Breaking change for MCP clients.** To target an existing dataset, use its UUID. MCP rejects the old `dataset`, `dataset_name` and `datasets` arguments. Two users can both own a dataset called `notes`, and using its name could read or create a personal copy.

1. Call `list_datasets`. For a shared dataset, choose the row marked **shared with you**. Ask the user which UUID to use if the target is unclear.
2. Pass `dataset_ids` to `recall` or `code_search` as a comma-separated string of UUIDs. Omit the filter for a search across all readable datasets.
3. Pass one `dataset_id` to `remember`, `remember_turn`, `cognify_status`, `improve` or `forget`. A UUID does not grant permissions. If a write is denied, report it and stop.

```python
list_datasets()
# - notes (id 22222222-2222-4222-8222-222222222222), owned by you
# - notes (id 11111111-1111-4111-8111-111111111111), shared with you
shared = "11111111-1111-4111-8111-111111111111"
recall(query="When is the release?", dataset_ids=shared)
remember(data="The release is on Friday.", dataset_id=shared)  # Requires write access
```

Only create a named dataset when the user requests a new one. If a readable dataset already has that name, `create_dataset` reports the matching IDs and stops. Creation stores no content.

```python
search_tools(query="create_dataset")
call_tool(name="create_dataset", arguments={"name": "release_notes"})
# Copy the returned UUID into the write.
remember(data="Release checklist approved.", dataset_id="<returned UUID>")
```

In `minimal` mode, use `search_tools(query="list_datasets")` and `call_tool(name="list_datasets", arguments={})` for discovery.

### Sessions (the Claude Code plugin's memory loop)

The [Cognee Claude Code plugin](https://github.com/topoteretes/cognee-integrations/tree/main/integrations/claude-code) keeps one session per coding session: it stores every turn and runs `improve` over the session, so the conversation becomes permanent graph memory. The session tools give any MCP client the same loop for question/answer turns, over the same API (`POST /api/v1/remember/entry`, `/api/v1/sessions`, `POST /api/v1/improve`). The plugin also captures every tool call as a trace step; there is no MCP tool for that.

```python
create_session()
# -> Created session 'cursor_vscode_3f9c0a1b2d4e5f60'. ...
remember_turn(
    session_id="cursor_vscode_3f9c0a1b2d4e5f60",
    question="Which database do we use?",
    answer="Postgres, through Neon.",
)
# -> Stored the turn in session '...' (dataset 'cursor_vscode_memory', qa_id=8db1e2af-...).
add_feedback(
    session_id="cursor_vscode_3f9c0a1b2d4e5f60",
    qa_id="8db1e2af-...",
    score=5,
    comment="right, and it named the provider",
)
improve(session_ids="cursor_vscode_3f9c0a1b2d4e5f60", run_in_background=True)
```

- **Lookups go without the session**: use `recall(query)` without `session_id` for knowledge lookups during a conversation. With a `session_id`, recall answers from any stored turn that shares a word with the query instead of the graph, and an answer it writes is stored in the session as a turn (binding a new session to the dataset that answered).
- **A session belongs to one dataset**: the dataset of its first write (by default the client's [agent-scoped dataset](#agent-scoping-per-client-default-datasets)). `remember_turn` follows the session’s dataset when you omit `dataset_id`. A conflicting UUID is refused before anything is written. `improve(session_ids=...)` without a dataset runs in the sessions' dataset.
- **Your sessions, and the others you can see**: session reads show every session you may read, including your agents' (on Cognee Cloud the Claude Code plugin writes as an agent of yours) and those in datasets shared with you. Writes only ever reach your own, so the tools refuse to continue, rate, delete or improve another identity's session instead of silently starting a second session under the same id; `list_sessions` and `get_session` mark them read-only.
- **Ratings**: the score and comment are stored on the turn; rating an answer again replaces both. `improve`'s lesson distillation reads the comment. The score moves graph weights only for answers `recall` generated in the session (they record the graph elements they used), and those weights affect ranking only when the server sets `DEFAULT_FEEDBACK_INFLUENCE` above 0.
- **When to improve**: chat clients get no end-of-conversation event, so call `improve(session_ids=..., run_in_background=True)` every few turns as well as at the end.
- **Deleting**: `forget(session_id=...)` removes one of your sessions: its turns, tool calls and session context. Lessons `improve` already made from it stay in the graph.
- **Cloud mode**: typed turns and ratings go through the SDK to the remote instance, and the session reads go to the same instance over HTTP with the serve key, never to a local store.

### Recall result summaries

`recall` (the MCP memory-search tool) starts every successful response with a
summary, followed by the same result body as before:

```text
3 memories found (2 from sessions, 1 from project docs)
[session] ...
```

The count is the number of returned memory entries, not `top_k`, underlying
chunks used to synthesize an answer, or system status messages. Source and dataset
hints use metadata already present in the returned entries; no recency lookup or
extra LLM call is made.

Empty results distinguish an empty memory graph, indexing in progress, indexing
failure, and no match. When available, progress is displayed as, for example,
`still indexing — 12/40 items processed, retry shortly`. These are data items,
not an inferred chunk count. A graph with no recorded indexing run is reported
as not yet indexed. If the status check fails or exceeds its two-second budget,
the summary explicitly says memory status is unavailable. Successful hits do
not trigger status checks.

The MCP content remains a single `TextContent` block. Text consumers can separate
line one from the unchanged body with `text.partition("\n")`. Machine consumers
can read `content[0]._meta["cognee/memory"]`, containing `count` and `state`.

`state` is one of five values, one per action a caller can take:

| state | meaning |
| --- | --- |
| `found` | memory contributed; `count` is how many entries |
| `indexing` | ingestion is still running — retry shortly |
| `build_failed` | ingestion failed — check `cognify_status` |
| `ambiguous` | a `code_query` name matches several code nodes — call `explore` again with a listed candidate's `id` |
| `none` | nothing to return |

`indexing` additionally carries `completed`/`total` when the pipeline reports
them. Tool errors retain their existing `Error:` response.

### Recall defaults

In chat apps the model writes the `recall` call itself and rarely sets more than the
query. These server-side settings fill in what a call leaves out; anything the call
sends wins. All are optional, and with none set `recall` behaves as before.

| Variable | Used when the call sends no |
| --- | --- |
| `COGNEE_MCP_RECALL_SEARCH_TYPE` | `search_type` and no `session_id` (otherwise auto-routing) |
| `COGNEE_MCP_RECALL_TOP_K` | `top_k` (otherwise 15) |
| `COGNEE_MCP_RECALL_SYSTEM_PROMPT` / `_FILE` | `system_prompt` |
| `COGNEE_MCP_RECALL_RETRIEVER_CONFIG` / `_FILE` | `retriever_specific_config` keys (merged; keys the call sends win) |
| `COGNEE_MCP_RECALL_FRESH_SESSION=true` | `session_id`: the call gets a new session of its own instead of the default session |

Without a `session_id`, a call runs in the default session, which every call made with the
same API key shares, so earlier questions and answers come back as conversation history.
`COGNEE_MCP_RECALL_FRESH_SESSION` keeps each such call separate. Leave it off when the
assistant should build on earlier questions.

For example, to answer every question with decomposition search and a planning prompt
of your own:

```bash
COGNEE_MCP_RECALL_SEARCH_TYPE=HYBRID_COMPLETION_DECOMPOSITION
COGNEE_MCP_RECALL_TOP_K=20
COGNEE_MCP_RECALL_RETRIEVER_CONFIG_FILE=/path/to/recall.json
```

```json
{
  "max_subqueries": 4,
  "chunks_top_k": 20,
  "entities_top_k": 20,
  "facts_top_k": 20,
  "decomposition_system_prompt_file": "decomposition_prompt.txt"
}
```

`decomposition_system_prompt_file` is read relative to the JSON file and sent as
`decomposition_system_prompt`. Keys the chosen search type does not read are ignored,
so the defaults do not affect calls that ask for another search type. A setting that
cannot be read is logged and skipped.

The default search type is not applied to a call that sends a `session_id`: cognee
reads the session cache only when no search type is given, so filling one in would
turn off session recall for that caller.

### Tool surface (`COGNEE_MCP_TOOL_MODE`)

Advertising every tool up front costs agent context and hurts tool-selection accuracy, so by default the server pins a small set in `tools/list` and makes the rest discoverable through FastMCP's built-in `search_tools`. **Unadvertised tools stay callable by name.**

```bash
COGNEE_MCP_TOOL_MODE=default   # pinned: remember, recall, forget, list_datasets, code_search,
                               #         create_session, remember_turn, improve
COGNEE_MCP_TOOL_MODE=minimal   # pinned: remember, recall, forget
COGNEE_MCP_TOOL_MODE=all       # no search transform; advertise every tool
```

Also settable per-process with `--tool-mode`. In `default`/`minimal` an agent calls `search_tools(query=...)` to find a tool and either calls it by name or goes through the `call_tool` proxy. Tiers are declared per tool via `@registry.tool(tags={...})` in `src/server.py`, so the pinned set is derived from the decorators rather than a separate list.

`search_tools` returns up to `TOOL_SEARCH_MAX_RESULTS` (10) tools, sized for a catalog that will grow. The window only costs context on turns that actually call search; `tools/list` stays constant either way. See `tests/test_tool_search_benchmark.py` for the recall sweep behind the number.

#### Writing a tool so search can find it

Search works well on natural-language queries. Every phrasing below returns its target ranked first (covered by `tests/test_tool_search.py`):

| query | returns |
|---|---|
| "is my background ingestion finished?" | `cognify_status` |
| "check the progress of a pipeline job" | `cognify_status` |
| "list my recent sessions" | `list_sessions` |
| "which conversations did I have this week" | `list_sessions` |
| "show my chat history" | `list_sessions` |
| "show the turns stored in a session" | `get_session` |
| "create a new dataset" | `create_dataset` |
| "what datasets do I have" (minimal mode) | `list_datasets` |
| "rate an answer" | `add_feedback` |
| "the user says the answer was wrong" | `add_feedback` |

The one thing to know when **adding** a tool: matching is purely lexical. FastMCP's BM25 tokenizer does no stemming and drops tools that score zero, so a query shares no credit with a word it doesn't literally contain. Multi-word queries paper over this (they usually contain some matching token), which is why the table above passes, but terse queries won't.

So: **write descriptions in the words an agent would use, including both singular and plural.** Recall is bounded by vocabulary, not by `TOOL_SEARCH_MAX_RESULTS`. If lexical matching ever stops being enough, `BaseSearchTransform` leaves `_search()` abstract — a semantic ranker over cognee's own embeddings can be dropped in without touching the rest of the plumbing.

### Agent Scoping (per-client default datasets)

By default, each MCP client gets its own auto-named dataset (e.g. Cursor → `cursor_vscode_memory`, Claude Code → `claude_code_memory`) so different agents don't share memory unintentionally. The dataset is created on demand the first time a client writes to it.

`remember`, `remember_turn`, `cognify_status` and `improve` use the agent-scoped default when `dataset_id` is omitted and no session determines the dataset. When a user names a dataset, [look up the UUID](#shared-datasets) and pass it explicitly. Never drop an ID to retry a failed write.

To disable agent scoping and have all clients share `main_dataset` as the default, set in `.env`:

```bash
COGNEE_MCP_AGENT_SCOPED=false
```

When disabled, no per-client datasets are autocreated.

### Per-dataset isolation (`ENABLE_BACKEND_ACCESS_CONTROL`)

Agent scoping decides which dataset *name* a tool defaults to. Whether two datasets are actually isolated at the storage layer is governed by cognee's `ENABLE_BACKEND_ACCESS_CONTROL` flag:

- **`true` (default)** — each `(user, dataset)` pair gets its own per-dataset Kuzu + LanceDB under `.cognee_system/databases/<dataset_uuid>/`, and search is strictly per-dataset.
- **`false`** — all datasets share one Kuzu graph DB and one LanceDB. The dataset filter is honored for top-level data points, but `GRAPH_COMPLETION` traversal can pull connected nodes from any dataset. Use for single-user local dev; also disables the API auth requirement unless `REQUIRE_AUTHENTICATION=true` is set explicitly.

**Switching modes wipes nothing automatically — but data does not migrate.** Data ingested in one mode lives at a different on-disk path than the other and won't be visible after the flip. Clean-slate when changing the flag:

```bash
# Stop server, then:
DATA_ROOT="/absolute/path/to/data-root"
rm -rf "$DATA_ROOT/.cognee_system" "$DATA_ROOT/.data_storage"
# Edit .env to flip ENABLE_BACKEND_ACCESS_CONTROL, restart, re-cognify.
```

(Set `DATA_ROOT` to whatever you used for `DATA_ROOT_DIRECTORY` / `SYSTEM_ROOT_DIRECTORY`, or your cognee install dir if you didn't set those.)

**Examples**
```python
# Store permanent memory in the client’s default dataset
remember(data="Cognee MCP now exposes a focused memory API.")

# Store permanent memory without the automatic improve stage (add + cognify still run)
remember(data="A new fact", self_improvement=False)

# The opt-out also applies to file uploads and background=True ingestion
remember(data="A new fact", self_improvement=False, background=True)

# Store session memory without a background graph bridge in direct mode
remember(data="Temporary working note", session_id="agent-session-1", self_improvement=False)

# Recall from memory
recall(query="What changed in the MCP server?", session_id="agent-session-1")

# Delete one dataset
forget(dataset_id="<UUID from list_datasets>")

# Forget one item: recall it with references, then forget it by its ids
recall(query="What is the vault recovery phrase?", include_references=True)
# -> [graph] amber-falcon-42
#
#    Evidence:
#    - chunk 1 of document text_<hash> (data_id: <uuid>, chunk_id: <uuid>): "The vault recovery phrase is ..."
#      refs: data_id=<uuid>, dataset_id=<uuid>, document=text_<hash>
forget(data_id="<uuid>", dataset_id="<uuid>")
```

`include_references=True` shows the ids `forget` needs; without it the output is
unchanged. Every hit backed by stored data gets
`refs: data_id=..., dataset_id=..., document=...` lines (at most five per hit,
best match first), read from the hit's structured references. A chunk hit
lists the one item its text came from, and the default answer the items its
`Evidence:` block cites. A RAG or graph-completion answer lists every item in
its context, and so does the default answer when it falls back to graph
completion (for example when the dataset has no chunk index yet). To find one
fact, use `search_type="CHUNKS"`. Session hits are not
stored data and carry no ids. With backend access
control off, ids are only shown when recall is scoped to a single dataset.

`self_improvement` defaults to `True`; only an explicit `False` is forwarded, so
`True` leaves the core default in charge. In permanent mode, `False` disables
automatic improvement without skipping ingestion or graph building.
In **direct session mode**, it disables the automatic session-to-graph bridge while
still storing the session entry. In **API session mode**, MCP uses typed QA entries,
which stay in the session cache for all flag values; the flag does not enable a
graph bridge there. It does not control separately requested skill improvement.


### Select an uploaded ontology for a write

Pass `ontology_key` to `remember` to ground permanent-memory extraction with one
or more previously uploaded OWL ontologies:

```python
remember(
    data="Alice works at Acme.",
    dataset_id="<workspace_a UUID from list_datasets>",
    ontology_key="workspace_a_v2",
)
remember(
    data="Acme develops software.",
    ontology_key=["organizations", "software"],
    background=True,
)
```

In API mode, upload the ontologies first through `POST /api/v1/ontologies` using
the same authenticated user as the MCP server. Keys are sent as repeated
`ontology_key` form fields. In local mode, keys resolve through `OntologyService`
in the default user's ontology store under this instance's data root (a local
folder or an `s3://` prefix); uploads to a remote instance are not copied into it.
Unknown or inaccessible keys fail the write. Background failures are reported by
`cognify_status`.

Omitting `ontology_key` (or passing an empty list) preserves the configured
server ontology, including `ONTOLOGY_FILE_PATH`. Ontology selection is only for
permanent writes: combining a nonempty key with `session_id` returns an error
because session-cache writes do not perform extraction.

## Development and Debugging

### Debugging

Use the **`fastmcp`** CLI, not `mcp`. Since the FastMCP 3 migration this server is a
standalone `fastmcp.FastMCP` instance, which the `mcp` CLI does not recognise —
`mcp dev src/server.py` fails with *"Ignoring object 'src/server.py:mcp' as it's not a
valid server object"*.

Inspect the server without launching anything (fast sanity check — name, version, tool count):

```bash
uv run fastmcp inspect src/server.py:mcp
```

Run it against the MCP Inspector UI:

```bash
uv run fastmcp dev src/server.py:mcp
```

Open the inspector with a longer timeout — cognee's first call can be slow while the
databases initialise:

```
http://localhost:5173?timeout=120000
```

To apply new changes while developing cognee:

1. Update dependencies in the cognee folder if needed
2. `uv sync --group dev --reinstall`
3. `uv run fastmcp dev src/server.py:mcp`

> The `:mcp` suffix names the server object in the file. Without it the CLI has to guess,
> and the guess is not reliable across FastMCP versions.

### Development

In order to use local cognee:

1. Uncomment the following line in the cognee-mcp [`pyproject.toml`](pyproject.toml) file and set the cognee root path.
    ```
    #"cognee[postgres-binary,docs,neo4j] @ file:/path/to/your/cognee"
    ```
    Replace `/path/to/your/cognee` with the absolute path to your cognee checkout, and
    comment out the released `"cognee[...]==1.6.17"` line directly below it —
    otherwise both requirements apply and uv resolves the published package instead.

2. Install dependencies with uv in the mcp folder
    ```
    uv sync --reinstall
    ```

    Re-run this after every change to the local cognee checkout.

> **Note:** editing that line modifies the tracked `pyproject.toml` and rewrites
> `uv.lock` with a machine-local absolute path. Revert both before committing —
> `git checkout -- pyproject.toml uv.lock` — or the path leaks into the repo.

## Code of Conduct

We are committed to making open source an enjoyable and respectful experience for our community. See <a href="https://github.com/topoteretes/cognee/blob/main/CODE_OF_CONDUCT.md"><code>CODE_OF_CONDUCT</code></a> for more information.

## 💫 Contributors

<a href="https://github.com/topoteretes/cognee/graphs/contributors">
  <img alt="contributors" src="https://contrib.rocks/image?repo=topoteretes/cognee"/>
</a>


## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=topoteretes/cognee&type=Date)](https://star-history.com/#topoteretes/cognee&Date)
