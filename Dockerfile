# Official Ladybug extension binaries — this image is the origin content
# behind extension.ladybugdb.com, so copying from it here means the JSON
# extension ships in the image and is never downloaded at runtime (see
# cognee_db_workers/ladybug_extensions/README.md). All published versions are
# collected (~1.7 MB per version pair) so this stage never needs touching when
# the ladybug constraint changes; at runtime the loader only reads the
# directory matching the installed ladybug version.
# Pinned by digest so a compromised :latest tag cannot inject binaries into
# the shipped image — same digest as scripts/fetch_ladybug_json_extension.sh,
# which documents how to refresh both together on a ladybug bump.
FROM ghcr.io/ladybugdb/extension-repo@sha256:12c5a7f349e8b4c33e08b6ae37d3cf0373c902ac797079f9bf6252e2751be4d4 AS ladybug-extensions
RUN mkdir -p /bundle && cd /usr/share/nginx/html && \
    for f in v*/linux_*/json/libjson.lbug_extension; do \
        d="/bundle/${f%/json/libjson.lbug_extension}"; \
        mkdir -p "$d" && cp "$f" "$d/libjson.lbug_extension"; \
    done

# Use a Python image with uv pre-installed
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim@sha256:e5b65587bce7de595f299855d7385fe7fca39b8a74baa261ba1b7147afa78e58 AS uv

# Install the project into `/app`
WORKDIR /app

# Enable bytecode compilation: without it the venv ships no .pyc files, so
# every container cold start recompiles the entire dependency tree from
# source (measured on cognee-saas-pod: ~8s of a ~13s import, halving startup).
ENV UV_COMPILE_BYTECODE=1

# Copy from the cache instead of linking since it's a mounted volume
ENV UV_LINK_MODE=copy

# Set build argument
ARG DEBUG

# Office, OpenDocument, HTML, e-mail and EPUB files are read with the slim docling
# extra (`docling`, no torch), installed by both sync steps below. Legacy .doc/.xls/.ppt
# also need LibreOffice, which the image does not carry; PDF and image conversion
# through docling needs `docling-full` (the default PDF path uses pypdf).
# Additional optional-dependency groups to install, separated by spaces.
# Example: docker build --build-arg COGNEE_EXTRAS="aws langchain" .
# Keep this applied to both sync steps: the second exact sync would otherwise
# remove extras installed only in the dependency-cache layer.
ARG COGNEE_EXTRAS=""

# Set environment variable based on the build argument
ENV DEBUG=${DEBUG}

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    libpq-dev \
    git \
    curl \
    cmake \
    clang \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy pyproject.toml and lockfile first for better caching
COPY README.md pyproject.toml uv.lock entrypoint.sh ./

# Install the project's dependencies using the lockfile and settings
RUN --mount=type=cache,target=/root/.cache/uv \
    set -eu; \
    set -f; \
    set --; \
    for extra in ${COGNEE_EXTRAS}; do \
        set -- "$@" --extra "$extra"; \
    done; \
    uv sync "$@" --extra debug --extra api --extra postgres --extra neo4j --extra llama-index --extra aws --extra dlt --extra ollama --extra mistral --extra groq --extra anthropic --extra instructor --extra docling --extra capture-scrub --frozen --no-install-project --no-dev --no-editable

# Then, add the rest of the project source code and install it
# Installing separately from its dependencies allows optimal layer caching
COPY ./cognee /app/cognee
COPY ./cognee_db_workers /app/cognee_db_workers
# Bundle the JSON extension for both image arches; the loader picks the file
# matching the installed ladybug version and runtime platform.
COPY --from=ladybug-extensions /bundle/ /app/cognee_db_workers/ladybug_extensions/
# Compatibility shim that re-exports ladybug under the legacy `kuzu`
# module name. Listed in [tool.hatch.build.targets.wheel] packages, and
# imported at module load by alembic/versions/b9274c27a25a_kuzu_11_migration.py.
COPY ./kuzu /app/kuzu
RUN --mount=type=cache,target=/root/.cache/uv \
    set -eu; \
    set -f; \
    set --; \
    for extra in ${COGNEE_EXTRAS}; do \
        set -- "$@" --extra "$extra"; \
    done; \
    uv sync "$@" --extra debug --extra aws --extra api --extra postgres --extra neo4j --extra llama-index --extra dlt --extra ollama --extra mistral --extra groq --extra anthropic --extra instructor --extra docling --extra capture-scrub --frozen --no-dev --no-editable

# The GLiNER runtime (keyless graph extraction): CPU-only torch from the PyTorch index
# plus the gliner extra, baked in so a container never installs it at runtime. Runs
# after the exact sync above, which would remove anything not in the lockfile.
RUN --mount=type=cache,target=/root/.cache/uv \
    /app/.venv/bin/python -m cognee.tasks.graph.gliner_demo.install

# spaCy's English model (~12 MB) for LLM call capture scrubbing, baked in so a container
# never downloads it at runtime. spaCy models are not on PyPI, so the wheel is pinned by hash.
ARG SPACY_MODEL_WHEEL=en_core_web_sm-3.8.0-py3-none-any.whl
ARG SPACY_MODEL_SHA256=1932429db727d4bff3deed6b34cfc05df17794f4a52eeb26cf8928f7c1a0fb85
RUN --mount=type=cache,target=/root/.cache/uv \
    set -eu; \
    curl -fsSL -o "/tmp/${SPACY_MODEL_WHEEL}" \
        "https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/${SPACY_MODEL_WHEEL}"; \
    echo "${SPACY_MODEL_SHA256}  /tmp/${SPACY_MODEL_WHEEL}" | sha256sum -c -; \
    uv pip install --python /app/.venv/bin/python --no-deps "/tmp/${SPACY_MODEL_WHEEL}"; \
    rm "/tmp/${SPACY_MODEL_WHEEL}"

FROM python:3.12-slim-bookworm@sha256:782412e85d0f0984994c290652577d4018aff08145c85b262bb63dc0c7522254

# git: the code-graph route shallow-clones GitHub/GitLab repository URLs at
# runtime (cognee/tasks/code_graph/resolve_repo.py); without it every remote
# repo passed to add()/remember() fails with CodeRepositoryError.
# ca-certificates: the base is pinned by digest, so its CA bundle is frozen at
# that image; installing it here pulls bookworm-security's current one (the
# eMudhra revocation, ENG-28, shipped as 20250419~deb12u2).
RUN apt-get update && apt-get install -y \
    libpq5 \
    curl \
    git \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Run as the same non-root user as the cognee-mcp image (uid/gid 1000) so both
# containers can share the storage volumes without ownership conflicts (a
# root-created database directory is unwritable for the uid-1000 MCP server).
# Created before the COPY so ownership is set in that single layer — a
# separate `chown -R /app` would copy the whole tree up into a second layer.
# /cognee-storage is baked into the image cognee-owned so a fresh named
# volume mounted there initializes with the right ownership.
# ``chown cognee /app`` (the directory inode only): WORKDIR created /app as
# root, and ``COPY --chown`` sets ownership on the copied content, not the
# pre-existing target dir — without this the non-root user cannot create
# ``$HOME/.lbdb`` and the build-time extension pre-install silently fails.
RUN groupadd --system --gid 1000 cognee \
    && useradd --system --uid 1000 --gid cognee --no-create-home --shell /usr/sbin/nologin cognee \
    && mkdir -p /cognee-storage/system /cognee-storage/data \
    && chown -R cognee:cognee /cognee-storage \
    && chown cognee:cognee /app

COPY --from=uv --chown=cognee:cognee /app /app

# Strip Windows carriage returns (fixes "no such file" on Windows Docker)
RUN sed -i 's/\r$//' /app/entrypoint.sh && chmod +x /app/entrypoint.sh

# Place executables in the environment at the front of the path
ENV PATH="/app/.venv/bin:$PATH"

# Fail the build unless the capture scrubber's model loads with no network.
RUN --network=none python -c "import spacy; spacy.load('en_core_web_sm')"

ENV PYTHONPATH=/app
# ENV LOG_LEVEL=ERROR
ENV PYTHONUNBUFFERED=1
# Writable HOME for the non-root user (~/.cognee logs, tool caches).
ENV HOME=/app
# Default storage OUTSIDE the source tree: the ./cognee bind mount exists for
# dev reload and must not double as the persistence location (host-uid
# sensitive, pollutes the checkout, and was shared with the MCP container by
# accident rather than by design). docker-compose mounts named volumes here.
ENV SYSTEM_ROOT_DIRECTORY=/cognee-storage/system
ENV DATA_ROOT_DIRECTORY=/cognee-storage/data

USER cognee

# Pre-install Kuzu/Ladybug's JSON extension at build time (network is available
# here) so it is baked into the image — same mechanism as the cognee-mcp
# image. As root the server used to INSTALL it at runtime into /root/.lbdb on
# every boot; as the non-root user that runtime install races between graph
# workers and fails ("Directory ... cannot be created"). Best-effort: a failed
# download must not break the image build.
RUN python -c "from cognee_db_workers._kuzu_helpers import install_json_extension_local; install_json_extension_local(buffer_pool_size=268435456)" \
    || echo "WARNING: JSON extension pre-install skipped (no network at build time); it will be installed on first run if the container has network access."

ENTRYPOINT ["/app/entrypoint.sh"]

HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
  CMD curl -f http://localhost:8000/health || exit 1
