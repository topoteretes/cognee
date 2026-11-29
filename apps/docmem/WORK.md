# docmem at work: setup and the decision-model evaluation

This is the short path to build docmem from a fresh clone and run the decision-model benchmark against
**Microsoft Decision-1** on Azure AI Foundry. The run produces one Markdown report to paste back for review.

## What you need

- git, [uv](https://docs.astral.sh/uv/getting-started/installation/), a C++17 compiler (gcc, clang or MSVC):
  nanolance is built from source during setup.
- Network access, during setup only, to PyPI (or your package index), github.com (to build nanolance from
  source) and huggingface.co (the embedding model, fetched once).
- A Foundry resource with a **Microsoft-Decision-1** deployment, and its endpoint plus an API key (or Entra ID
  sign-in with `az login`).

No database, document corpus or embedding model is needed for this evaluation: the benchmark ships its item sets
in `examples/decision_bench/` (public text only: Wikipedia excerpts, the Airbus Apollo 11 model, nanos3reader).

## 1. Clone and set up (about 5 minutes)

```sh
git clone https://github.com/yoavbendor/cppognee
cd cppognee
bash apps/docmem/tools/work/setup.sh
```

This creates `apps/docmem/.venv` with nanolance (built from `yoavbendor/nanolance@main`), cognee-egress and
docmem, fetches the embedding model, then checks that they import. cognee and Ladybug are not installed (since
docmem 0.2; the packages are listed in `apps/docmem/pyproject.toml`, about 45 with their dependencies).
Variables, all optional: `DOCMEM_VENV` (venv path), `DOCMEM_PYTHON` (default 3.12), `DOCMEM_EMBED_MODEL`
(the fastembed model fetched at setup, default `BAAI/bge-small-en-v1.5`; `none` skips it when you provision
the model yourself under `FASTEMBED_CACHE_PATH`), and where nanolance comes from, `NANOLANCE_INSTALL`:

| `NANOLANCE_INSTALL` | nanolance is | needs |
|---|---|---|
| `git` (default) | built from `NANOLANCE_GIT_URL` (default the GitHub repository; set your mirror's URL) at `NANOLANCE_REF` (default `main`) | a C++17 compiler, the git repository |
| `index` | `nanolance` from your package index (an Artifactory that carries it) | nothing else |
| a path to a `.whl` file | that wheel, e.g. a version your index does not carry yet | nothing else |

A wheel to test is built from a nanolance clone with `uv build --python 3.12 --wheel bindings/python`
(into `dist/`). Its Python must be the venv's (`DOCMEM_PYTHON`, default 3.12): uv refuses a cp313 wheel in
a 3.12 venv as "incompatible with the current platform".

### On a corporate host: one egress policy for install and runtime

Copy `docs/egress.example.json` (repository root), put your internal hosts in it (package mirror, LLM,
decider, and your GitLab with role `git` in both `install` and `runtime`, so git over https to it works
during setup and at runtime), and export it before setup and before every run:

```sh
export COGNEE_EGRESS_POLICY=$HOME/cognee-egress.json
NANOLANCE_INSTALL=index bash apps/docmem/tools/work/setup.sh       # nanolance from your Artifactory
# or a wheel your Artifactory does not have yet:  NANOLANCE_INSTALL=/path/to/nanolance-*.whl bash ...
# or build it:  NANOLANCE_GIT_URL=https://<your-gitlab>/<group>/nanolance bash ...
apps/docmem/.venv/bin/python -m cognee_egress.isolate -- bash apps/docmem/tools/work/run_eval.sh
```

When nanolance is built from source (`NANOLANCE_INSTALL=git`), its C++ build clones five dependencies. Point them at your mirrors too, either all under one
group with `NANOLANCE_GIT_BASE=https://<your-gitlab>/<group>` (each is then `<group>/<owner>/<repo>.git`),
or one by one: `NANOLANCE_GIT_URL_NANOARROW` (apache/arrow-nanoarrow), `NANOLANCE_GIT_URL_ZSTD`
(facebook/zstd), `NANOLANCE_GIT_URL_CLI11` (CLIUtils/CLI11), `NANOLANCE_GIT_URL_NANOM` (yoavbendor/nanom),
`NANOLANCE_GIT_URL_NANOS3READER` (yoavbendor/nanos3reader). The build checks out pinned commits, so a
mirror must carry full history, not a shallow copy.

Setup then runs in a network namespace that can reach only the policy's `install` hosts; the evaluation
runs where only the `runtime` hosts are reachable, so the decider host must be listed there with role
`decider`. The embedding model is fetched during setup, so its host (huggingface.co, or the mirror
`HF_ENDPOINT` names) is needed in `install` only; Ladybug's extension host is no longer needed at all. A server
behind a TLS-inspecting proxy: set `DOCMEM_CA_BUNDLE` to the CA file to trust for the LLM and embedding calls. Without user namespaces (`unshare -rn true` fails), skip the `isolate` wrapper: the policy
still applies inside Python. Details and limits: `docs/egress.md`.

## 2. Point it at Decision-1

```sh
export DOCMEM_DECIDER_URL=https://<your-resource>.cognitiveservices.azure.com   # the Foundry resource endpoint
export DOCMEM_DECIDER_MODEL=<your Decision-1 deployment name>                   # deployment, not model, name
export DOCMEM_DECIDER_KEY=<api key>
# or, instead of a key, Entra ID:  export DOCMEM_DECIDER_AUTH=entra
#                                  apps/docmem/.venv/bin/python -m pip install azure-identity   (then az login)
```

The client calls `<URL>/providers/microsoft/v1/systemone`. A URL already ending in `/systemone` is used as it is.

Try one request first:

```sh
apps/docmem/.venv/bin/python -m docmem decide-check
```

It prints the parsed decision and the raw JSON response. Microsoft's documentation does not name the probability
fields; the client reads Kev's `answers[name]` shape (`noul`, `choice`, `probabilities`, `score`,
`confidence`) and fails with the field names it found if Decision-1 differs. The report below includes this
output either way, so a mismatch can be fixed from it.

## 3. Run the evaluation

```sh
QUICK=20 bash apps/docmem/tools/work/run_eval.sh    # first 20 items per task: a few minutes
bash apps/docmem/tools/work/run_eval.sh             # all 7 tasks, about 1,060 decisions
```

Outputs go to `./dbench_work/` (decisions are cached there, so a rerun only sends what is new), and the report to
`./docmem_work_report.md`. To run some tasks only: `TASKS="concept_a answerability" bash ...`.

## 4. Paste back

Paste the whole content of `docmem_work_report.md`. It holds versions, the decide-check response, the metrics
per task with timings, a few disagreement examples (benchmark text only) and the tail of the run log. Endpoint
hosts and anything that looks like a key or token are redacted, and no company data is involved.

## What is measured

Each task is a decision our knowledge-base pipeline makes today with rules or vector similarity; the report
compares Decision-1 with that baseline. Accuracy, Brier score (calibration; lower is better), AUC for yes/no
tasks, and **auto@5%**: the share of decisions Decision-1 could take on its own while staying at 95% precision.

| task | the decision |
|---|---|
| routing | which retrieval strategy a question needs |
| answerability | do the retrieved passages contain the answer |
| concept_a | which of 8 vector-ranked Wikipedia categories fits an engineering article |
| concept_b | which of 12 engineering fields an article belongs to |
| sysml_kind | the SysML element kind of a model element's text |
| alignment | does this passage describe this model element |
| maturity | concept / designed / implemented / verified |

The reference run (Kev-0.8B on a 4-core CPU) is in the report for comparison: it beat the baseline only on
concept_a (0.75 vs 0.63, 43% automatable at 5% error).

## Troubleshooting

- **nanolance fails to build:** install a C++17 compiler and CMake-compatible build tools; uv fetches CMake and
  Ninja from PyPI. Behind a proxy, set `HTTPS_PROXY` for uv and git.
- **401 / 403:** wrong key, or the key belongs to another resource. With Entra: run `az login` and check the
  role assignment (Cognitive Services User) on the resource.
- **404:** check the endpoint and the deployment name (`DOCMEM_DECIDER_MODEL`).
- **429:** rate limit; the client retries with Retry-After. Rerunning continues from the cache.
