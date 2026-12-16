# LoCoMo on cognee

Runs the [LoCoMo](https://github.com/snap-research/locomo) long-term conversational memory benchmark on cognee: dated 6-turn windows through `remember()`, hybrid retrieval, one answer prompt for every question, and an LLM judge.

Cognee answered about **91%** of 1,762 evaluated questions correctly according to `gpt-5.1`, with answers by `gpt-5-mini` from hybrid retrieval 20/20/20 over memories built with Cognee's standard ingestion prompts. For transparency, we report two runs on the same memories, which scored 90.7% and 91.3%. The evaluated questions leave out open-domain questions and 143 questions whose gold answer an audit flags; [`report_artifacts/README.md`](report_artifacts/README.md#evaluation-scope) gives the rule and the counts.

The [technical report](REPORT.md) describes the method, the scope and the grading rules, and an additional configuration: the hybrid retriever's default depth (5/5/5) with adapted ingestion and the global context index, 89.7% in one run. Answers, verdicts, summaries and run configurations of the 91.3% run and of the additional configuration are in [`report_artifacts/`](report_artifacts/).

## Running

```bash
# main configuration: hybrid retrieval 20/20/20, standard ingestion
uv run python -m cognee.eval_framework.locomo.run_locomo_eval --conversations 0-9

# additional configuration: default retrieval depth 5/5/5 with the global context index, adapted ingestion
uv run python -m cognee.eval_framework.locomo.run_locomo_eval --conversations 0-9 \
    --resolve-dates \
    --extraction-prompt cognee/eval_framework/locomo/prompts/graph_extraction_conversations.txt \
    --summary-prompt cognee/eval_framework/locomo/prompts/summarize_content_questions.txt \
    --global-context-index \
    --config-json-path cognee/eval_framework/locomo/configs/locomo_hybrid_5_5_5_gci.json
```

Each command writes a fresh run directory (`temp/locomo_runs/<timestamp>` unless `--run-dir` is given) and summarises it into `locomo_summary.json` and `locomo_summary.md` there. The dataset is downloaded to `temp/locomo_data/locomo10.json` when missing; compare its SHA-256 with `dataset_sha256` in the run configurations of `report_artifacts/`. Values in a `.env` file take precedence over the settings the driver passes to its child processes, such as `LLM_MODEL` and the database locations, so keep the file consistent with the driver's options.

Only evaluated questions are answered and judged: `answer.py` drops the excluded ones before retrieval, following [`scope.py`](scope.py) and `--gold-exclusions` (default `report_artifacts/gold_exclusions.json`). The driver refuses to aggregate a run directory that holds answers to excluded questions; [`report_artifacts/README.md`](report_artifacts/README.md#filtering-existing-run-records) shows how to filter such records.

## Running in GitHub Actions

LoCoMo is an **opt-in release test**, off by default. In **Actions → Release Test
Workflow → Run workflow**, select the release candidate branch or tag and enable
**Run the full paid LoCoMo benchmark** (`run_locomo`). This runs all conversations
(`0-9`) once with the standard `20-20-20` configuration. It evaluates the checked-out
source, so the release workflow's `cognee_version` input does not apply to this job.
Execution failures fail the job; accuracy is reported without an accuracy threshold.

LoCoMo does **not** run automatically on any PR, including release PRs and drafts,
or on pushes, nightly tests or scheduled canary releases. Release branches have
varied names (for example `release-v1.6.10` and `feature/sdk-1758-release-v1611-...`);
the explicit opt-in avoids guessing from a branch name or its target. A full run
makes paid model calls and can take several hours. PR updates do not restart it.
The additional `5-5-5-gci` experiment remains a standalone manual option.

To run release tests with LoCoMo using the CLI (replace the ref with the candidate):

```bash
gh workflow run release_test.yml --repo topoteretes/cognee --ref release-v1.6.10 \
  -f run_locomo=true
```

For a standalone run in `topoteretes/cognee`, open **Actions → LoCoMo benchmark →
Run workflow** and select the branch or tag to evaluate (normally `dev`). Choose:

- **conversations:** `0-9` for the full benchmark, `1` for one complete conversation,
  or a selection such as `0,3-5`. The quick check still ingests the whole selected
  conversation and evaluates all its in-scope questions.
- **configuration:** `20-20-20` for standard ingestion, or `5-5-5-gci` for the
  additional experiment with date resolution, adapted extraction and summary prompts,
  and the global context index. These are the commands in [REPORT.md A.2](REPORT.md#a2-configurations-and-rerun-commands).

With GitHub CLI:

```bash
gh workflow run locomo_eval.yml --repo topoteretes/cognee --ref dev \
  -f conversations=1 -f configuration=20-20-20
```

You need repository write access. GitHub must first have the workflow on the
[default branch (`main`)](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/manually-run-a-workflow);
merging it only to `dev` does not enable the initial standalone dispatch. The
existing Release Test Workflow can call the benchmark when dispatched on a ref
containing these changes with `run_locomo=true`. The selected branch or tag must
contain the workflow and harness. To evaluate an exact commit, use a branch or tag
pointing to it; the actual checkout SHA is recorded.

The workflow uses the existing **`OPENAI_API_KEY` repository secret** for all model
calls. The key must have access to `gpt-5-mini` (ingestion and answers),
`text-embedding-3-large` (embeddings), and `gpt-5.1` (judge). Model names are fixed
in this workflow, independent of the generic CI model secrets. It uses
`./.github/actions/cognee_setup` with the `evals` extra and calls the existing driver;
it adds no prompts, grading rules or accuracy gate. The reusable workflow also
accepts only dispatches in the upstream repository from **LoCoMo benchmark** or
an explicitly opted-in **Release Test Workflow**. A nightly workflow started by
dispatch is rejected too: the caller's workflow name is checked along with its event.

Download **`locomo-<run-id>-<attempt>`** from the workflow run's **Artifacts** section.
It contains the run directory: per-conversation `qa/` records, ingestion reports and
logs, memory data, `locomo_summary.json`, `locomo_summary.md`, the driver's manifest,
and CI `run_config.json` with the commit, models, installed versions and hashes.
The accuracy Markdown is also copied to the job summary. Failed runs still attempt
to publish partial output and are labeled incomplete. Cancelled runs skip final
metadata, summaries and uploads; cancellation does not recover tokens already spent.
Runner termination or the six-hour job limit can prevent final uploads. Reruns use
a new attempt number and do not replace earlier artifacts. Retention follows the repository policy (normally
90 days); download results before they expire. Nothing is committed to `report_artifacts/`.

For the first full `dev` run, compare the 1,762 evaluated questions with the published
main-configuration scores of **90.7% and 91.3%**, and explain a difference of more
than about one percentage point in [ENG-32](https://linear.app/cognee/issue/ENG-32).
Do not compare a single-conversation check or the additional experiment against
that full-benchmark reference. Review the dataset and prompt hashes and the code
changes noted in REPORT.md A.2: a current checkout rebuilds memories with newer
code than the published cognee 1.5.4 runs. Record runtime from the Actions job and
per-conversation reports, and cost from the OpenAI project's usage for that run;
the workflow does not calculate dollar cost or enforce an accuracy threshold.

## Layout

- `run_locomo_eval.py` — the driver: one command for the whole benchmark
- `ingest.py`, `answer.py` — one conversation each, started by the driver: ingestion, then answers and judge; the four ingestion options are documented in `ingest.py`
- `scope.py` — which questions are evaluated
- `preprocess.py` — the dated 6-turn windows and the overview document
- `dates.py` — relative dates resolved before ingestion (`--resolve-dates`)
- `aggregate.py` — the summary tables of a run
- `metrics/llm_judge.py`, `eval_adapter.py` — the LLM judge and its hook into the harness
- `prompts/` — the judge prompt, the date-resolution prompt and the two adapted ingestion prompts
- `qa_prompts/unified.txt` — the answer prompt
- `configs/` — retrieval settings: 20/20/20, and 5/5/5 with the global context index
- `report_artifacts/` — per-question answers and verdicts of one run of each configuration (evaluated questions only), their summaries, ingestion reports and run configurations, and the gold exclusions
- `REPORT.md` — the technical report
