# Build an eval dataset from captured LLM calls

The SDK sends one record per LLM call in the `records` array of `POST /capture`. Each eval example pairs the scrubbed instructions and input with the model's observed output. The [sample batch](../cognee/tests/unit/modules/observability/fixtures/cloud_llm_call_batch.json) contains a successful graph extraction and a failed call. Product telemetry has a separate [contract](cloud-telemetry-contract.md).

This page describes the intended end state. The first version must capture scrubbed prompts and answers, because records without them cannot be graded. Parts marked as planned can follow later without changing the format.

## Grade an extraction

Select successful extraction calls with scrubbed content and a non-null output. In the sample, the passage says that Juniper Tools uses `[PII_1]` for support. Parse the output as JSON and resolve the edge's source and target IDs against the graph nodes. A grader can check whether the model extracted `Juniper Tools → has_support_mailbox → [PII_1]` in the correct direction. For supervised scoring, a reviewer can attach a reference answer or label using `event_id`. The observed output is the prediction being graded.

## What each record carries

| Fields | How to use them |
| --- | --- |
| `system_prompt`, `text_input`, `output` | Instructions, source text and observed response. All three use consistent replacements within a call. `output` is the parsed result, serialized as JSON text when structured, not the provider's raw reply. A failed call has null output. |
| `content_included`, `content_scrubbed` | Include text in cloud records only after scrubbing. Both flags must be true for a content-bearing row. With content disabled, the three text fields are null and the scrubbed flag is false or absent. |
| `tenant_id` | Cloud customer that made the call. The Cloud exporter sets it on every record. |
| `stage`, `caller`, `run_id`, `chunk_id` | Identify the task, surrounding operation, pipeline run and source chunk when available. Records cover every LLM call, not only extraction, so `chunk_id` is present only for calls about one chunk. Caller and chunk ID may be omitted. |
| `model`, `framework`, `response_type` | Configured model, adapter and expected result type (`KnowledgeGraph` in the sample; other calls use other types). Use these to compare runs and interpret outputs. |
| `system_prompt_sha256`, `system_prompt_chars`, `text_input_chars`, `output_chars` | Original prompt fingerprint and original character counts, measured before scrubbing. |
| `status`, `error_class` | Call outcome (`ok` or `error`) and exception type on failure. Keep failed calls available for failure analysis. |
| `schema_version`, `event_id`, `started_at`, `duration_ms`, `tokens_in`, `tokens_out` | SDK record version (2), call UUID, UTC start time, latency and token usage. Unknown counts are null. |

## Planned fields

These optional fields may be absent or null until the SDK fills them in. The proxy and loader should accept them from the start.

| Field | What it adds |
| --- | --- |
| `sdk_version` | Cognee release that made the call, to trace a quality change to a release. |
| `response_model` | Exact model version the provider reports, such as `gpt-4o-mini-2024-07-18`. |
| `temperature`, `max_tokens` | Generation settings used for the call. |
| `raw_output` | Provider's reply when it could not be parsed. It is text content, so the same scrubbing and storage rules apply. |

## Changing the record format

Adding an optional field keeps the same `schema_version`. Removing or renaming a field, or changing its meaning, requires a new version. See the [SDK record definition](../cognee/modules/observability/llm_calls/record.py).

Update the proxy to accept the new format and the MotherDuck loader to store it before enabling the exporter to send it. Both must still handle records from SDK versions in use.

## When the proxy reports success

1. Check every record against the tables above, including field types, UUID and timestamp format. Reject the whole batch if any record is invalid.
2. Drop fields the proxy does not recognize, keep the record, and log how many were dropped. A newer SDK must not lose records because the proxy is older.
3. Keep text by default when `content_included` and `content_scrubbed` are both true. If the flags are not both true, `tenant_id` is missing, or the customer is excluded (see below), set the text fields to null and both flags to false, and store the rest of the record.
4. Report success only after the whole batch is saved and can survive a proxy restart.

In the first version the proxy trusts the `tenant_id` in the record. Planned: the Cloud exporter also sends a secret shared with the proxy, and the proxy rejects requests without it. Until then, anyone who can reach the endpoint can submit records under any customer ID.

## Whose text is excluded

The [Cognee Cloud Terms of Use](https://www.cognee.ai/terms-of-use) allow scrubbed content from self-service plans to be used to improve Cognee Cloud. Store records without text for:

- customers with a signed order
- customers who turned off this use in their account settings
- customers who connected a Google or Slack account, because a record does not say which source its text came from

The [Privacy Notice](https://www.cognee.ai/privacy-notice) limits de-identified training data to 5 years after collection, so stored text needs a matching retention limit.

## What happens on a retry

If the SDK loses the response, or gets a 5xx, 408 or 429, it resends the original event IDs, up to 10 attempts in total, and then discards the batch. It discards the batch at once on any other error status. The loader uses `(tenant_id, event_id)` to identify a call. Sending the sample twice for one tenant should leave exactly two rows in MotherDuck, one for the successful call and one for the failed call.

Before rollout, the proxy and analytics maintainers should confirm how the proxy saves batches for the loader, and how the loader writes the table.
