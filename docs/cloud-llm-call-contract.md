# Build an eval dataset from captured LLM calls

The SDK sends one record per LLM call in the `records` array of `POST /capture`. Each eval example pairs the scrubbed instructions and input with the model's observed output. The [sample batch](../cognee/tests/unit/modules/observability/fixtures/cloud_llm_call_batch.json) contains a successful graph extraction and a failed call. Product telemetry has a separate [contract](cloud-telemetry-contract.md).

## Grade an extraction

Select successful extraction calls with scrubbed content and a non-null output. In the sample, the passage says that Juniper Tools uses `[PII_1]` for support. Parse the output as JSON and resolve the edge's source and target IDs against the graph nodes. A grader can check whether the model extracted `Juniper Tools → has_support_mailbox → [PII_1]` in the correct direction. For supervised scoring, a reviewer can attach a reference answer or label using `event_id`. The observed output is the prediction being graded.

## What each record carries

| Fields | How to use them |
| --- | --- |
| `system_prompt`, `text_input`, `output` | Instructions, source text and observed response. All three use consistent replacements within a call. Structured output is serialized JSON text. A failed call has null output. |
| `content_included`, `content_scrubbed` | Include text in cloud records only after scrubbing. Both flags must be true for a content-bearing row. With content disabled, the three text fields are null and the scrubbed flag is false or absent. |
| `stage`, `caller`, `run_id`, `chunk_id` | Identify the task, surrounding operation, pipeline run and source chunk when available. Caller and chunk ID may be omitted. |
| `model`, `framework`, `response_type` | Configured model, adapter and expected result type. Use these to compare runs and interpret outputs. |
| `system_prompt_sha256`, `system_prompt_chars`, `text_input_chars`, `output_chars` | Original prompt fingerprint and original character counts, measured before scrubbing. |
| `status`, `error_class` | Call outcome (`ok` or `error`) and exception type on failure. Keep failed calls available for failure analysis. |
| `schema_version`, `event_id`, `started_at`, `duration_ms`, `tokens_in`, `tokens_out` | SDK record version (2), call UUID, UTC start time, latency and token usage. Unknown counts are null. |

## Changing the record format

Adding an optional field keeps the same `schema_version`. Removing or renaming a field, or changing its meaning, requires a new version. See the [SDK record definition](../cognee/modules/observability/llm_calls/record.py).

Update the proxy to accept the new format and the MotherDuck loader to store it before enabling the exporter to send it. Both must still handle records from SDK versions in use.

## When the proxy reports success

1. Check every record against the table above, including field types, UUID and timestamp format. Reject the whole batch if any record is invalid or includes an unknown field.
2. Add `tenant_id` to each record using the tenant identity from the authenticated request.
3. Report success only after the whole batch is saved and can survive a proxy restart.

## What happens on a retry

If the SDK loses the response, it resends the original event IDs. The loader uses `(tenant_id, event_id)` to identify a call. Sending the sample twice for one tenant should leave exactly two rows in MotherDuck, one for the successful call and one for the failed call.

Before rollout, the proxy and analytics maintainers should confirm who handles authentication, how the proxy saves batches for the loader, and how the loader writes the table.
