# How LLM call metadata reaches MotherDuck

The SDK sends one record per LLM call. The capture proxy checks the records and saves them for the loader, which writes them to MotherDuck. This proposal covers call metadata only. Product telemetry has its own [contract](cloud-telemetry-contract.md).

## What the SDK sends

The SDK sends a JSON object with a `records` array to `POST /capture`. Each record copies exactly seven fields from the local call record. See the [sample batch](../cognee/tests/unit/modules/observability/fixtures/cloud_llm_call_batch.json).

| Field | Meaning |
| --- | --- |
| `schema_version` | Record format version, currently `2` |
| `event_id` | UUID assigned to the call by the SDK |
| `started_at` | Time the call started, in UTC |
| `duration_ms` | How long the call took, in milliseconds |
| `status` | `ok` or `error` |
| `tokens_in` | Number of input tokens |
| `tokens_out` | Number of output tokens |

Send `null` for an unknown token count and `0` for a known count of zero. Select the seven fields by name so that adding a local field cannot accidentally expose it.

## When the proxy reports success

1. Check every record against the table above, including field types, UUID and timestamp format. Reject the whole batch if any record is invalid or includes an unknown field.
2. Add `tenant_id` to each record using the tenant identity from the authenticated request.
3. Report success only after the whole batch is saved and can survive a proxy restart.

## What happens on a retry

If the SDK loses the response, it resends the original event IDs. The loader uses `(tenant_id, event_id)` to identify a call. Sending the sample twice for one tenant should leave exactly two rows in MotherDuck, one for the successful call and one for the failed call.

Before rollout, the proxy and analytics maintainers should confirm who handles authentication, how the proxy saves batches for the loader, and how the loader writes the table.
