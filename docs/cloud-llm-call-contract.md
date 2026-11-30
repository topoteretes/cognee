# Proposed cloud LLM call batch

The capture proxy and MotherDuck loader can use the same [sample batch](../cognee/tests/unit/modules/observability/fixtures/cloud_llm_call_batch.json) to develop against the SDK's existing schema-v2 call records. This proposal covers a first metadata-only delivery. The existing [product telemetry contract](cloud-telemetry-contract.md) governs a separate stream.

## SDK to proxy

Send a JSON object with a `records` array to `POST /capture`. Each array element contains exactly the seven fields in the sample. Copy the existing call's UUID, schema version, UTC start time, duration in milliseconds, status and input/output token counts. Unknown counts are null. Preserve zero counts. Project these fields explicitly so new local record fields cannot enter a batch automatically.

## Proxy to loader

Validate the entire batch before accepting it, including field types, schema version 2, UUID, timestamp and the closed status values `ok` and `error`. Reject unknown fields. Derive tenant identity from the authenticated request and attach it to each accepted record as `tenant_id`. A successful response means the whole batch has been durably accepted for loading. A sender retry uses the original event IDs, including after a lost response.

The loader writes one row per `(tenant_id, event_id)`. Loading the sample twice for one tenant should leave two rows, one successful call and one failed call. The private proxy and analytics repositories own authentication, durable handoff and table implementation. Their maintainers should confirm these proposed boundaries before rollout.
