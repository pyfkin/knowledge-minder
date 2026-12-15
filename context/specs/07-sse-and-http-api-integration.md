# KM-013 — SSE and HTTP API Integration

## Status and scope

Pending owner approval. Target `feature/llm-api-integration` at `3377d41`. Expose the existing [answer service](../../backend/app/services/grounded_answers.py) through one POST operation. Follow [AGENTS.md](../../AGENTS.md), the [architecture decision](../../docs/adr/0001-architecture-and-ai-boundary.md) and the [threat model](../../docs/security/threat-model.md).

Retain [KM-011](05-llm-adapter-and-structured-outputs.md) non-streaming Ollama requests, validation and shared execution budgets, and [KM-012](06-document-context-and-safe-tool-calling.md) source selection, authorization and evidence integrity. The controlled local caller must be authorized for every supplied ID. UUID validation and offer membership do not establish user access rights.

## HTTP contract

`POST /api/v1/answers` accepts `application/json`. Use a strict Pydantic object with forbidden extras, hidden error inputs and no type coercion. Reuse domain text rules and the hyphenated hexadecimal UUID pattern. Convert validated strings to UUIDs and the additional list to a tuple at the HTTP boundary.

| Field | JSON contract |
|---|---|
| `question` | Required nonblank string, valid UTF-8, no U+0000, at most 384 UTF-8 bytes. Preserve the original text. |
| `primary_document_id` | Required UUID string, either hex case. |
| `additional_document_ids` | Optional array of UUID strings, defaults to `[]`. Reject null and more than five entries before deduplication. Leave ordering, deduplication and primary exclusion to the service. |

Set FastAPI `max_body_size=8192` before JSON parsing. The raw body and decoded question have independent byte limits. Invalid requests must cause no source reads or provider calls.

| Before response start | HTTP response |
|---|---|
| Framework body parsing failure other than JSON syntax or overflow | 400, `{"detail":"Invalid request body"}` |
| Raw body overflow | 413, preserve native `text/plain` or `application/json` Content Too Large response |
| Malformed JSON or schema validation failure | 422, `{"detail":"Invalid answer request"}` |
| Unexpected application failure preparing the response | 500, `{"detail":"Internal server error"}` |

Handle validation and parsing errors locally to this route. Construct fixed responses independently of Pydantic error rendering. Never copy input, error locations, unknown keys, messages, context, parser excerpts or exception strings into responses or diagnostics. Keep document handlers unchanged. Use fixed safe diagnostic codes for unexpected failures and preserve cancellation.

After request validation, send HTTP 200 with `Content-Type: text/event-stream; charset=utf-8`, `Cache-Control: no-store`, `X-Accel-Buffering: no` and no Content-Length. Start the service only after the header send succeeds. No preflight source lookup. Missing primary is consequently an SSE failure.

Document the request constraints, actual error shapes including both 413 variants, SSE framing, examples, ordering and incomplete-stream behavior in OpenAPI. Advertise only `text/event-stream` for 200. Consumers need a streaming POST client such as Fetch.

## SSE contract

Each UTF-8 frame has a fixed event name, one compact JSON data line and a blank line. Escape embedded line breaks through JSON serialization. For example,

```text
event: progress
data: {"stage":"preparing"}

```

| Event | JSON data | Emission point |
|---|---|---|
| `progress` | `{"stage":"preparing"}` | Enter source preparation under the active deadline. |
| `progress` | `{"stage":"planning"}` | Eligible offers exist and planning begins. |
| `tool_started` | `{"tool":"get_source_excerpt"}` | Immediately before the authorized additional read. |
| `tool_completed` | `{"tool":"get_source_excerpt","outcome":"success"}` | Additional evidence has been fitted and accepted. Use `"unavailable"` instead when the authorized row disappeared. |
| `progress` | `{"stage":"generating"}` | Enter final generation once, including any internal retries. |
| `final` | Five-field answer object defined below | Successful terminal event after the service returns. |
| `error` | `{"code":"deadline_exceeded"}` or another code below | Failed terminal event while delivery is still available. |

On success follow table order through `final`. Omit planning and both tool events without eligible offers. Omit both tool events when the planner declines or a proposal is rejected before authorization. A recoverable tool outcome continues to generation. A terminal failure can end any prefix, including after `tool_started` without a completion event. Never repeat stages for retries.

`final` contains exactly `status`, `text`, `cited_document_ids` (UUID string array), `reasoning` and `missing_information` (string array). Both `answered` and `insufficient_evidence` are successful outcomes. Publish only the fully schema- and domain-validated result. No draft or token delivery.

Progress and errors use only server-defined values. Exclude questions, IDs, titles, excerpts, proposed names, tool arguments, provider payloads, database details and exception text. No heartbeat, event IDs, replay, reconnection or separate completion event. EOF without a complete terminal frame means an incomplete result. Clients must not infer success or automatically resubmit.

### Public errors after HTTP 200

Map by exception type. Keep HTTP status unchanged. Never derive a public code from an exception message.

| Application exception | Public code |
|---|---|
| `PrimarySourceNotFound` | `primary_source_not_found` |
| `AnswerInputInvalid` | `invalid_input` |
| `AnswerInputTooLarge` | `input_too_large` |
| `SourceRetrievalFailed` | `source_retrieval_failed` |
| `AnswerConfigurationInvalid` | `service_unavailable` |
| `ProviderRequestFailed` | `provider_failed` |
| `ProviderBudgetExceeded` | `provider_budget_exceeded` |
| `ProviderProtocolError` | `provider_protocol_error` |
| `AnswerDeadlineExceeded` | `deadline_exceeded` |
| `AnswerRefused` | `answer_refused` |
| `AnswerTruncated` | `answer_truncated` |
| `ToolPolicyViolation` | `tool_policy_violation` |
| `AnswerValidationExhausted`, `GroundedAnswerValidationError` | `answer_validation_failed` |
| Other unexpected application exception | `internal_error` |

## Integration and task ownership

Add an optional keyword-only `on_progress: ProgressCallback | None = None` to `answer_question()`. Define an immutable, closed set of application progress values and an awaited callback returning None in the service. Keep HTTP and SSE types outside the service. Wrap the reader supplied to `execute_tool()` to observe authorized reads, leaving dispatch and authorization intact. Emit completion in the service after resolving the outcome. Keep one controller, one client, one workflow and the existing return type.

Return an endpoint-specific ASGI response through FastAPI's regular response path. Use the installed SSE formatter and await each send directly for backpressure. FastAPI 0.165.0's SSE generator adds buffering and pings. Starlette 1.10.0's streaming response uses a disconnect listener below ASGI HTTP 2.4 and send failures from 2.4 onward. A silent provider wait needs concurrent disconnect detection on both paths. Installed Uvicorn 0.55.0 advertises 2.3 and can silently return from a disconnected send.

Own exactly two tasks in a request-scoped `asyncio.TaskGroup`. Normal child completion alone does not cancel siblings.

1. The workflow task is the sole sender. It sends headers, runs the service once with the awaited progress callback and sends a terminal frame when possible. Use `more_body=True` for progress and tool frames and `more_body=False` on the terminal frame. On every exit, including normal completion and delivery failure, explicitly stop the listener.
2. The listener alone consumes ASGI receive after body parsing. On `http.disconnect` or receive failure, mark delivery closed before cancelling the workflow. Do not send an error. Coordinate both tasks so early completion cannot strand a sibling or repeatedly cancel cleanup.
3. On external cancellation cancel and await both tasks and propagate cancellation. Preserve existing database, provider response and client cleanup. Never return with a surviving owned task. Local cancellation cannot confirm cessation of provider GPU inference.

### Deadline and delivery rules

- Bound **each** ASGI send, including headers and either terminal frame, to five seconds. Progress sends run inside the unchanged workflow deadline. Header and terminal sends have their own delivery bound outside the service invocation.
- Track delivery state across the callback boundary. Mark each send in flight before awaiting it. Restore availability only after a successful nonterminal send while still connected. Reserve the sole terminal attempt before awaiting its send. Never retry a terminal frame.
- Any send failure, timeout or interruption closes delivery permanently. Unwind service work and stop both tasks. Record interruption at the send boundary before cancellation can be translated into `AnswerDeadlineExceeded` by the controller. Never classify a transport failure as an application failure.
- Deadline exhaustion between sends permits one `deadline_exceeded` event if delivery remains open. Deadline expiry or cancellation during an active send leaves its delivery indeterminate. Attempt no further send, including an error or closing frame. External cancellation still propagates.

## Acceptance and verification

- **HTTP.** Exercise minimal and complete requests, invalid types, nulls, malformed UUIDs, extras, blank text, NUL, surrogates, malformed JSON and parser failures. Test 384/385 UTF-8 bytes, five/six supplied IDs including duplicates, and 8192/8193 raw bytes with declared, absent and misleading lengths. Check rejection before application I/O.
- **Privacy.** Inspect actual HTTP bodies, SSE frames and captured diagnostics with synthetic markers in unknown field names, values, malformed JSON, validation messages, tool arguments, provider failures and database exceptions. Verify fixed validation bodies and all public error mappings. Include non-finite numbers and invalid Unicode.
- **Workflow.** Use synthetic retrieval and settings with real adapters over mock transport. Assert exact framing, escaped multiline text, headers and event order for direct, no-call, rejected, successful and vanished-source paths. Verify no unauthorized reads, stable evidence, shared attempts, both final statuses, rejected draft followed by success, validation exhaustion, missing primary and terminal retrieval failure. Assert no duplicate tool work, leaked drafts or post-terminal events.
- **Lifecycle.** Drive the app directly with ASGI HTTP **2.3 and 2.4** scopes, controlled receive/send, synchronization barriers and bounded waits. Observe progress before allowing completion. Disconnect separately during provider I/O, database retrieval and retry backoff. Exercise blocked delivery, per-send timeout, failed header/progress/terminal sends, workflow deadline between sends and during an active send, normal completion and external cancellation. Track send attempts even when they fail. Assert listener exit, cancellation propagation where applicable, resource closure, no later retry, no surviving owned tasks and at most one terminal attempt. Require zero terminal attempts after interrupted progress. Use buffered TestClient only for completed responses.
- **Compatibility.** Compare generated OpenAPI with the baseline, allowing only the new operation and its required schemas. Verify startup, health, document endpoints, Swagger and OpenAPI remain independent of provider traffic and LLM settings. Check documentation links and the scoped diff.

After implementation approval, run the unchanged [mandatory offline verification](../../README.md#local-backend-verification) from the repository root.

```powershell
& .\backend\.venv\Scripts\python.exe -I -S -B .\backend\verify.py
```

Keep [R-04](04-verification-and-engineering-constraints.md#accepted-sca-limitation) **UNRESOLVED**. Comprehensive live HTTP verification and CI integration belong to KM-014.

## Exact proposed implementation scope

| File | Responsibility |
|---|---|
| `backend/app/main.py` | Register the router. |
| `backend/app/routers/answers.py` (new) | HTTP boundary, local errors, OpenAPI, ASGI lifecycle and SSE delivery. |
| `backend/app/schemas/answers.py` (new) | Request and public event payload models. |
| `backend/app/services/grounded_answers.py` | Optional progress observation. |
| `backend/tests/test_answers.py` (new) | HTTP, SSE, privacy and direct ASGI cases. |
| `backend/tests/test_grounded_answer_service.py` | Progress and workflow invariants. |
| `backend/tests/test_app.py` | OpenAPI and existing HTTP compatibility. |
| `README.md` | Client contract, limits and verification boundaries. |
| `docs/architecture/overview.md` | Current interactions and ownership. |
| `docs/adr/0001-architecture-and-ai-boundary.md` | Implementation status only. |
| `docs/security/threat-model.md` | Caller trust, disclosure, delivery limits and residual risks. |

No new dependencies, queues, generic event infrastructure, migrations, frontend, provider changes or runner changes.
