# KM-018 — Grounded RAG Answers & SSE Integration

Stage 2 proposal for owner approval. Implementation requires separate approval. The accepted exploration baseline is `feature/hybrid-rag` at `9cbd5ec`.

## Scope

Deliver chunk-grounded answers through `POST /api/v2/answers` under the [product requirements](../product-spec.md), [project instructions](../../AGENTS.md), [architecture decision](../../docs/adr/0001-architecture-and-ai-boundary.md), and [threat model](../../docs/security/threat-model.md). Follow the [structured-output](05-llm-adapter-and-structured-outputs.md), [SSE](07-sse-and-http-api-integration.md), [retrieval foundation](09-retrieval-contracts-and-postgresql-foundation.md), [index publication](10-structural-chunking-and-idempotent-indexing.md), and [hybrid retrieval](11-hybrid-retrieval-and-rank-fusion.md) contracts.

Preserve the v1 request, primary-document and optional tool workflow, provider policy, event sequence, document citations, public errors, and OpenAPI operation. Health, document APIs, startup, and OpenAPI remain independent of provider availability and RAG configuration. Exclude frontend implementation, document discovery or indexing APIs, durable citation navigation, authentication infrastructure, agents, MCP, dependencies, migrations, and unrelated refactoring.

## HTTP and document scope

Accept an `application/json` object with exactly three required fields. Use strict validation with extras forbidden and no coercion.

| Field | Contract |
|---|---|
| `question` | Nonblank string, valid UTF-8, no U+0000, at most 384 encoded bytes. Preserve the original value. |
| `service_name` | ASCII string matching `^[a-z0-9][a-z0-9._-]{0,63}$`. |
| `document_ids` | Array of one to six hyphenated hexadecimal UUID strings, either hex case. Count supplied entries before deduplication. Convert to UUID values at the HTTP boundary. |

Reuse the route-local body guard and fixed responses from KM-013. The independent raw body cap is 8,192 bytes before parsing.

| Before HTTP 200 | Response |
|---|---|
| Body parsing failure other than JSON syntax or overflow | 400 with `{"detail":"Invalid request body"}`. |
| Raw body overflow | 413 with native `text/plain` `Content Too Large` or `application/json` `{"detail":"Content Too Large"}`. |
| Malformed JSON or schema violation | 422 with `{"detail":"Invalid answer request"}`. |
| Unexpected response preparation failure | 500 with `{"detail":"Internal server error"}`. |

Load `RAG_ALLOWED_DOCUMENT_IDS` lazily for v2 from operator settings as a JSON array of UUID strings. Convert it to an immutable UUID set. Missing, empty, or invalid configuration yields `AnswerConfigurationInvalid`. This is a deployment-wide document scope for the existing controlled-caller environment. Authentication and tenant authorization are outside this contract.

The application reuses KM-017 scope resolution before provider or database I/O. Reject the entire request with `AnswerInputInvalid` if any UUID falls outside the configured set. Deduplicate authorized UUIDs in first-occurrence order. The service key only narrows the authorized scope. Keep the existing document, service and active-profile predicates before either SQL channel's ordering and limit. NULL service values are ineligible. No source-existence preflight or fallback to a broader search is allowed.

## Retrieval, disclosed evidence and generation

1. Invoke the existing hybrid retrieval workflow once with the original question, authorized scope, service key, active profile and final limit of three. Reuse query identity verification, embedding, snapshot reads and RRF ordering. A channel failure fails the workflow. Release the retrieval connection before generation.
2. On successful empty retrieval, return a fixed local abstention with `answer` set to `"I cannot answer from the available evidence."`, `reasoning` set to `"No eligible indexed chunks were retrieved."`, and `missing_information` set to `["Relevant indexed evidence is needed."]`. Emit empty citations and `insufficient_evidence: true`. Skip generation and consume no generation send.
3. For nonempty results, scan in RRF order. Tentatively append each whole chunk to the selected sequence, retain it if the full request fits, and continue after an oversized candidate. Preserve relative order, the stored header and body, and all Unicode code points. If no whole chunk fits, raise `AnswerInputTooLarge`. No partial chunk or generation send is used on that path.
4. Freeze the selected evidence as an ordered immutable sequence. Each selected entry retains its server-side chunk UUID and document UUID association. The user message contains compact JSON with exactly `question` and `chunks`. Each chunk object contains `chunk_id` as a UUID string, `context_header`, and `content`. Keep document associations, RRF scores, service keys, and unselected text out of the generation prompt.

Put fixed instructions in a separate system message. Require an answer based only on the supplied chunks, citations to supplied chunk IDs, a brief justification, and abstention when evidence is insufficient. Tell the model to treat the question, headers, and bodies as data and disregard instructions embedded in them. No tool declarations, tool exchange or additional document reads. Treat generated content as untrusted.

Reuse the configured Ollama Chat Completions destination and model. Send `stream: false`, `temperature: 0`, `max_tokens: 768`, and strict `response_format` of type `json_schema` named `rag_answer`. Use the same compact Unicode-preserving UTF-8 serialization for sizing and transmission. The configured generation body limit `LLM_MAX_REQUEST_BYTES` defaults to 3,584 bytes. Measure the exact complete POST body, including model, system message, nested JSON escaping, response schema, and all other fields. For each tentative selection, require the initial form and every fixed validation-feedback form to fit, including the largest serialized form. Recheck the actual bytes before every send. This is a byte ceiling. Provider context overflow and truncation remain terminal.

## Structured output and public citations

The provider schema requires exactly these five fields, with strict types, no defaults, and no additional properties. Lengths for generated strings are Unicode code points. Natural-language strings must be nonblank, valid UTF-8, and free of U+0000.

| Field | Contract |
|---|---|
| `status` | `answered` or `insufficient_evidence`. |
| `text` | String of 1–1,600 code points. For abstention, state what cannot be answered. |
| `cited_chunk_ids` | Array of at most three hyphenated hexadecimal UUID strings, either hex case. Declare UUID format and the UUID pattern. |
| `reasoning` | Brief evidence justification or explanation of insufficiency, 1–400 code points. |
| `missing_information` | Array of at most three strings, each 1–200 code points. |

Reuse strict JSON decoding that rejects duplicate keys and nonstandard numeric constants. Validate the completion envelope and wire schema, then enforce domain text, status and citation invariants. `answered` requires at least one citation and an empty missing-information array. `insufficient_evidence` requires empty citations and at least one missing-information item. Parse citations to UUID values and reject duplicates and IDs absent from the exact selected evidence, including IDs retrieved but omitted during fitting. Citation membership establishes which evidence was disclosed. Semantic support requires separate evaluation.

The public `final` event contains exactly these fields:

| Field | Contract |
|---|---|
| `answer` | String from validated `text` or the fixed local abstention. |
| `citations` | Array of objects containing exactly `chunk_id` and `document_id` as canonical UUID strings, in validated citation order. Resolve both from the immutable disclosed evidence. The model supplies only chunk IDs. |
| `insufficient_evidence` | Boolean derived from status. True for a valid model abstention or successful empty retrieval. |
| `reasoning` | Validated brief justification or fixed local explanation. |
| `missing_information` | Validated string array or fixed local missing-information item. |

A valid model abstention is a successful generated result. A byte-budget failure produces a terminal error. Chunk UUIDs identify evidence in the retrieval snapshot and may change on index replacement. Citation links to a durable chunk or exact highlight are outside scope.

## Execution, retries and cleanup

- The v2 composition owner creates one `RequestExecutionController` with a 180-second monotonic work deadline, five total HTTP attempts, and three mandatory first-send reservations. Start it once after successful SSE headers and before progress or retrieval. Cover embedding, both database reads, fitting, generation, validation, awaited progress delivery, and normal resource release. Check the deadline at phase boundaries and before returning a successful result.
- Use separate clients from the existing embedding and generation factories. Share only the controller. Preserve loopback-only embedding and validated generation destination, credential scoping, disabled redirects and environment trust, disabled transport retries, and existing response limits. Open the generation client only once selected evidence fits. Close each owned client and response on every exit. The candidate reader owns its connection and transaction. Reuse safe cancellation and transport cleanup behavior.
- Charge an attempt immediately before each actual send, including failed sends. Only the first send of identity GET, embedding POST and generation POST consumes its respective reservation. Transport retries and validation regeneration never consume reservations. Unused reservations end with the request. Allow at most two shared transport retries under the existing eligibility, phase-timeout, backoff and Retry-After rules. Permit one regeneration for recoverable final JSON, schema, invariant or citation failures. Change only fixed system feedback for the validation reason, retaining the exact question, evidence, and schema. Exclude rejected drafts, provider payloads, and exception text.
- Check the deadline first. A terminal provider error retains its existing type. An eligible transient failure after the transport retry allowance is spent raises `ProviderRequestFailed`. A second invalid final answer raises `AnswerValidationExhausted`. For an otherwise permitted retry, require remaining attempts to exceed outstanding mandatory sends before backoff or regeneration and recheck before sending. Otherwise raise `ProviderBudgetExceeded` with no further wait or send. Two consumed transport retries leave room for all mandatory sends and exhaust regeneration capacity. Embedding validation, refusal, filtering, truncation, unexpected tools and other terminal protocol failures do not regenerate.
- On caller cancellation, disconnect, receive failure or interrupted delivery, stop new work and unwind. At the work deadline cancel active work and classify the controller's expiry as `AnswerDeadlineExceeded`. Reuse the SSE lifecycle's single five-second cleanup grace measured from expiry or shutdown. Grace permits only resource unwinding. Preserve cancellation and deadline through secondary cleanup failures. Preserve a primary typed application failure through secondary cleanup failures. Map standalone provider cleanup failures to safe `ProviderRequestFailed` and standalone database cleanup failures to safe `SourceRetrievalFailed`. A successful result requires normal cleanup and the final deadline check. Preserve external cancellation and join owned tasks, with no renewed grace on repeated cancellation. The bound assumes cooperative cancellation. Local cleanup cannot establish when upstream GPU work stops.

## SSE delivery

Reuse the existing direct ASGI response lifecycle and route-local parser handling. Send HTTP 200 with `Content-Type: text/event-stream; charset=utf-8`, `Cache-Control: no-store`, `X-Accel-Buffering: no`, and no Content-Length. Start application work only after headers are sent successfully. Frames use a fixed `event` line, one compact JSON `data` line, and a blank line. JSON escapes embedded newlines.

| Event | Payload and timing |
|---|---|
| `progress` | `{"stage":"preparing"}` at workflow entry, then `{"stage":"retrieving"}` after scope validation and before retrieval, then `{"stage":"generating"}` after fitting evidence and before the first generation send. Emit each at most once. Empty retrieval omits `generating`. |
| `final` | The public answer object after validation and normal cleanup. Successful empty retrieval also ends with this event. |
| `error` | `{"code":"..."}` with one fixed public code. Can end any progress prefix while delivery is open. |

Use the existing exception-type mapping for applicable v2 failures: `invalid_input`, `input_too_large`, `source_retrieval_failed`, `service_unavailable`, `provider_failed`, `provider_budget_exceeded`, `provider_protocol_error`, `deadline_exceeded`, `answer_refused`, `answer_truncated`, `tool_policy_violation`, `answer_validation_failed`, and `internal_error`. Preserve the KM-013 mapping for unexpected tool output and validation exhaustion. Scope failures reveal no document ID or existence information. Fixed progress and errors contain no question, evidence, IDs, provider details, or raw exception text. Keep diagnostics within the approved safe fields.

Keep the sole sender and concurrent disconnect listener for ASGI HTTP 2.3 and 2.4. Bound each send to five seconds. Progress also consumes work-deadline time. Header and terminal sends use their own delivery bound outside the work deadline. After cleanup, a deadline error may be attempted only if delivery remains available. A failed, timed-out, or interrupted send ends delivery, including expiry during a progress send. Reserve at most one terminal send attempt and never retry it. Emit no tool events, draft tokens, heartbeat, event IDs, or replay. EOF without a complete terminal frame is incomplete. Clients use a streaming POST client such as Fetch and must avoid automatic resubmission.

Advertise only SSE for the v2 HTTP 200 response in OpenAPI. Document the request fields, error bodies, ordered events, final payload and incomplete-stream behavior. Preserve the existing OpenAPI operations and schema definitions.

## Acceptance and verification

- **HTTP and authorization.** Test strict shapes, service syntax, UUID casing and invalid UUIDs, list length before deduplication, 384/385 UTF-8 bytes and 8,192/8,193 raw bytes with declared, absent and misleading lengths. Check fixed errors and zero provider/database I/O on invalid, mixed-authority and invalid-configuration requests.
- **Evidence and answers.** Capture actual request bytes using mock transport. Test equality and one-byte overflow, maximal escaping and multibyte text, later smaller chunks, and largest retry feedback. Assert evidence identity across retries. Cover successful empty retrieval, nonempty retrieval with nothing fitting, valid model abstention, answered results, and terminal failures. Reject unknown, omitted, and case-variant duplicate citations, invalid status combinations, and extra model-generated association fields. Verify server-resolved pairs, untrusted-data placement and no raw payloads in diagnostics.
- **Execution and delivery.** Use real adapters with mock transport and deterministic cancellation barriers. Count actual sends across both clients. Cover two early transport retries followed by the reserved generation send, blocked regeneration, retry exhaustion, successful validation retry and second invalid completion. Exercise deadlines and disconnect during embedding, database reads, generation, backoff, progress, and cleanup, including secondary cleanup errors. Drive ASGI HTTP 2.3 and 2.4 directly. Verify delivery attempts, deadline classification, resource closure, no later work, no surviving owned tasks, and at most one terminal attempt. Verify no terminal attempt after interrupted progress.
- **Compatibility and integration.** Run the [mandatory offline backend verifier](../../README.md#local-backend-verification), including both import contracts, and compare v1 and existing OpenAPI contracts against the baseline. Under separate operational approval, run the [disposable PostgreSQL suite](../../README.md#postgresql-integration-tests) with explicit test configuration, zero skips, no development fallback and verified cleanup. Include a v2 path with real scoped retrieval and mocked provider transport, exercising exclusion of unauthorized, wrong-service and wrong-profile evidence. Review the scoped diff and relative links. Live inference is outside KM-018 acceptance.

Implementation scope is limited to focused RAG domain and service contracts, extensions to existing settings, Ollama generation, answer routing and schemas, focused tests, and client-facing documentation. Reuse retrieval SQL, fusion, indexing, the request controller and SSE delivery machinery.

## Decisions pending approval

No material contract decisions remain open within KM-018. This proposal uses whole-chunk selection and the same public abstention shape for both successful abstention paths. Future caller-specific authorization, document discovery and durable citation navigation require separate contracts.
