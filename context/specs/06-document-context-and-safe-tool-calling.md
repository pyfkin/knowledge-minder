# KM-012 - Document Context and Safe Tool Calling

## Status and scope

Stage 2 specification for owner review on `feature/llm-api-integration` at `5c9f6a5`. The owner accepted the design direction and selection limits. Implementation requires specification approval.

Deliver an internal application workflow for answering a question from one primary document and at most one additional excerpt. Preserve existing startup, health and document behavior. HTTP answer routes and SSE belong to KM-013. CI and comprehensive integrated verification belong to KM-014. Frontend, search, embeddings, MCP and autonomous agents are outside this task.

## Inherited contracts

Follow [AGENTS.md](../../AGENTS.md), [ADR 0001](../../docs/adr/0001-architecture-and-ai-boundary.md), the [threat model](../../docs/security/threat-model.md) and the [KM-011 integration boundary](05-llm-adapter-and-structured-outputs.md#km-012-integration-boundary). Preserve both Import Linter contracts, the standard-library-only domain, the existing `GroundedAnswerGenerator.generate(*, context)` contract, five-field answer schema and citation invariants.

Reuse KM-011 [transport and diagnostics](05-llm-adapter-and-structured-outputs.md#configuration-wire-protocol-and-security), [reliability](05-llm-adapter-and-structured-outputs.md#reliability-and-budget), [output validation](05-llm-adapter-and-structured-outputs.md#output-validation-and-failure-policy) and [context envelope](05-llm-adapter-and-structured-outputs.md#context-envelope). Apply the same bounded response handling, cancellation, cleanup and safe phase diagnostics to planning. Keep questions, titles, excerpts, tool payloads, database details and raw exceptions out of diagnostics.

Operation remains restricted to controlled local use with synthetic data. There is no authentication or tenant isolation. The application supplies permitted IDs. Neither document existence nor model output grants access.

## KM-012 contracts and ownership

Add frozen domain records using tuples for collections.

| Contract | Meaning |
| --- | --- |
| `SourceOffer(document_id: UUID, title: str)` | Permitted metadata only |
| `SourcePlanningContext(question, excerpts, offers)` | Question, initial `DocumentExcerpt` tuple and ordered `SourceOffer` tuple |
| `ToolCallProposal(call_id: str, name: str, arguments_json: str)` | Untrusted proposal with the original argument string |
| `ToolError(code)` | One of the four fixed tool error codes below |
| `ToolExchange(proposal, result)` | One proposal paired with a `DocumentExcerpt` or `ToolError` |

Add the async Protocol method `GroundedSourcePlanner.select_source(*, context: SourcePlanningContext) -> ToolCallProposal | None`. Extend `GroundedAnswerContext` with `tool_exchange: ToolExchange | None = None`. Its `excerpts` tuple remains the authoritative evidence for citation validation.

Expose an internal async service `answer_question(*, question: str, primary_document_id: UUID, additional_document_ids: tuple[UUID, ...] = ()) -> GroundedAnswerCandidate`. Compose the workflow at the application boundary and allow deterministic substitution of retrieval functions, planner and generator. Keep authorization, evidence selection and dispatch in services. Keep provider message dictionaries and wire serialization in adapters.

Extract the existing sender, response reader, common envelope checks and size enforcement into shared private Ollama code. Use the same request-scoped client and controller for `OllamaGroundedSourcePlanner` and `OllamaGroundedAnswerGenerator`. Expose narrow sizing checks backed by their actual request builders so the service can select evidence without constructing provider messages.

## Execution and source selection

1. Start one controller at four attempts. Enter `execution.run()` once for all validation, retrieval, planning, tool work and final generation. The 180-second deadline includes database waits. Release database connections before provider calls.
2. Validate the question and UUID inputs. Reject more than five supplied additional IDs **before** deduplication or database access. Remove the primary ID and duplicates, preserving first occurrence.
3. Read the primary excerpt with `select_document_excerpt`. A missing primary ends the workflow with a safe typed `PrimarySourceNotFound` failure before any provider request. Resolve remaining IDs with `select_source_offers`, ignoring missing rows and restoring caller order. Skip the metadata query for an empty list.
4. With zero eligible offers, generate directly from the primary excerpt. Otherwise freeze the planning context, invoke `enable_planning()` and call the planner once. Allow the transition from four to five attempts only once during an active workflow before any attempt. Preserve elapsed time, two shared transport retries and one final-only validation retry.
5. Advertise only `get_source_excerpt` in planning, allow automatic selection and use `max_tokens=128`. Treat titles, question and evidence as untrusted data. Discard planning prose. Resolve at most one proposal as specified below, then close the tool phase.
6. Freeze the final context and invoke the existing generator with `max_tokens=768`. Final generation and its validation retry omit both `tools` and `tool_choice`. Any further call raises `ToolPolicyViolation`. Retry only with the same evidence and exchange plus KM-011 feedback. Never repeat retrieval, planning or dispatch on validation retry.

Use parameterized, read-only PostgreSQL queries. Project only ID and a bounded title prefix for up to five requested offers, or ID and a bounded content prefix for one selected document. Bound the number of characters in SQL by the corresponding byte ceiling, then enforce UTF-8 bytes in the application. Do not fetch full document records, URLs or additional content during offer resolution. Database failures terminate safely and remain distinct from missing rows.

### Exact request budgeting

**First implementation checkpoint:** measure actual compact UTF-8 request bodies with synthetic ordinary fixtures, the real schema and the default 3,584-byte cap. Demonstrate planning with offers, direct generation, successful correlated continuation and an error continuation, including the largest fixed validation feedback for each final shape. Record byte counts and selected excerpt sizes. If ordinary useful evidence cannot fit, report the measurements for owner review before further integration. No limit increase is authorized.

| Input | Operational ceiling |
| --- | ---: |
| Question | 384 UTF-8 bytes |
| Supplied additional IDs / eligible offers | 5 / 5 |
| Each offered title | 128 UTF-8 bytes |
| Primary excerpt | 1,024 UTF-8 bytes |
| Additional excerpt | 512 UTF-8 bytes |
| Total excerpt text | 1,536 UTF-8 bytes |

- Use the longest prefix ending at a complete Unicode code point within each ceiling. Preserve source order and original text. Never truncate the question. Reject invalid or blank required evidence safely.
- Fit the primary prefix against both the direct final request with reserved feedback and, when applicable, the planning body with all bounded offers and the tool declaration. Select the longest nonblank prefix satisfying both checks. Freeze it before planning. Never shorten or replace it after disclosure.
- For a permitted successful read, fit the longest nonblank additional prefix against the remaining text allowance and actual final serialization with the original assistant call, correlated result, schema and largest feedback. Use candidate serializations for sizing before committing the tool result. Check error continuations with their actual history too.
- Count nested JSON escaping and all message syntax. Check the actual serialized bytes sent on every request. If indispensable history or required evidence cannot fit, raise `AnswerInputTooLarge` before the affected send, without consuming an attempt for it. Never clip identifiers, arguments or feedback, drop history, or silently change the cap.

## Tool policy and continuation

Validate the entire planner envelope before dispatch. Multiple calls raise `ToolPolicyViolation` before any execution. A missing, non-string, blank, non-printable or oversized call ID raises `ProviderProtocolError`. Proposed call ID ceiling is 128 UTF-8 bytes. Preserve the exact accepted ID. Reject malformed function envelopes as protocol errors. A string containing malformed argument JSON is a recoverable tool error.

Use a single explicit registry entry for the read-only `get_source_excerpt` handler. Decode argument JSON with duplicate-key and nonstandard-constant rejection. Validate the decoded object using a strict Pydantic model in the tool service with `extra="forbid"`, hidden input in errors and exactly one required strict string field `document_id`. Require a full hyphenated hexadecimal UUID match before UUID conversion, accepting either hex case. Advertise the same argument contract in the planner. Check membership against the exact UUIDs offered in this request before reading any additional content.

| Outcome | Action |
| --- | --- |
| No call | Generate from initial evidence without an exchange |
| Unknown name | Return `unknown_tool` without executing |
| Invalid arguments | Return `invalid_arguments` without executing |
| UUID absent from offers | Return `source_not_allowed` without an existence lookup |
| Offered row disappears on the authorized read | Return `source_unavailable` and continue with initial evidence |
| Authorized row available | Read once, bound the result and add exactly the disclosed excerpt to evidence |

For each correlated continuation, serialize system instructions, user question and primary evidence, the original assistant function call, then a tool message with the matching `tool_call_id`. Preserve the original name and argument JSON verbatim as string values. The result contains only the selected UUID and text or a fixed structured error code. Do not echo rejected arguments in errors. Serialize additional text once, in the tool message. Require the successful result to match the additional evidence exactly. Errors add no evidence. Offered titles and undisclosed IDs cannot support citations.

## Acceptance and verification

- **Offline workflow.** Cover missing primary, empty and nonexistent additional sets, duplicate and primary exclusion, input overflow, deterministic ordering, no-call planning and all table outcomes. Assert actual retrieval counts and captured outbound messages. Verify no additional content before authorization.
- **Tool boundary.** Exercise duplicate keys, malformed JSON, extra or missing fields, coercion attempts, invalid UUIDs, invalid IDs, multiple calls and repeated final calls. Verify zero execution on rejected proposals and exactly one authorized read even after validation retry.
- **Provider composition.** Exercise both real adapters through a mock HTTP transport. Verify exact correlation, successful and error continuations, rejected undisclosed citations, stable retry evidence, guarded four/five-attempt paths, shared retry exhaustion, deadline expiry during retrieval, external cancellation and safe diagnostics.
- **Budget boundaries.** Test exact fit and overflow, multilingual prefixes, escaped content, largest feedback and oversized indispensable history. Assert unchanged primary evidence and no affected send on local rejection.
- **PostgreSQL.** Follow the [isolated procedure](../../README.md#postgresql-integration-tests) with a disposable instance and explicit `KM_TEST_POSTGRES_DSN`. Verify bounded projections on large multilingual rows, metadata-only offers, ordering, missing and disappearing rows and a database-backed workflow with a fake provider. No development fallback.
- **Regression.** Run the unchanged [mandatory backend verification](../../README.md#local-backend-verification), including offline pytest with Hypothesis statistics, Ruff lint and format, mypy and both Import Linter contracts. Check OpenAPI equality, documentation links, scoped diff and applicable [extended checks](../../README.md#extended-verification). Report actual, skipped and incomplete checks separately.

After successful offline verification, obtain separate authorization for **one integrated local smoke test** on Ollama 0.40.22, `qwen3:4b-instruct`, model ID prefix `0edcdef34593`, using OpenAI-compatible Chat Completions. Use synthetic documents with a required fact available only through the offered additional source. Require an actual valid tool proposal, one authorized read, matching assistant/tool IDs and a validated Structured Output containing the fact and citing the additional source. A no-call result does not demonstrate this capability. Record safe identity, size, outcome and usage evidence only. Leave cold-start reliability, comprehensive context-envelope and end-to-end testing to KM-014.

## Exact proposed implementation scope

Paths are relative to the repository root. Only entries marked **new** are additions during implementation.

| Area | Files |
| --- | --- |
| Domain | `backend/app/domain/grounded_answers.py` |
| Provider and execution | `backend/app/adapters/ollama.py`, `backend/app/adapters/request_execution.py` |
| Persistence | `backend/app/database/documents.py` |
| Services | `backend/app/services/grounded_answers.py` **new**, `backend/app/services/source_tools.py` **new** |
| Existing tests | `backend/tests/test_grounded_answers.py`, `backend/tests/test_request_execution.py`, `backend/tests/test_ollama_adapter.py`, `backend/tests/test_documents_postgres.py` |
| New tests | `backend/tests/test_grounded_answer_service.py` **new**, `backend/tests/test_source_tools.py` **new** |
| Documentation | `README.md`, `docs/architecture/overview.md`, `docs/adr/0001-architecture-and-ai-boundary.md` (implementation status only), `docs/security/threat-model.md` |

No dependency, lockfile, migration, configuration, runner, route or existing specification changes.
