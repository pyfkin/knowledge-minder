# KM-011 — LLM Adapter, Reliability and Structured Outputs

## Objective and approval

Deliver the first provider-backed implementation of the grounded-answer port for questions over application-selected document excerpts. The baseline is `feature/llm-api-integration` at `ca01761`. Follow the [product specification](../product-spec.md), [ADR 0001](../../docs/adr/0001-architecture-and-ai-boundary.md), [threat model](../../docs/security/threat-model.md) and [KM-009 verification requirements](04-verification-and-engineering-constraints.md).

The owner approved the refined HW5 direction and authorized creation of this Stage 2 specification. The interfaces, policies and file scope below are proposed for specification approval. Implementation and the Dependency Approval Gate each require explicit owner approval.

KM-010 capability verification used Ollama `0.34.2`. The owner intentionally updated Ollama during KM-011 development and approved `0.40.22` as the current verification target. These versions identify verification environments. The application does not pin the Ollama runtime version.

The approved target uses model tag `qwen3:4b-instruct`, model ID prefix `0edcdef34593`, and OpenAI-compatible Chat Completions at the default base URL `http://127.0.0.1:11434/v1`. The client sends the model tag. The model ID identifies the tested model and belongs in verification evidence. Provider requests are non-streaming. KM-013 exposes client-facing SSE progress and a final answer only after complete validation.

The supplied KM-010 manual probes reported five-field Structured Outputs, tool calling with a valid call ID and arguments, a structured answer after submitting a tool result, insufficient evidence, token usage, `max_tokens` enforcement, `finish_reason=length`, and upstream SSE support. They reported a 4,096-token runtime context and 100% GPU inference. Single observations were 66,681 ms initially, 1,088 ms on repetition, 1,660 ms for tool calling, 6,901 ms for final Structured Output and 6,472 ms for insufficient evidence. These observations inform the defaults and establish capabilities for the tested target. Production latency, reliability and concurrency remain unmeasured.

## Domain and composition

Keep the domain standard-library-only. Retain the immutable `DocumentExcerpt(document_id: UUID, text: str)`. Introduce frozen dataclasses with immutable collections and revise the port as follows. The interfaces show the contract, with imports omitted.

```python
@dataclass(frozen=True)
class GroundedAnswerContext:
    question: str
    excerpts: tuple[DocumentExcerpt, ...]


@dataclass(frozen=True)
class GroundedAnswerCandidate:
    status: Literal["answered", "insufficient_evidence"]
    text: str
    cited_document_ids: tuple[UUID, ...]
    reasoning: str
    missing_information: tuple[str, ...]


class GroundedAnswerGenerator(Protocol):
    async def generate(
        self, *, context: GroundedAnswerContext
    ) -> GroundedAnswerCandidate: ...


def validate_grounded_answer(
    candidate: GroundedAnswerCandidate, *, context: GroundedAnswerContext
) -> None: ...
```

The caller supplies the exact excerpts retained in the final request. The adapter returns a candidate after strict wire validation and domain validation. The domain validator raises a typed validation error carrying a fixed reason code. Update the deterministic fake to record each immutable context and return the configured candidate. Use a valid candidate in the structural typing test and exercise the validator independently.

Use one HTTP client and one `RequestExecutionController` per answer workflow. The application composition boundary owns the client lifetime, creates the controller, and injects both into the concrete adapter. The domain port accepts only context. KM-011 verifies the same composition through an offline test caller with mock transport.

```python
async with make_llm_http_client(settings) as client:
    execution = RequestExecutionController(policy, max_attempts=4)
    generator: GroundedAnswerGenerator = OllamaGroundedAnswerGenerator(
        settings=settings, client=client, execution=execution
    )
    answer = await execution.run(
        lambda: generator.generate(context=context)
    )
```

`run` starts the active deadline once. The request sender requires an active controller before reserving an attempt. In KM-012 the application injects the **same controller and HTTP client** into both adapters. Source retrieval runs inside the deadline. The controller starts with four attempts. Once the application has at least one eligible additional source and selects the planning path, it raises the total cap to five exactly once, before the first planner send. This does not reset elapsed time or either retry allowance. Requested IDs that yield no eligible source cannot increase the cap.

The future `GroundedSourcePlanner.select_source(context=...)` takes the question, initial excerpts and bounded permitted UUID/title offers. It returns either no call or one untrusted proposal with a call ID, name and argument JSON. The application owns the proposal, tool outcome and final evidence set. KM-012 extends final context with an optional typed tool exchange. KM-011 needs only final generation and a controller that can be tested independently with a four- or five-attempt limit.

For KM-011, validate and serialize the context, submit the constrained request, check completion status, validate the wire result and enforce the domain invariants. A recoverable validation failure may regenerate once using the same evidence. The controller applies the same deadline, attempt accounting and transport policy on both generations.

## Configuration, wire protocol and security

Load `LLMSettings` lazily at the AI composition boundary using the same Pydantic Settings convention as `DatabaseSettings` in `app.core.config`. Set `env_prefix="LLM_"`, `env_file=Path(__file__).resolve().parents[3] / ".env"`, `env_file_encoding="utf-8"`, `extra="ignore"` and `hide_input_in_errors=True`. Process environment values take precedence over the shared repository-root dotenv file, followed by field defaults. Unrelated dotenv entries are ignored. Document the settings with safe placeholders in `.env.example`. Keep the API key as `SecretStr` and settings-source debugging disabled. Importing the application, starting it, serving `/health` and using the document API must never instantiate `LLMSettings` or contact the provider.

| Environment variable | Proposed contract |
| --- | --- |
| `LLM_BASE_URL` | Defaults to `http://127.0.0.1:11434/v1`. Accept an absolute operator-controlled HTTPS URL or HTTP with a loopback IP literal. Reject user info, query, fragment and malformed URLs. Normalize the trailing slash and append the fixed path `/chat/completions`, preserving `/v1`. |
| `LLM_API_KEY` | Optional `SecretStr`. Unset or empty means no `Authorization` header. Otherwise use a bearer header and reject whitespace or control characters in the key. Local Ollama requires no real key. |
| `LLM_MODEL` | Defaults to `qwen3:4b-instruct`. Validate a 1–128 character identifier using ASCII letters, digits and `._:/-` with an initial alphanumeric character. |
| `LLM_TIMEOUT_SECONDS` | Overall workflow deadline in seconds. Integer from 1 to 300, default 180. Transport timeouts use the policy constants below. |
| `LLM_MAX_REQUEST_BYTES` | Optional request tuning. Integer from 2,048 to 4,096, default 3,584. See the context policy below. |

Keep remaining limits as named defaults in one immutable adapter policy. Use an HTTPX2 async client with `trust_env=False`, `follow_redirects=False`, and `AsyncHTTPTransport(retries=0, trust_env=False)`. Requests and model output cannot select a destination. Use the existing controlled loopback/synthetic-data deployment boundary. Sending selected data to an external provider requires separate authorization. Keep settings-source debugging disabled. In the operating logging configuration, set effective HTTPX2 and HTTPCore2 logger levels to WARNING or higher. HTTPX2 logs the URL and provider reason phrase at INFO. Do not toggle process-wide logging around individual requests. See the [security baseline](03-security-baseline-and-guardrails.md).

Send a JSON POST with the configured `model`, `messages`, `stream: false`, `temperature: 0`, `max_tokens: 768` and `response_format: {"type":"json_schema","json_schema":{"name":"grounded_answer","strict":true,"schema":...}}`. Replace the ellipsis with the schema generated from the adapter wire model. Put trusted instructions in a system message and serialize the untrusted question and UUID-tagged excerpts as data in a user message. Instruct the model to answer only from the excerpts and report missing evidence when necessary. Use one completion and require one choice in the response. Final requests omit `tools` and `tool_choice`. The owner confirmed that the successful KM-010 probes used numeric `temperature: 0` and Boolean `response_format.json_schema.strict: true`. Apply strict local schema validation and domain invariants on every result. The post-implementation KM-011 smoke test checks the actual generated schema on the approved target. Explicit `tool_choice="none"` is unverified and is outside the proposed request shape.

Request `Accept-Encoding: identity` and reject unexpected content encodings. For successful responses, use an async response context manager and incrementally read the ordinary HTTP body with a **65,536-byte** cap before JSON decoding. Reject a declared length over the limit or an actual overflow before appending beyond the cap. A missing or understated length cannot bypass the actual byte count. Status-based failure handling uses headers and need not consume a rejected response body. Exit the response scope before sleeping or issuing another request. The composition boundary closes the client on success, failure and cancellation.

Translate expected settings, transport, protocol and validation failures into safe typed outcomes. Prevent access to raw exception content through public messages or chained diagnostic output. Propagate external cancellation. Log only the configured validated model ID, fixed phase and outcome codes, elapsed time, numeric status where applicable, attempt counts and numeric prompt/completion/total usage when provided. Sum each available nonnegative integer usage field across completed envelopes, including rejected drafts; report how many attempts contributed and use “unavailable” when none did. Zero is itself a reported value. Exclude credentials, URLs, prompts, questions, excerpts, tool payloads, raw provider bodies and validation payloads. Scope library logging so an HTTP failure cannot bypass these rules through library debug output. The accepted [R-04 limitation](04-verification-and-engineering-constraints.md#accepted-sca-limitation) remains unresolved.

## Reliability and budget

| Control | Default and behavior |
| --- | --- |
| Connect / read / write / pool timeout | **3 / 90 / 5 / 2 seconds**. Read timeout bounds inactivity while reading, including waiting for the initial response data. Its 90 seconds give headroom above the observed initial latency. |
| Overall deadline | **180 seconds** using the event loop monotonic clock. Enclose the operation in `asyncio.timeout_at` or equivalent active cancellation so pending HTTP I/O, source work added in KM-012 and backoff cannot wait beyond the workflow deadline. Apply the remaining time as a cap on phase timeouts and waits. Check the deadline before returning a validated result. |
| Attempt budgets | At most **4** actual attempts for KM-011 or a completed workflow without planning, and **5** with planning. Reserve one attempt immediately before each HTTP attempt. One validation retry is available for final generation. Two transport retries are available across the whole workflow, including validation retry and source planning. |
| Model output | Final generation and its validation retry use `max_tokens=768`. Future planning uses `max_tokens=128`. |

Retry a connect timeout or an explicitly identified connection refusal, and HTTP **429, 500, 502, 503 or 504**. Include 500 for transient provider generation failures within the same global limit. A repeated POST may consume model resources even though the operation is read-only. Other connection errors, including certificate and protocol failures, and pool/read/write timeouts are terminal. HTTP 400, 401 and 403 fail immediately, as do all other unlisted statuses. Treat redirects as terminal. Low-level retries stay disabled.

Back off **0.5 seconds** for the first shared transport retry and **1 second** for the second. For 429, parse `Retry-After` as nonnegative delta seconds or an HTTP date using UTC time. Use the longer of the backoff and the indicated delay. A past date contributes zero, and missing or malformed values use the normal backoff. An indicated delay over five seconds ends with a rate-limit failure. For all retry classes, check the attempt and retry budgets before sleeping. If the delay consumes the remaining deadline, return a deadline failure without another attempt. The active deadline can interrupt a pending wait or HTTP operation.

An eligible transient failure after the shared retry allowance is consumed ends with `ProviderRequestFailed` and a fixed exhaustion reason. A send prevented by the total-attempt cap raises `ProviderBudgetExceeded`. A deadline expiration raises `AnswerDeadlineExceeded`, including when the overall deadline interrupts an otherwise valid read. Translate the controller's own expiry separately from caller cancellation and independent HTTP read timeout. Use context-manager cleanup and propagate caller cancellation without retry. Cancelling local HTTP I/O closes the local response and connection resources. Immediate cessation of Ollama GPU work is unverified.

## Output validation and failure policy

Require exactly these five fields. Use strict Pydantic validation with extra fields forbidden, no coercion of strings or arrays, and no defaults. Decode UTF-8 JSON with duplicate object keys and nonstandard numeric constants rejected. On the wire declare citations as JSON strings with UUID format and a hyphenated hexadecimal UUID pattern. Accept either letter case and convert validated strings to standard-library `UUID` values before domain validation. This avoids applying strict Python-mode UUID-instance checks to JSON strings. Compare UUID values so casing cannot bypass duplicate detection. Lengths below are Unicode code points. Apply existing nonblank, valid UTF-8 and no-U+0000 domain rules to generated natural-language text and to question/excerpts before sending. Preserve accepted text.

| Field | Constraints and meaning |
| --- | --- |
| `status` | Required literal `answered` or `insufficient_evidence`. |
| `text` | Nonblank, at most 1,600 characters. For `answered`, the grounded answer. For `insufficient_evidence`, a plain statement of what cannot be answered from the available sources. |
| `cited_document_ids` | Array of at most three UUIDs. Domain validation requires uniqueness and membership in the exact set of supplied excerpt IDs. |
| `reasoning` | Nonblank, at most 400 characters. Explain briefly how the cited evidence supports the answer or why the available evidence is insufficient. This field carries a user-facing justification. Private chain-of-thought is outside the contract. |
| `missing_information` | Array of at most three nonblank strings, at most 200 characters each. Describe the missing evidence needed to answer the question. |

`answered` requires one or more citations and empty `missing_information`. `insufficient_evidence` requires one or more missing-information items and empty citations. Reject duplicate citations and citations to IDs whose excerpts were unavailable to the model. Pydantic checks the wire shape and field constraints. The domain validates cross-field and source-membership rules. Neither proves semantic support for individual claims, which belongs to evaluation with representative examples.

Check the provider envelope and completion status before treating content as final. Require a JSON object with exactly one choice, an assistant message and a recognized completion status. Permit unrelated provider metadata. Usage is optional and its absence or unusable values leave the corresponding metrics unavailable. For a normal completion, require string content before parsing the structured result.

| Outcome | Behavior |
| --- | --- |
| Explicit refusal or `content_filter` | Raise `AnswerRefused`. A nonempty string in `message.refusal` is an explicit refusal. |
| `finish_reason=length` | Raise `AnswerTruncated` even if the partial draft parses. |
| Unexpected tool call or tool-call finish status during final generation | Raise `ToolPolicyViolation`. |
| Missing or malformed envelope, unsupported finish reason, non-string content on a normal stop, or oversized response | Raise `ProviderProtocolError` with a fixed reason. |
| Normal `stop` with invalid JSON, schema error or domain violation | Regenerate once with a fixed corrective instruction for the category. |
| Validation fails again | Raise `AnswerValidationExhausted` with the last fixed reason code. |
| Valid result | Return the domain candidate for either status. |

Treat refusal, filtering, truncation and protocol errors as terminal. Use provider-independent typed failures under `GroundedAnswerError`, including `AnswerInputInvalid`, `AnswerInputTooLarge`, `ProviderRequestFailed`, `ProviderBudgetExceeded` and `AnswerDeadlineExceeded`. A validation retry is a fresh final request with the original instructions, exact same question and excerpts, and the same future tool exchange. Append only one predefined short instruction selected by `invalid_json`, `invalid_schema`, `invalid_invariants` or `invalid_citations`. These instructions ask for a complete schema-conforming JSON object, the applicable status rules or citations confined to supplied excerpts. Exclude the rejected draft, raw provider payloads and exception text. The retry consumes the same deadline and attempt budget.

## Context envelope

Replace the previous 3,072-byte ceiling with a **3,584-byte default for the exact UTF-8 JSON request body**, measured after compact serialization with Unicode preserved. Use that same byte sequence for the outbound body. The cap counts instructions, messages, the response schema and all syntax/escaping. Future planning and final calls must count tool declarations, tool-call history and tool results whenever present. Reserve room for the largest fixed validation feedback by checking the largest final retry form before the initial final call. Validate the actual serialized body before every send.

As initial source-data limits, accept a question up to **384 UTF-8 bytes**, at most **three** excerpts of up to **1,024 UTF-8 bytes each**, and up to **1,536 UTF-8 bytes of excerpt text in total**. Use these named policy limits and the configurable full body cap together. The adapter rejects invalid input or oversized input locally with the appropriate typed failure, without consuming an HTTP attempt or silently truncating evidence. KM-012 is responsible for deliberately selecting bounded excerpts and fitting eventual tool results inside the final budget. The body cap takes precedence when escaping, schema size or tool history reduces the available space.

These are resource-safety limits and initial operational settings. They keep untrusted text bounded while allowing fixed instructions and schema overhead. The 4,096-token observed context leaves a nominal input allowance of 3,328 tokens with 768 reserved for final output and 3,968 with 128 reserved for planning. Request bytes do not measure those tokens. Rendering by Ollama, model template overhead, multilingual text and JSON or tool handling affect the actual model input. A tokenizer dependency requires evidence and separate approval.

KM-014 integrated live verification must exercise the actual request shape at ordinary and near-limit sizes for ASCII and multilingual text, including escaped characters, worst allowed tool history and validation feedback. Record model/server identity, active context, available prompt/completion counts and finish reasons. Place unique synthetic evidence markers near both ends of the supplied evidence and use questions that require both markers. Compare with short and near-limit controls and check that usage changes and returned evidence are consistent with both ends reaching the model. Investigate clipped or plateaued prompt counts and dropped markers with provider-side evidence where available, since a model may miss evidence even when the prompt fits. Treat the observed supported envelope and any silent truncation risk as unresolved until that verification is complete. If the evidence shows truncation, reduce the operational limit and repeat the check.

## KM-012 integration boundary

Skip source planning entirely when no additional sources are available. With eligible sources, advertise one read-only tool for a permitted additional excerpt. The application validates the call before reading or disclosing data, tracks the evidence shown to the model and conclusively ends tool execution before asking for the structured answer.

| Planning result | Required behavior in KM-012 |
| --- | --- |
| No call | Discard planning prose and generate from initial excerpts. |
| One valid allowed call | Execute once. Include the original assistant call and the result correlated by its call ID. Add only the bounded excerpt actually disclosed to the citation set. |
| Unknown tool, invalid arguments or source outside the request allowlist | Execute nothing. Use a bounded structured `unknown_tool`, `invalid_arguments` or `source_not_allowed` result for that call ID and continue with existing evidence. |
| Multiple calls | Raise `ToolPolicyViolation` before executing any call. |
| Missing or invalid call ID | Raise `ProviderProtocolError` before execution. |
| Repeated calls in final generation or its validation retry | Raise `ToolPolicyViolation`. Final generation advertises no tools and executes none. |
| Validation retry after tool execution | Reuse the same assistant call, correlated tool result and evidence. Run neither source planning nor tool execution again. |

Final continuation uses the tool result sequence established by KM-010 and the constrained final-request shape above. Confirm the integrated request against the approved target in KM-014. Keep provider-specific message dictionaries in the adapters. Application authorization and a per-request allowlist limit model access. The current service has no authentication or tenant isolation.

## Dependency Approval Gate

Propose moving `httpx2==2.16.2` from `[dependency-groups].dev` to `[project].dependencies` in [pyproject.toml](../../backend/pyproject.toml), keeping the exact version and selecting no extras. Normal dev installation still includes it for TestClient and MockTransport. The [lockfile](../../backend/uv.lock) should gain the root runtime edge and the exact pin in root `requires-dist`, and lose its root dev edge and matching `requires-dev` entry. Preserve package versions, package sources, artifact URLs/hashes and existing package dependency edges. Introduce no SDK, retry library or tokenizer.

The locally inspected lock identifies PyPI and hashed artifacts on `files.pythonhosted.org`. Installed metadata for HTTPX2 lists `https://github.com/pydantic/httpx2` as source, declares BSD-3-Clause and includes a bundled license. It declares Python `>=3.11` with a Python 3.14 classifier and a `py3-none-any` wheel. Local source inspection confirms the async client, fine-grained timeouts and MockTransport. This gives declared compatibility with the CPython 3.14.10 target and provenance from local records. Upstream authenticity, installed-file integrity against published artifacts, advisory status, complete transitive license compliance, and a production-only installation have not been independently established.

The owner's preliminary impact list contained four distributions. For Windows and Linux CPython 3.14.10, the current lock predicts **three additions to the production closure**: `httpx2==2.16.2`, `httpcore2==2.16.2` and `truststore==0.10.5`. The fourth, `idna==3.20`, is already reachable through the root runtime edge to FastAPI, then AnyIO, then idna. Verify all four pins at the gate and expect idna in both baseline and candidate exports. The baseline also reaches `anyio==4.16.0`, `h11==0.16.0` and `typing-extensions==4.16.0`. The Emscripten-only `httpx2-jsfetch` marker does not apply to either target. These findings come from static lock traversal. The resolver diff and production install require separate verification.

After separate dependency approval, use the existing uv 0.13.10 and run from the repository root. Proposed commands use local caches and prevent Python downloads.

```powershell
uv --version
uv export --directory backend --locked --no-dev --no-emit-project --format requirements-txt --offline --no-python-downloads
# After capturing the baseline and applying the separately approved manifest edit:
uv lock --directory backend --offline --no-python-downloads
uv lock --directory backend --check --offline --no-python-downloads
uv export --directory backend --locked --no-dev --no-emit-project --format requirements-txt --offline --no-python-downloads
```

Capture the production export for the baseline before changing the manifest and compare it with the post-change export by marker-selected name and version. Inspect the complete lock diff. Reject version, registry, artifact, extras, marker or transitive graph changes beyond the specified root metadata promotion and any mechanical lock bookkeeping that does not alter resolution. Stop on cache misses, unexpected diff or failed locked validation. External access, dependency installation or clean production synchronization require separate authorization under the applicable scope. Report any clean-runtime check or advisory/license review separately. Do not treat the export as proof that the production environment installs successfully.

## Proposed implementation scope and verification

| Files | Scope |
| --- | --- |
| `backend/app/domain/grounded_answers.py` | Revised port, data classes, domain invariants and typed failures. |
| `backend/app/core/config.py` | Isolated LLM settings. |
| `backend/app/adapters/__init__.py`, `backend/app/adapters/ollama.py`, `backend/app/adapters/request_execution.py` | Async HTTP adapter, wire schemas, bounded response handling, execution controller and diagnostics. |
| `backend/tests/test_grounded_answers.py`, `backend/tests/test_llm_config.py`, `backend/tests/test_ollama_adapter.py`, `backend/tests/test_request_execution.py`, `backend/tests/test_app.py` | Deterministic contract, transport, deadline and existing API isolation regressions. |
| `backend/pyproject.toml`, `backend/uv.lock` | Runtime dependency promotion, subject to separate approval. The existing `domain-isolation` contract already forbids `httpx2` and sibling application imports. Extend the existing `persistence-independence` forbidden list with `app.adapters` and `httpx2` to enforce the provider boundary there as well. This static check affects only the manifest. |
| `.env.example`, `README.md`, `docs/adr/0001-architecture-and-ai-boundary.md`, `docs/architecture/overview.md`, `docs/security/threat-model.md` | Configuration examples, verified behavior, domain boundary amendment, provider trust boundary and remaining limitations. |

The isolated KM-011 adapter uses synthetic excerpt fixtures. Source planning, tool registry and execution, document retrieval changes and full application orchestration belong to KM-012. Answer routes, SSE and disconnect handling belong to KM-013. CI and integrated live verification belong to KM-014. Frontend, RAG, embeddings, hybrid search, MCP, autonomous agents and unrelated refactoring are outside this scope.

| Acceptance area | Deterministic evidence |
| --- | --- |
| Domain | The updated fake structurally implements the revised port and receives immutable contexts. Cover both statuses, exact field boundaries, nonblank and valid text, UUID format and normalization, duplicate/source membership and each cross-field invariant. |
| HTTP contract | MockTransport asserts exact URL, method, headers and JSON body, including no-key local mode, controlled bearer header, `stream=false`, numeric `temperature` equal to zero, Boolean `response_format.json_schema.strict` equal to true, output cap, the schema generated from the wire model and absence of final tool options. Cover malformed envelopes, refusal/filtering, truncation including parseable partial output, unexpected tools and unsupported finish reasons. |
| Validation retry | Cover invalid JSON, schema and invariant failures, retry success and exhaustion, fixed feedback, evidence preservation, and exact count of emitted requests. |
| Transport and deadline | Verify each retryable classification including 500, terminal errors including 400/401/403 and ambiguous timeouts, shared retries across requests on the same controller, four- and five-attempt caps, backoff and both Retry-After formats. Use deterministic clock/sleep seams for policy tests and a pending coroutine to prove active deadline cancellation. Verify a read timeout and a deadline expiry produce different outcomes, and cancellation closes the response/client with no further attempts. |
| Resource limits and diagnostics | Test exact and one-byte-over full request and response boundaries, UTF-8 and escaping, reserved feedback, missing or misleading length, bounded stream reads and rejection before attempt reservation for oversized input. Probe logger and error outputs with synthetic markers. Assert numeric usage aggregation, including available zero and missing metrics. |
| Dotenv and isolation | In the runner’s temporary project, create a synthetic root `.env` and instantiate `LLMSettings` through its default path from a different working directory. Verify dotenv values, process-environment precedence, ignored unrelated keys, absent-file defaults and secret masking in representations, errors and logs. For other settings tests use `_env_file=None` or an explicit synthetic fixture path. Verify startup, `/health`, document routes and OpenAPI with a failing LLM settings factory and zero provider calls. Both import contracts pass and domain imports remain standard-library-only. |

Use the following cases to distinguish successful status codes or mocks from evidence for the underlying controls.

- Use MockTransport to count sends. Final-only: HTTP 500, malformed answer content on a normal stop, HTTP 503, valid final answer gives exactly four sends. With a synthetic planning operation on the same controller, prepend one successful planning response to reach five. Replace the last valid answer with another invalid draft to prove validation exhaustion without another send. Neither test requires a planner or tool executor.
- Force the active deadline while a mock response body is awaiting data and, separately, while backoff is pending. Assert the typed deadline error, cleanup and absence of another send. Repeat with external cancellation and assert cancellation reaches the caller. A sequence of timely chunks that exceeds the overall deadline exercises the distinction from read inactivity.
- At default limits, demonstrate that a representative question, excerpt, actual generated schema and largest feedback fit together. Exercise individual question, excerpt, aggregate and serialized limits at the boundary and one byte over. Verify oversized input causes zero sends. Exercise an exact 64 KiB response and overflow across two reads with a misleading header.
- Check factory construction for disabled environment trust, redirects and transport retries. A mock HTTP redirect must cause one send and no follow-up. Capture application and library diagnostics with production logging levels and synthetic markers in URL, key, prompt, response and reason phrase. Check synthetic values are absent from log records and published failures. Verify both a reported zero and a partially observed usage total.
- Exercise both import contracts in the mandatory runner. In a disposable source copy, a domain import of `httpx2` must break `domain-isolation`. A separate persistence import of the provider adapter must break `persistence-independence`. Assert the named violation in each case and rerun clean inputs after restoration.

Use mock HTTP transport, synthetic settings and Python fixtures included by the existing runner. After implementation approval run the mandatory verification from the repository root with the approved backend environment.

```powershell
& .\backend\.venv\Scripts\python.exe -I -S -B .\backend\verify.py
```

```sh
./backend/.venv/bin/python -I -S -B backend/verify.py
```

Preserve runner source selection, interpreter checks, environment minimization, temporary workspace and safe diagnostics. Require database-independent pytest with Hypothesis statistics, Ruff lint and format, mypy and both Import Linter contracts. The Windows path has prior project evidence. Linux remains unverified until run there. Also review documentation links, OpenAPI baseline equality, the scoped diff and the local secret-pattern review. Use the documented [extended verification procedures](../../README.md#extended-verification) for applicable SAST and separately authorized SCA. Dependency commands require Dependency Approval Gate authorization. Integrated PostgreSQL verification belongs with KM-012. SSE/ASGI verification belongs with KM-013. CI and end-to-end live requests require the later scope and appropriate authorization. Report actual results and separately identify skipped and unverified checks.

### Separately authorized KM-011 live smoke test

After implementation and a successful mandatory offline run, obtain separate owner authorization for one adapter invocation against the approved local Ollama server and model. Keep the smoke test outside the verification runner and CI. Use an isolated environment with synthetic settings, dotenv loading disabled for the smoke caller, no API key and one representative synthetic question and excerpt with a known answer and UUID. Invoke the implemented generator through its normal HTTPX2 client, execution controller and generated Pydantic JSON Schema.

Pass when the initial and reserved retry request forms fit the configured byte limit, the live provider accepts the actual schema, and the adapter returns a locally validated `answered` candidate that answers the question and cites the supplied UUID. Record the model identity, request size and limit, actual attempts, elapsed milliseconds, outcome and reported numeric token counts. If usage is unavailable, mark the usage check incomplete. Check the report for absence of questions, excerpts, raw responses and credentials. KM-014 retains near-limit and multilingual context testing, silent-truncation checks and integrated end-to-end verification.
