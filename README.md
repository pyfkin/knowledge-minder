# Knowledge Minder

Knowledge Minder is an educational Smart Knowledge Base Assistant developed as a capstone project for the Coders / Edge of Tomorrow AI-assisted software development course. The product will help users manage knowledge base documents, get answers grounded in those documents with source citations, and identify potentially outdated or contradictory documentation.

**Course track** — Track 1 — AI-First Web Service / SaaS Backend.

Knowledge base documents can become outdated or contradict one another. When answers lack clear references, users struggle to verify them against the source documents.

## Project status

The FastAPI backend provides a liveness endpoint, PostgreSQL-backed document creation and retrieval, and [grounded answers over HTTP](#streaming-an-answer) with source citations. The repository includes SQL migrations, Docker Compose configuration for local PostgreSQL, and automated backend checks. Documentation analysis remains planned.

## Five-week course roadmap

The roadmap describes planned course milestones. W1–W2 cover the engineering foundation and document management. W3–W5 add AI capabilities and prepare the service for production.

| Week | Planned scope |
| --- | --- |
| W1 | Project foundation, agent configuration, FastAPI, PostgreSQL, SQL migrations, and a basic document API |
| W2 | Document management, Test-First development, property-based and integration testing, API contracts, and architecture and security review |
| W3 | LLM integration, structured outputs, streaming, hybrid RAG, and source citations |
| W4 | Agent workflows, MCP integration, document analysis, and AI evaluations |
| W5 | Production readiness, observability, cost and latency management, fallbacks, guardrails, and portfolio preparation |

## Selected technology stack

| Area | Tools |
| --- | --- |
| Frontend | React, TypeScript, Ant Design, Vite |
| Backend | CPython 3.14.10, uv, FastAPI, Pydantic, Pydantic Settings, Uvicorn |
| Database | PostgreSQL 17, pgvector 1.0.0, Docker Compose, asyncpg, SQL migrations |
| Backend verification | pytest, FastAPI TestClient with httpx2, Ruff, mypy, Import Linter |
| Frontend verification | Vitest, React Testing Library, ESLint, TypeScript compiler |

See the [product specification](context/product-spec.md) for functional requirements, milestone scope, and open technical decisions. The [architecture overview](docs/architecture/overview.md) describes the current backend and planned integrations.

## Backend setup

Install uv 0.13.10 and run the following commands from the repository root.

```sh
uv python install 3.14.10
uv sync --locked --directory backend
```

On Windows, select `backend/.venv/Scripts/python.exe` as the PyCharm project interpreter. Repeat the locked sync after pulling dependency changes. Plain `python` on the system `PATH` may select a different interpreter.

```sh
uv run --locked --directory backend python --version
uv run --locked --directory backend python -m pytest --version
uv run --locked --directory backend python -m ruff --version
uv run --locked --directory backend python -m mypy --version
uv run --locked --directory backend python -m uvicorn --version
```

## Run and verify the backend

From the repository root, start the application.

```sh
uv run --locked --directory backend python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

`GET http://127.0.0.1:8000/health` returns HTTP 200 with `{"status": "ok"}`. Open Swagger UI at `http://127.0.0.1:8000/docs` or retrieve the OpenAPI document at `http://127.0.0.1:8000/openapi.json`. Swagger UI loads its browser assets from a CDN. Stop the server with `Ctrl+C`.

To use the document API, start [local PostgreSQL](#local-postgresql) and [apply the SQL migrations](#apply-sql-migrations).

- Send `POST /api/v1/documents` with a JSON body such as `{"title":"Project notes","content":"Review the release checklist."}`. The server returns HTTP 201 with the persisted document, including its UUID and timestamps.
- Send `GET /api/v1/documents/{id}` with that UUID to retrieve the stored document. The server returns HTTP 404 when the UUID has no matching document.

See the [document API specification](context/specs/01-core-module.md) for field rules and response codes.

`POST /api/v1/documents` accepts a complete request body of up to 1 MiB (1,048,576 bytes), including JSON syntax, escaping, whitespace, and all fields. FastAPI enforces this budget before JSON parsing. If the framework successfully parses the declared `Content-Length` and it exceeds the limit, the request is rejected before the body is read and the response is HTTP `413` with `Content Too Large` as `text/plain; charset=utf-8`. Otherwise, the limiter enforces the limit against the actual received body bytes. If that count exceeds the limit, it returns HTTP `413` with `{"detail":"Content Too Large"}` as `application/json`. Within the limit, an HTTP `422` validation response can include the caller's input. Keep request and response payloads out of client and intermediary diagnostics.

The backend is intended for controlled local use with synthetic data. Document access currently has no authentication or tenant isolation. See the [threat model](docs/security/threat-model.md) for trust boundaries, the settings debug disclosure risk, and remaining controls.

### Local backend verification

Use the existing CPython 3.14.10 backend virtual environment with its development tools installed. Run the command from the repository root. The workflow was verified on Windows with PowerShell. Linux execution remains unverified.

Windows PowerShell

```powershell
& .\backend\.venv\Scripts\python.exe -I -S -B .\backend\verify.py
```

Linux

```sh
make check
```

The runner executes the offline evaluation gate, database-independent pytest with Hypothesis statistics, Ruff lint with the configured security rules, Ruff format check, mypy, and the configured Import Linter contracts. All checks use the same installed backend interpreter. The runner continues after an individual check fails where safe and exits zero only when all checks and temporary cleanup succeed.

The command needs no dependency synchronization, external network access, Docker, development database, or real credentials. It copies selected backend files, the two [golden dataset inputs](evals/datasets/README.md), and the [offline reference](evals/baseline.json) to temporary storage outside the checkout and passes a minimal environment to the tools. Real dotenv files and inherited credentials are excluded from those inputs. OS-level file access and network restrictions require separate controls.

Use the reported step, actual exit code, and available counts or rule and location to investigate failures. The runner omits raw tool output, source snippets, and exception messages. For a preparation or launch failure, check the selected interpreter, installed tools, and access to a writable temporary directory outside the checkout. Obtain approval for any dependency or environment changes under the [Dependency Approval Gate](AGENTS.md#dependency-approval-gate).

#### Offline evaluation

The [KM-028 gate](context/specs/21-offline-regression-gate-and-baseline-comparator.md) runs all 18 Golden cases with synthetic trajectories. It checks per-case invariants and compares complete matched quality cohorts with an absolute tolerance of 0.05. Run a standalone comparison from the repository root.

```powershell
& .\backend\.venv\Scripts\python.exe -E -s -B -X utf8 .\backend\eval_runner.py --compare evals/baseline.json
```

```sh
./backend/.venv/bin/python -E -s -B -X utf8 backend/eval_runner.py --compare evals/baseline.json
```

The gate returns `0` for a complete comparable pass, `1` for a confirmed invariant violation or quality regression, and `2` for incomplete or incompatible measurements without a confirmed violation. A regression line reports the metric, measured and eligible counts, reference, candidate, and signed delta in that order.

#### Live evaluation

The [KM-029 specification](context/specs/22-live-evaluation-and-hw8-delivery.md) defines the one-shot Windows campaign, pinned local Ollama and disposable PostgreSQL requirements, and review and release gates. The [HW8 release record](docs/verification/hw8-release.md) tracks the evidence separately from the offline reference.

After separate campaign approval, use `scripts/run-live-evaluation.ps1` with the reviewed revision and `-ExpectedSourceSha256`, absolute executable and model paths, and an owner-controlled private root outside the checkout. Use `-ReportOnly` for the HW8 Golden report. `-WriteBaseline` and `-Compare` remain available for separately approved live references. The launcher copies the measurement source and frozen inputs into a dotenv-free workspace and checks the expected source manifest hash before startup. Port 11434 must be free for its owned Ollama process. Docker must already be running with the pinned image present in the local `desktop-linux` named-pipe context.

Supply `-DockerConfig` with a dedicated credential-free Docker CLI context fixture. Use the existing locked Python environment and approved Ollama executable, model store and Judge template. The report labels the 4,096-token setting as configured and leaves effective context unmeasured. Standalone qualification evidence and a runtime receipt are not required.

After teardown, the launcher prints `KM029 local_review_ready` if review is needed. Open `<PrivateRoot>\km029-review\request.json` locally. Create `response.pending.json` in that directory with the matching `run_id` and `decisions` array, fill the requested statuses as `confirmed_pass` or `confirmed_fail`, then rename it to `response.json` in the same directory. The handoff closes after 20 minutes locally or five minutes in Actions. The JSON report path is separate from the private root. Residual private workspace files block the next campaign until the owner clears them.

The [manual workflow](.github/workflows/live-evaluation.yml) uses the same launcher in report-only mode with a 70-minute timeout. Its protected environment and dedicated Windows runner require separate approval and configuration. Configure `KM029_PYTHON`, `KM029_OLLAMA`, `KM029_DOCKER`, `KM029_MODELS`, `KM029_PRIVATE`, `KM029_REVIEWER`, `KM029_SOURCE_SHA256` and `KM029_DOCKER_CONFIG` on the protected GitHub Actions environment. The reviewer value is the authorized Windows security identifier. The workflow uploads the sanitized JSON report with seven-day retention. Runner provisioning and dispatch require separate authorization. Workflow configuration is distinct from an observed dispatch and artifact upload.

To propose a replacement, use the same command with `--write-baseline PATH` in place of `--compare evals/baseline.json`, with a fresh path for the proposed reference. Creation refuses an existing path. Review its identity, case outcomes, and metric diff before explicitly replacing the accepted file. The reference's live section is `null`.

### Backend CI

The [backend verification workflow](.github/workflows/backend-verification.yml) configures one GitHub-hosted `ubuntu-24.04` job with a 15-minute timeout. It runs on pull requests targeting `main` and pushes to `main`. Manual dispatch is available once the workflow exists on the default branch. The workflow pins both actions by commit SHA, uses read-only repository contents permissions, disables checkout credential persistence, and disables Actions dependency caching.

Provisioning uses the network to install uv 0.13.10 with an explicit archive checksum, install CPython 3.14.10, and synchronize locked runtime and development dependencies. The job reports the actual uv and verification interpreter versions and checks them against the approved versions. These commands run from the repository root.

```sh
uv python install 3.14.10
uv sync --locked --directory backend
make check
```

The final command runs in a separate verification step and needs no application secrets, PostgreSQL, Ollama, or external services. The hosted runner retains network access. Hosted Linux CI execution is pending.

### Grounded-answer workflow

`POST /api/v1/answers` uses the [grounded-answer workflow](context/specs/06-document-context-and-safe-tool-calling.md).
The backend sends non-streaming OpenAI-compatible Chat Completions requests to
Ollama for planning and final generation. It sends SSE progress and a validated
terminal result to the HTTP client. Application startup, health, and document
operations require no provider configuration.

The historical KM-011 V1 schema compatibility run used Ollama 0.40.22 at `http://127.0.0.1:11434/v1` with
`qwen3:4b-instruct` (KM-010 model ID `0edcdef34593`). The
[environment template](.env.example) lists the optional settings. Process
environment values take precedence over the repository-root dotenv file. For
local answer requests, start PostgreSQL, apply migrations, make the configured
model available on local Ollama, and start the backend on loopback. Local Ollama
uses an empty `LLM_API_KEY` by default. Configure positive request input and rolling input/output token budgets before sending answer requests. Set `TRACE_LOCAL_NO_BILLING=true` when the configured local routes incur USD 0 in external API charges.
Use controlled local deployment and synthetic data. Keep
`PYDANTIC_SETTINGS_DEBUG` disabled and the `httpx2` and `httpcore2` logging
levels at WARNING or higher. External disclosure requires separate authorization.

The non-streaming adapter validates the five-field answer and citations against
the excerpts sent. The workflow has a 180-second default deadline, four attempt
slots (five with planning), two shared transport retries and one final validation retry. The default 3,584-byte
request cap includes the schema and reserves space for validation feedback. The
response cap is 65,536 bytes. These limits measure bytes. Model token usage is
reported when available.

Supply a question (up to 384 UTF-8 bytes), a primary document UUID and up to five
permitted additional UUIDs. The caller must authorize these IDs. When eligible
offers exist, the planner sees ordered IDs and title prefixes (128 bytes each).
It may request one excerpt through `get_source_excerpt`. The service fits the
primary and additional prefixes (up to 1,024 and 512 bytes) to the serialized
requests. A continuation that cannot retain disclosed evidence and history
fails locally.

The [KM-011 specification](context/specs/05-llm-adapter-and-structured-outputs.md) defines the request contract and offline acceptance cases. KM-011 verified live schema compatibility on Ollama 0.40.22 with a synthetic fixture. In the accepted KM-012 internal workflow run, the planner naturally selected the read tool and the validated answer cited the additional source. That run took 13,432 ms and reported two provider requests and 808 total tokens. See [Homework 5 release verification](#homework-5-release-verification) for subsequent live HTTP results. Production-only installation remains unverified.

#### Streaming an answer

Use Fetch or another streaming POST client with `POST /api/v1/answers` and
`Content-Type: application/json`. The controlled caller must already be
authorized for every ID. Create synthetic documents through the document API
and substitute their returned UUIDs for the examples below.

```json
{
  "question": "When does the schedule change?",
  "primary_document_id": "00000000-0000-0000-0000-00000000000a",
  "additional_document_ids": ["00000000-0000-0000-0000-00000000000b"]
}
```

The raw body limit is 8192 bytes. The question must be nonblank UTF-8 without
U+0000. Its 384-byte limit applies after JSON decoding. Use hyphenated UUID
strings in either case. Omit the optional array for no extra sources. The
five-entry limit applies before deduplication. Nulls and extra fields fail
validation. Before streaming, expect 400 for body parser failures, 422 for
JSON syntax or validation errors, 413 for overflow (plain text or JSON),
and 500 for unexpected preparation failures.

HTTP 200 starts a UTF-8 `text/event-stream`. Buffer across chunks until a
blank line completes a frame, then parse its single `data` line as JSON.
Expect `progress` with stage `preparing`, optional `planning` when offers
exist, then `generating`. An authorized read adds `tool_started` and
`tool_completed` (success or unavailable) before generation. Only `final`
delivers a validated result, either `answered` or `insufficient_evidence`.
An `error` with a fixed code can end any prefix, including a missing primary
after HTTP 200. See the [event and error tables](context/specs/07-sse-and-http-api-integration.md#sse-contract).

Each send has a five-second timeout. Progress consumes workflow time.
EOF without a complete terminal event is incomplete. Do not infer success
or resubmit automatically. There are no heartbeats or replay. Offline tests
use direct ASGI calls and mock provider transport. Proxies may buffer SSE or
close idle streams. Disconnect detection cancels local work. Provider GPU
inference cessation requires separate evidence. The endpoint lacks
authentication and tenant isolation. Restrict access to controlled callers and
keep stream payloads out of logs and caches.

### Homework 5 release verification

**Corrected candidate (base `46750d6` plus HW5-01 and HW5-02 corrections).** Implementation-reported [mandatory Windows verification](#local-backend-verification) passed. pytest reported 450 passed and 11 deselected, with 400 passing Hypothesis examples. Ruff lint and format, mypy and both Import Linter contracts passed.

The Full PR Security Review and independent focused re-review are complete. HW5-01 and HW5-02 are resolved, with no new confirmed defects. The independent re-review reported 107 focused pytest cases, 8 lifecycle probes and 28 provider-envelope probes passed. Hosted Linux CI is pending. R-04 remains **UNRESOLVED** under the [accepted SCA limitation](#extended-verification).

**Historical evidence at `2ebab4e`.** All 11 [PostgreSQL integration tests](#postgresql-integration-tests) passed on disposable PostgreSQL 17.12 with zero skips. Live Integration Verification was **ACCEPTED WITH LIMITATIONS** under [KM-014](context/specs/08-ci-and-release-verification.md). PostgreSQL and live checks were not repeated against the corrected candidate.

**Original live campaign (closed, 13/16 inference attempts)** — 5 PASS, 3 FAIL. The campaign used real HTTP requests, Uvicorn, disposable PostgreSQL and local Ollama with synthetic documents.

| Scenario | Result | Observed behavior |
| --- | --- | --- |
| L1 · Cold HTTP tool workflow | PASS | The first planner response took 9.938 s with the model initially nonresident. The planner selected one authorized additional read. The client received incremental SSE progress and tool events, then a validated answer citing both sources after one natural validation retry, 21.182 s after `preparing`. |
| L2–L3 · Short and near-limit ASCII | FAIL (both) | Both exhausted the validation retry. Marker retrieval and citation correctness remain inconclusive. |
| L4–L5 · Short and near-limit multilingual | PASS (both) | Both answers recovered the opening and closing markers in order and cited the correct source. |
| L6 · Near-limit natural planning | FAIL | Both attempts ended before tool execution or additional retrieval. |
| L7 · Constructed continuation | PASS | A synthetic correlated exchange with a 128-byte call ID and the largest validation feedback fit in 3,584 bytes. The live answer recovered both markers and cited both sources. |
| L8 · TCP disconnect | PASS | Disconnect cancelled the in-flight provider request locally. Tasks ended, sockets and database connections closed, and no retry or terminal send followed. Health returned HTTP 200. Provider GPU cancellation remains unverified. |

Ollama reported a 4,096-token active context. Increasing evidence from 115 to 1,024 bytes raised initial prompt usage from 155 to 717 tokens for ASCII and 180 to 751 for multilingual input. No completed response reported `length`. These measurements cover the tested inputs only. Silent truncation remains possible.

**D1 diagnostics (closed, 5/5 inference attempts) — PASS.** D1 reproduced both failure groups. The following classifications apply to D1 responses. The original campaign retained less detail.

- **F-01.** All four L2–L3 drafts, including both retries, violated status consistency (`invalid_invariants`, `status_or_count`). The exact combination of status, citations and missing information remains unknown.
- **F-02.** The L6 planner returned multiple tool calls. The single-call policy rejected them before dispatch (`ToolPolicyViolation`, `multiple_calls`).

The model failed to meet the output contracts in these cases. No implementation defect was established in either enforcement mechanism.

### Homework 6 release verification

The [HW6 release record](docs/verification/hw6-release.md) documents the synthetic corpus, reviewed execution package, live hybrid search with grounded citations, and verification evidence. The single campaign used 27 of 42 authorized provider sends. The mandatory `ZXQ742` example passed. The owner accepted the E1 and E3 model-quality limitations. Hosted CI for the final PR candidate is pending.

### Extended verification

The local command excludes the four procedures below. Report their results separately.

- Run [PostgreSQL integration tests](#postgresql-integration-tests) against a disposable instance with an explicit `KM_TEST_POSTGRES_DSN`.
- Follow the [KM-008 extended SAST procedure](context/specs/03-security-baseline-and-guardrails.md#static-analysis) for an independent Ruff security scan that bypasses configured exclusions and inline suppressions.
- Follow the [KM-008 dependency audit procedure](context/specs/03-security-baseline-and-guardrails.md#dependency-audit) only with separate approval for advisory queries.
- Apply the [KM-009 secret-pattern procedure](context/specs/04-verification-and-engineering-constraints.md#full-pr-secret-pattern-review) to the complete Homework 5 PR range and relevant feature-branch commits, using the base defined in the [KM-014 release security requirements](context/specs/08-ci-and-release-verification.md#release-security-and-documentation). Review path metadata before content and report findings without matched values.
- For Homework 6, apply the same procedure to the complete PR range from `9dfb3ab`, its intermediate commits and the current candidate layers. See the [HW6 release record](docs/verification/hw6-release.md#verification-and-release-status).

On 2026-12-07, the KM-008 audit used `uv 0.13.10` with OSV for Windows x64 and CPython 3.14.10. It reported 40 audited packages against 39 expected for that target, zero reported vulnerabilities, zero reported adverse statuses, and exit 0. The exact audited dependency set and response completeness remain unverified. R-04 remains **UNRESOLVED**, and the verification limitation was explicitly accepted for this educational milestone.

## Local PostgreSQL

On Windows, run Docker Desktop with the `desktop-linux` context. The setup uses Docker Engine 29.9.3 and Docker Compose 5.7.1.

From the repository root, copy [`.env.example`](.env.example) to `.env` on first setup and replace `POSTGRES_PASSWORD` with a local password. The optional `POSTGRES_PORT` defaults to `5432`. Set it to a free port if the default is in use.

With real credentials, keep `PYDANTIC_SETTINGS_DEBUG` disabled and the `pydantic_settings` logger above `DEBUG`. If both settings-source debugging and DEBUG logging are enabled, Pydantic Settings can log credentials before password masking. This operational control depends on the deployment configuration.

```powershell
if (-not (Test-Path -LiteralPath .env)) { Copy-Item .env.example .env }
```

For an existing cluster, first follow the [replacement safeguards](#provision-postgresql-for-retrieval). After configuring `.env`, validate and start the service.

```powershell
docker --context desktop-linux compose --env-file .env config --quiet
docker --context desktop-linux compose --env-file .env up --detach --wait --wait-timeout 60 db
docker --context desktop-linux compose --env-file .env ps db
```

The [Compose service](compose.yaml) publishes PostgreSQL on `127.0.0.1` and stores data in the `postgres-data` named volume. To stop the service and retain its data, run `docker --context desktop-linux compose --env-file .env stop db`. Use the `up` command above to start it again. The image uses `POSTGRES_DB`, `POSTGRES_USER` and `POSTGRES_PASSWORD` when initializing an empty volume. Existing database roles and passwords are managed inside PostgreSQL.

### Retrieval foundation

[KM-015](context/specs/09-retrieval-contracts-and-postgresql-foundation.md) defines the retrieval ports, storage, and embedding contract used by indexing and v2 answers. The v1 workflow does not load embedding settings.

The embedding owner resolves `EMBEDDING_BASE_URL` lazily (environment before root dotenv, default `http://127.0.0.1:11434`). Use a numeric HTTP loopback origin without a path prefix. Open a separate `make_embedding_http_client` context and call the adapter inside one `RequestExecutionController(RequestPolicy(), max_attempts=4, outstanding=2).run(...)` per standalone batch. The 180-second deadline includes inventory, embedding and retries. No generation credentials are needed.

Keep `qwen3-embedding:0.6b-q8_0` at the [approved digest](context/specs/09-retrieval-contracts-and-postgresql-foundation.md#embedding-identity-and-input) and Q8_0. Each batch checks the local tag before sending inputs. Stop indexing and serving during model changes since POST cannot attest the digest. Provide enough runtime context for complete inputs (4,096 tokens recommended). Truncation is disabled. Maximum batches, production resource use and end-to-end performance remain unverified. Verify runtime compatibility before updates. Changes to model identity, formatting, chunking or normalization require a new profile and reindex. Changing dimensions also requires a forward migration.

### Answer and incident-triage telemetry

The HTTP backend assigns an `X-Trace-Id` to application-handled responses,
including answer SSE streams. Answer and incident-triage workflows emit bounded JSONL spans to
stderr. A slow or unavailable sink can lose records while requests continue.
The CLI result remains on stdout. The authenticated loopback MCP tool path
carries trace and parent span IDs for correlation. These IDs grant no access.

| Environment setting | Default | Purpose |
|---|---|---|
| `TRACE_TENANT_ID` | `local` | Operator-assigned scope label for the controlled deployment. Use the same label for HTTP, CLI, and MCP. |
| `TRACE_CONTENT_ENABLED` | `false` | Allow a bounded, redacted preview of the model-bound question or goal. Enable only for controlled runs. |
| `TRACE_LOCAL_NO_BILLING` | `false` | Assert that the configured local routes incur no external API charges. Set only when the deployment establishes that property. |

Use the deployment with authorized local callers. The label provides neither
HTTP authentication nor document access control. Trace usage reflects reported
physical generation attempts, with unavailable measurements left explicit.
Measure workflow P95 from a stated sample of completed traces and report
observed record loss. SSE progress does not measure model time to first token.
An external API cost of zero excludes machine and operating costs.

Recognized sensitive text is filtered from model-bound copies. For an
interactive hybrid search, both channels receive the same query after
sensitive spans are removed. A search that relies on a removed literal can
return less evidence. Stored documents and the index are unchanged.

### Provider resilience and admission

The answer and incident-triage workflows share a monotonic work deadline
across their respective provider calls. Chat attempts have their own active
timeout and a shared, bounded transient retry allowance with jitter. A
timed-out attempt can be retried after its local exchange has closed safely.
An uncertain usage field keeps its reservation, since local cleanup cannot
confirm when inference stopped. The Agent never replays an MCP execution
after a timeout or lost response.

| Environment setting | Default | Purpose |
|---|---|---|
| `LLM_ATTEMPT_TIMEOUT_SECONDS` | `75` | Whole-exchange chat timeout under the remaining workflow deadline. |
| `LLM_FALLBACK_ENABLED` | `false` | Opt into the same-origin secondary model for the supported V2 and Agent model pairs. V1 keeps its existing safe terminal behavior. |
| `LLM_MODEL_REVISION` | unset | Operator-controlled identity for the configured model. V2 cache eligibility requires it. Change it when replacing a model behind the same tag. |
| `BUDGET_MAX_INPUT_TOKENS` | `0` | Cumulative per-workflow input budget. Admission uses an estimate and settlement uses attributable provider usage. |
| `BUDGET_ROLLING_INPUT_TOKENS`, `BUDGET_ROLLING_OUTPUT_TOKENS` | `0` | Chat token limits across the owning session's rolling window. |
| `BUDGET_MAX_REQUEST_COST_NANOUSD`, `BUDGET_ROLLING_COST_NANOUSD` | `0` | External API cost ceilings in billionths of a US dollar. |

The provisional rolling window is 60 minutes. V1 and V2 share a session
within one HTTP process. Each CLI invocation owns its own session. Restarts
and additional processes start independent allowances. The currently
supported cost policy admits only explicitly unbilled local routes. Set
`TRACE_LOCAL_NO_BILLING` only when that property holds, including at the MCP
server's embedding boundary. The USD limit excludes local operating costs.

Configure positive input and rolling token allowances to admit chat. Before
each send, Knowledge Minder reserves `ceil(outgoing JSON UTF-8 bytes / 3) + 128`
input tokens. The estimate includes messages, history, tools and response
schema, with a fixed margin for provider formatting. A valid provider count
replaces the estimate in either direction. A missing or uncertain count keeps
the reservation. A single send can exceed its estimated input reservation,
leaving too little budget for another send. The estimate gives no
context-window or truncation guarantee. Generation spans expose numeric
estimated input, reported input and their difference for calibration. Offline
verification uses mock provider responses and explicit billing policy. The
supported model pairs, provisional limits and acceptance boundaries are defined in the
[KM-031 specification](context/specs/24-resilience-budgets-and-cache.md).

### Grounded RAG answers over SSE

`POST /api/v2/answers` accepts JSON with `question`, `service_name`, and one
to six `document_ids`. Set the process environment variable
`RAG_ALLOWED_DOCUMENT_IDS` to a JSON array of operator-approved document UUID
strings. This scope applies to the controlled-caller environment. The service
key further filters eligible indexed documents. The operator assigns service
keys and indexes documents before serving answers.

Use a streaming POST client such as Fetch. Progress runs through `preparing`,
`retrieving`, and `generating` when generation is needed. A `final` event
contains `answer`, `citations` (chunk and document UUID pairs),
`insufficient_evidence`, `reasoning`, and `missing_information`. Successful
empty retrieval returns an abstention without generation. A nonempty result
with no whole chunk fitting the provider body limit ends in `input_too_large`.
Chunk IDs refer to the retrieval snapshot and may change on index replacement.
EOF without a complete `final` or `error` event is incomplete. See the
[v2 contract](context/specs/12-grounded-rag-answers-and-sse.md) for request
bounds, event framing, and failure semantics.

An eligible exact cache hit runs current authorization and retrieval and
goes from `retrieving` to `final` without `generating`. The process-local
cache retains validated results for up to 60 seconds. Hits are scoped to
the current authorization, question, ordered evidence and generation
identity. Sensitive or redacted, repaired, and fallback outputs are excluded.
SSE responses retain `Cache-Control: no-store`.

### Index existing documents

After applying the retrieval migrations and configuring the approved loopback Ollama
embedding model, run from `backend/` with the existing backend environment active.

```text
python -m app.index_documents --document-id UUID
python -m app.index_documents --all
```

Replace `UUID` with an existing document ID. The command processes documents
sequentially and skips complete indexes that match the source and active profile.
It reports indexed, skipped, and failed counts. In all-document mode, document
failures leave the exit status nonzero and processing continues with the remaining
documents. Rerunning the command checks committed index state before requesting
embeddings. Service assignment remains a separate operator action.
See the [indexing specification](context/specs/10-structural-chunking-and-idempotent-indexing.md)
for publication, failure handling, and verification.

### Provision PostgreSQL for retrieval

The linux/amd64 image is `pgvector/pgvector:1.0.0-pg17-bookworm@sha256:35519c3e550002c96a1365dbca74da31f128f3fa26000fd69ed86f53c414b389`. Before **any existing development replacement**, obtain separate approval, confirm the cluster system identifier, database, schema versions, document count, mounted volume identity and backup and restore plan. Stop on mismatch. Reuse the same volume at `/var/lib/postgresql/data`. Never initialize over data or remove the volume. Recheck identity, versions and counts after replacement and migrations, then perform [connectivity and restart verification](#connectivity-and-restart-verification). An image rollback cannot undo SQL changes.

Before migrations, an administrator runs [provision_vector.sql](backend/provision_vector.sql) in each target UTF-8 database with psql error-stop enabled. It requires administrator ownership of `km_extensions`, excludes public access and checks vector 1.0.0 in that schema on every run. Investigate any mismatch before continuing. Use separate restricted roles. Compose initialization credentials create an administrator on a new cluster. Supply restricted process settings for the CLI and runtime instead. Adapt the following example to existing role and application schema names.

```sql
-- Before migration
GRANT USAGE ON SCHEMA km_extensions TO km_migrator, km_app, km_writer;
GRANT USAGE, CREATE ON SCHEMA km TO km_migrator;
GRANT USAGE ON SCHEMA km TO km_app, km_writer;
ALTER ROLE km_migrator SET search_path TO km;
ALTER ROLE km_app SET search_path TO km;
ALTER ROLE km_writer SET search_path TO km;

-- After migration
GRANT SELECT, INSERT ON km.documents TO km_app;
GRANT SELECT ON km.document_indexes, km.document_chunks TO km_app;
GRANT SELECT, UPDATE (service_name) ON km.documents TO km_writer;
GRANT SELECT, INSERT, DELETE ON km.document_indexes, km.document_chunks TO km_writer;
```

The migrator must own the existing `documents` table or have equivalent rights. For an existing `schema_migrations` table, grant the migrator SELECT and INSERT on that table. Only the administrator may create extension objects. Check effective privileges including inherited grants. Neither restricted role needs database CREATE or extension schema CREATE. The writer's column UPDATE permits row locking and service assignment. Assign a lowercase ASCII service key using bound parameters in `UPDATE km.documents SET service_name = $1 WHERE id = $2::uuid`. Existing NULL values match no service. Assignment grants no document access. Keep service metadata outside the HTTP API.

Grant any title/content updater DELETE and SELECT on the index parent for invoker-rights invalidation. Actual source changes delete the parent and cascade to chunks in the same transaction. Use `$1::text::km_extensions.vector` and `OPERATOR(km_extensions.<=>)`. Future writers must lock and reread the source after embedding, verify profile and fingerprint, and replace the complete contiguous set atomically. Count bounds alone cannot guarantee completeness.

### Apply SQL migrations

After [extension provisioning](#provision-postgresql-for-retrieval), with the intended local PostgreSQL instance running, run the migration command from the repository root.

```powershell
uv run --locked --directory backend python -m app.database.migrate
```

The command uses `127.0.0.1` and loads settings from the repository root `.env`. Process environment variables take precedence. `POSTGRES_DB`, `POSTGRES_USER` and `POSTGRES_PASSWORD` are required. `POSTGRES_PORT` accepts integers from `1` to `65535` and defaults to `5432` when unset or empty. The PostgreSQL role needs permission to create and modify objects in the target schema. FastAPI starts independently of the migration command.

Keep migrations in [`backend/migrations/`](backend/migrations/) and name them with increasing zero-padded prefixes, such as `0001_create_documents.sql`. The command runs pending files in filename order and records each filename stem and its application timestamp in `schema_migrations`. Each file and its version record commit together. If a migration fails, the command exits with a nonzero status, rolls back the current file and leaves earlier successful files applied. A connection close failure after migration execution completes also produces a nonzero exit status. Committed migrations remain applied in either case. Sequential reruns skip recorded versions.

Run only one migration process at a time. Keep applied files immutable and add a new SQL file for each subsequent change. The runner tracks filenames without checksums and supports forward migrations only. Use transactional SQL and leave transaction boundaries to the runner. Schema objects use the connection role's search path. The initial `documents` migration sets `created_at` and `updated_at` on insertion. Future updates must set `updated_at` explicitly.

### PostgreSQL integration tests

Only after separate operational approval, run the following PowerShell block from the repository root with Docker Desktop running and the pinned image already present. It creates a disposable PostgreSQL 17 container with an ephemeral loopback port and in-memory storage. The tests require an explicit `KM_TEST_POSTGRES_DSN` and verify the database name is `knowledge_minder_test` before creating schemas. These checks do not establish that the PostgreSQL instance is disposable. Use only an instance provisioned for this test run. The temporary administrator creates a separate role for the CLI test. The block stops only its own container, which Docker removes automatically. The provisioning failure tests temporarily relocate and drop the extension with CASCADE inside rolled-back transactions on this disposable database only. Approval must include these fixtures. Run serially. Require zero skips, successful scratch cleanup and confirmed container removal.

```powershell
$testContainer = 'knowledge-minder-test-' + [guid]::NewGuid().ToString('N')
$testPassword = [guid]::NewGuid().ToString('N')
$previousPassword = $env:POSTGRES_PASSWORD
$previousDsn = $env:KM_TEST_POSTGRES_DSN
$created = $false
$failed = $false
try {
    try {
        $env:POSTGRES_PASSWORD = $testPassword
        docker --context desktop-linux run --pull never --platform linux/amd64 --detach --rm --name $testContainer `
            --publish 127.0.0.1::5432 --tmpfs /var/lib/postgresql/data `
            --env POSTGRES_DB=knowledge_minder_test --env POSTGRES_PASSWORD pgvector/pgvector:1.0.0-pg17-bookworm@sha256:35519c3e550002c96a1365dbca74da31f128f3fa26000fd69ed86f53c414b389
        if ($LASTEXITCODE -ne 0) { throw 'Could not start test PostgreSQL' }
        $created = $true
    } finally {
        $env:POSTGRES_PASSWORD = $previousPassword
    }

    $ready = $false
    for ($attempt = 0; $attempt -lt 30; $attempt++) {
        & {
            $ErrorActionPreference = 'Stop'
            $PSNativeCommandUseErrorActionPreference = $false
            docker --context desktop-linux exec $testContainer pg_isready -q `
                -h 127.0.0.1 -U postgres -d knowledge_minder_test
        }
        if ($LASTEXITCODE -eq 0) { $ready = $true; break }
        if ($LASTEXITCODE -notin 1, 2) { throw "pg_isready failed with exit code $LASTEXITCODE" }
        Start-Sleep -Seconds 1
    }
    if (-not $ready) { throw 'Test PostgreSQL did not become ready' }

    $binding = docker --context desktop-linux port $testContainer 5432/tcp
    if ($LASTEXITCODE -ne 0 -or $binding -notmatch '^127\.0\.0\.1:(\d+)$') {
        throw 'Test PostgreSQL port is not published on loopback'
    }
    $testPort = $Matches[1]
    $env:KM_TEST_POSTGRES_DSN = "postgresql://postgres:${testPassword}@127.0.0.1:$testPort/knowledge_minder_test"
    Get-Content -Raw -LiteralPath .\backend\provision_vector.sql |
        docker --context desktop-linux exec -i $testContainer psql -X -q -v ON_ERROR_STOP=1 -U postgres -d knowledge_minder_test
    if ($LASTEXITCODE -ne 0) { throw 'Vector provisioning failed' }

    @'
import os, subprocess, sys, tempfile
from pathlib import Path
source = Path("backend").resolve(strict=True)
sys.path.insert(0, str(source))
import verify
if Path(verify.__file__).resolve() != source / "verify.py":
    raise SystemExit("Unexpected verification module")
with tempfile.TemporaryDirectory(prefix="km-postgres-") as directory:
    root = Path(directory).resolve()
    if root.is_relative_to(source.parent):
        raise SystemExit("Invalid temporary root")
    backend = root / "backend"
    backend.mkdir()
    verify.copy_sources(source, backend)
    (backend / "provision_vector.sql").write_bytes((source / "provision_vector.sql").read_bytes())
    env = verify.child_environment(root)
    env["KM_TEST_POSTGRES_DSN"] = os.environ["KM_TEST_POSTGRES_DSN"]
    python = [sys.executable, "-I", "-B", "-X", "utf8", "-c"]
    code = """
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
import app, pytest, asyncpg
if Path(app.__file__).resolve() != Path.cwd() / 'app/__init__.py':
    raise SystemExit(2)
for module in (pytest, asyncpg):
    if not Path(module.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()):
        raise SystemExit(2)
sys.exit(pytest.main(['tests', '-m', 'postgres', '-q', '--tb=no', '-p', 'no:cacheprovider']))
"""
    result = subprocess.run(python + [code], cwd=backend, env=env, capture_output=True,
                            encoding="utf-8", errors="replace", timeout=240)
    import re
    counts = re.findall(r"\b\d+ (?:passed|failed|skipped|errors?|deselected|xfailed|xpassed)\b", result.stdout)
    print("PostgreSQL exit", result.returncode, ", ".join(counts))
    if result.returncode or not any(c.endswith(" passed") for c in counts) or any(
        not c.endswith((" passed", " deselected")) for c in counts
    ):
        raise SystemExit(1)
'@ | & .\backend\.venv\Scripts\python.exe -I -S -B -X utf8 -
    if ($LASTEXITCODE -ne 0) { throw 'PostgreSQL integration tests failed' }
} catch {
    $failed = $true
    throw
} finally {
    $env:KM_TEST_POSTGRES_DSN = $previousDsn
    if ($created) {
        try {
            docker --context desktop-linux stop $testContainer
            if (-not $? -or $LASTEXITCODE -ne 0) { throw "docker stop failed with exit code $LASTEXITCODE" }
            $left = docker --context desktop-linux ps -a --filter "name=^/$testContainer$" --format '{{.ID}}'
            if ($LASTEXITCODE -ne 0 -or $left) { throw 'Container removal unverified' }
        } catch {
            Write-Warning -WarningAction Continue 'Disposable container cleanup failed'
            if (-not $failed) { throw }
        }
    }
}
```

With no `KM_TEST_POSTGRES_DSN`, the integration tests are skipped. The standard [backend checks](#local-backend-verification) select the database-independent tests. The installed `asyncpg` release has no PEP 561 typing marker, so mypy checks the surrounding application and test code with a local `import-untyped` exception on each `asyncpg` import.

### Connectivity and restart verification

Run this from the repository root while the development database is running. It runs `SELECT 1`, writes a row to a uniquely named disposable table, restarts `db`, and checks that the row survives. The script drops that table and verifies its removal.

```powershell
$envFile = (Resolve-Path -LiteralPath .env).Path
@'
import asyncio
from contextlib import asynccontextmanager
import os
from pathlib import Path
import subprocess
from uuid import uuid4

import asyncpg


@asynccontextmanager
async def database():
    connection = await asyncpg.connect(
        host="127.0.0.1",
        port=int(os.environ.get("POSTGRES_PORT") or "5432"),
        database=os.environ["POSTGRES_DB"],
        user=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
        timeout=10,
    )
    try:
        yield connection
    finally:
        await connection.close()


async def verify():
    table = f"km002_probe_{uuid4().hex}"
    repo_root = Path.cwd().parent
    compose = ["docker", "--context", "desktop-linux", "compose", "--env-file", ".env"]
    async with database() as connection:
        assert await connection.fetchval("SELECT 1") == 1
        print("SELECT 1 passed", flush=True)
        async with connection.transaction():
            await connection.execute(f"CREATE TABLE {table} (value integer NOT NULL)")
            await connection.execute(f"INSERT INTO {table} VALUES ($1)", 1)
        print(f"Created verification table {table}", flush=True)

    try:
        subprocess.run([*compose, "restart", "db"], cwd=repo_root, check=True)
        subprocess.run([*compose, "up", "--detach", "--wait", "--wait-timeout", "60", "db"], cwd=repo_root, check=True)
        async with database() as connection:
            assert await connection.fetchval(f"SELECT value FROM {table}") == 1
        print("The row survived the restart", flush=True)
    finally:
        async with database() as connection:
            await connection.execute(f"DROP TABLE {table}")
            assert await connection.fetchval("SELECT to_regclass($1)", table) is None
        print("Verification table removed", flush=True)


asyncio.run(verify())
'@ | uv run --locked --directory backend --env-file "$envFile" python -
```

## Local MCP server

From the backend directory, run the separate MCP process with the existing environment.

```powershell
.\.venv\Scripts\python.exe -m app.mcp_server
```

```sh
./.venv/bin/python -m app.mcp_server
```

Configure `RAG_ALLOWED_DOCUMENT_IDS` and the following MCP environment variables before startup. Use an operator-supplied bearer credential and keep it out of commands, logs, and version control.

| Variable | Value |
|---|---|
| `MCP_SERVICE_NAME` | One service key shared by the incident and runbook documents |
| `MCP_BEARER_TOKEN` | Local bearer credential |
| `MCP_INCIDENT_DOCUMENT_IDS` | JSON array of 1–6 incident document UUIDs |
| `MCP_RUNBOOK_DOCUMENT_IDS` | JSON array of authorized runbook document UUIDs |
| `MCP_INCIDENT_RUNBOOK_MAP` | JSON object mapping incident UUIDs to runbook UUIDs, or `{}` |
| `MCP_PORT` | Optional TCP port, default `8001` |
| `MCP_ALLOWED_ORIGIN` | Optional exact HTTP or HTTPS origin. A local client may omit Origin. |

Both document allowlists must be subsets of `RAG_ALLOWED_DOCUMENT_IDS`. Set the Host authority to `127.0.0.1:<port>` and send the bearer credential on every request to the stateless Streamable HTTP endpoint at `/mcp`. Incident search uses the existing embedding and PostgreSQL settings. Runbook reads use the active-profile index for the mapped document. Missing or incomplete indexes are unavailable, and a complete runbook that exceeds the observation budget is refused. The `service://health-summary` resource reports MCP readiness. It does not probe downstream services. The ticket update tool requires human review and direct calls always refuse execution. [KM-022 contract](context/specs/15-mcp-server-and-tools.md)

## Local incident triage

Start the [local MCP server](#local-mcp-server) and Ollama separately. From `backend/`, run the CLI with the existing environment. Set `MCP_BEARER_TOKEN` to the server's local credential and set `MCP_PORT` when the server uses a port other than `8001`. The CLI reads `LLM_BASE_URL` (default `http://127.0.0.1:11434/v1`), `LLM_MODEL`, and the optional `LLM_API_KEY` from the process environment. Supply credentials through the environment and use synthetic incident data for local verification. Configure positive `BUDGET_MAX_INPUT_TOKENS`, `BUDGET_ROLLING_INPUT_TOKENS`, and `BUDGET_ROLLING_OUTPUT_TOKENS` for the CLI. For routes verified to incur USD 0 in external API charges, set `TRACE_LOCAL_NO_BILLING=true` on the relevant processes, including MCP embedding.

```powershell
'Investigate the synthetic incident and draft a supported update for review.' | .\.venv\Scripts\python.exe -m app.incident_triage
```

The CLI reads one UTF-8 goal up to 384 bytes and prints one JSON result with a terminal reason and safe step evidence. Exit code `0` means the workflow completed or paused at `awaiting_approval`. That pause returns a draft for review. It does not dispatch a ticket update or establish that the draft is grounded in the evidence. Other classified outcomes exit `1`. Ctrl+C exits `130` after local cleanup. The offline verifier exercises the pinned SDK and the local workflow with fake provider and retrieval inputs. [KM-023 contract](context/specs/16-agent-integration-and-mcp-client.md)

The [HW7 release record](docs/verification/hw7-release.md) records the verified implementation candidate, the live MCP/RAG demonstration and the remaining submission gates.

## Homework 9 release verification

The [HW9 release record](docs/verification/hw9-release.md) maps the mentor requirements to Windows offline and sanitized live evidence. The live records show guardrail interception, a linked Agent and MCP workflow, pre-generation budget denial, and breaker opening with real secondary generation. The record includes the failed live recovery, incomplete exact-cache exercise, and remaining delivery checks. Hosted Linux `make check` is **NOT RUN**.
