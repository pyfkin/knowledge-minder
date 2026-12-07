# KM-008 — Security Baseline & Guardrails

## Objective and approval

Deliver the Homework #4 security baseline for Knowledge Minder's educational backend. The design is approved against branch `feature/architecture-security` at commit `9f71f6e5bcd1d4545926f0c285869b0da95757ad`. This specification requires explicit approval before implementation. Advisory queries and disposable PostgreSQL verification require separate permission.

The [product specification](../product-spec.md), [KM-005 document contract](01-core-module.md), and [KM-007 architecture decision](02-architecture-and-ai-boundary.md) define the existing scope. The current backend is intended for controlled local use with synthetic data. It has no authentication or tenant isolation. LLM and RAG functionality remains planned.

## Request body guardrail

Set the installed FastAPI route option `max_body_size=1_048_576` on `POST /api/v1/documents`. Use the native FastAPI/Starlette limiter. The 1 MiB budget accommodates substantial multilingual text in one educational MVP document. It is an engineering choice for this milestone. Production capacity has yet to be measured.

Count the complete HTTP request body in bytes, including JSON syntax, escaping, whitespace, and all fields. Exactly 1,048,576 bytes are allowed through the size check. If the framework successfully parses the declared `Content-Length` and its value exceeds the limit, the request is rejected before reading the body. Otherwise, the limiter counts actual ASGI body bytes and rejects the first chunk that raises the total above the limit. Rejection precedes JSON parsing, document service execution, and database operations.

This supersedes the unlimited request-size aspect of KM-005 for document creation. Within the approved size boundary, preserve field validation, existing statuses and response representations, accepted text, SQL, database schema, connection lifecycle and cleanup, startup, and liveness. Use the existing schema, dependencies, and route handling. Custom middleware, field length limits, and response normalization are outside scope.

The bound applies per request at the application boundary. Concurrency, slow requests, and server-side buffering can still consume resources. HTTP framing and request-smuggling protections belong to the HTTP server and deployment stack. Future LLM processing requires separate token, rate, and cost budgets.

### Public contract

The sole intended API and OpenAPI change is an additional `413 Content Too Large` response for `POST /api/v1/documents`. Document both observed native representations in OpenAPI. The plain-text response uses the OpenAPI media type `text/plain` with the runtime charset shown below.

| Rejection | HTTP Content-Type | Exact body |
| --- | --- | --- |
| Early rejection using successfully parsed `Content-Length` | `text/plain; charset=utf-8` | `Content Too Large` |
| Rejection using received body bytes | `application/json` | `{"detail":"Content Too Large"}` |

Compare the complete parsed OpenAPI document against baseline. Its structural diff must consist solely of the new POST `413` response and its inline content schemas. During implementation, update KM-005 to point to this boundary and update the README with the request budget and both representations.

## Threat model and secret management

Create `docs/security/threat-model.md` during implementation and keep it within 15–30 lines. Identify assets, private data, untrusted inputs, trust boundaries, implemented controls, planned controls, and residual risks. Use the following OWASP LLM Top 10 2025 threats.

- **LLM01 Prompt Injection.** Treat future questions, retrieved text, and generated candidates as untrusted. Keep source authorization and citation validation with the application. Malicious text may still influence generated answers.
- **LLM02 Sensitive Information Disclosure.** Cover credentials, private document text, questions, diagnostics, and future provider requests. Document current password masking and safe database errors, and planned data minimization before provider calls. Approved provider communication remains a disclosure boundary.
- **LLM03 Supply Chain.** Address the risk of vulnerable or compromised dependencies. Record current pins and lockfile, the planned advisory audit, and the limits of known-advisory and secret-pattern coverage.
- **LLM10 Unbounded Consumption.** Cover resource use from oversized HTTP requests and future LLM requests. Identify the body limit when implemented, its per-request scope, and the residual resource risks described above.

Discuss Excessive Agency under external actions. Restrict the external-communication capability of the Lethal Trifecta by excluding model-controlled arbitrary external actions and destinations. Future provider communication must go through an application-owned adapter and use an approved destination. The application owns authorization and external actions. The data-only Protocol and Import Linter contracts provide structural and static checks. Runtime isolation requires separate controls. State the current lack of authentication and tenant isolation and the intended controlled local use with synthetic data.

Preserve `SecretStr`, configuration validation, safe database diagnostics, and CLI redaction. Stage 1 reproduced conditional disclosure of a synthetic password when `PYDANTIC_SETTINGS_DEBUG` was enabled and the `pydantic_settings` logger admitted `DEBUG`. The library logs raw source values before model validation. Keep settings-source debugging disabled and the logger level above `DEBUG` when handling real credentials. This is an operational control with accepted residual risk. Global logging patches and overrides of private dependency methods are outside scope.

Within the limit, preserve the current HTTP `422` behavior, including the caller's own input in serializable validation details. Document the risk of capturing that input in client or intermediary diagnostics and keep payloads out of diagnostic captures. Verify `.env.example` placeholders and Git ignore coverage with Git metadata and pattern checks. Exclude real secret files from reads and loads. Record that the project has no established agent-specific ignore mechanism. Git ignore patterns and repository instructions do not enforce an agent read boundary.

## Security checks

### Static analysis

Extend the existing Ruff rules with `S`. Apply a per-file exclusion for `S101` only to Python tests under `backend/tests` so they retain normal pytest assertions. Stage 1 found 141 test `S101` diagnostics, one test `S106` for a synthetic expected password in a mock assertion, and no production `S` diagnostics. Use a shared synthetic credential fixture for `S106` only if it meaningfully consolidates test setup, mock expectations, or non-disclosure assertions. Preserve the value flow and test coverage. If a narrow suppression is more appropriate, document the finding and obtain separate approval before adding it.

From `backend`, run the installed Ruff for the regular lint/security check and the independent review scan. The review command uses isolated settings to bypass all configured exclusions, explicitly selects stable `S` rules and the project Python target, and disables inline `noqa`. Run against the approved Python source and test paths. For review diagnostics, retain rule IDs and locations while filtering out raw source lines, messages, and fix previews before reporting.

```powershell
& .\.venv\Scripts\ruff.exe check --no-cache --no-fix app tests
& .\.venv\Scripts\ruff.exe check --isolated --target-version py314 --no-cache --no-fix --select S --ignore-noqa --output-format json app tests
```

### Dependency audit

Use the installed `uv 0.13.10` executable. Stage 1 confirmed the local CLI interface. The audit capability is experimental. Use the existing lock with `--frozen` and check its consistency with the approved manifest without dependency resolution. Audit runtime and development dependencies for Windows x64 and Python 3.14.10 in one run. Resolve `uv` to the verified installed executable if the WinGet shim is unavailable. The exact command proposed for separate command-level network approval, from the repository root, is:

```powershell
uv --directory backend audit --frozen --no-index --no-build --no-python-downloads --no-cache --python-version 3.14.10 --python-platform x86_64-pc-windows-msvc --service-format osv --service-url https://api.osv.dev/ --output-format json
```

Only approved public package names, pinned versions, and ecosystem identifiers may be sent as audit data to the approved OSV destination. Record the command, executable version, target, service, date, dependency groups, package coverage, skipped packages, findings, and exit status. Reconcile coverage with the target's marker-selected locked graph. Treat network failures, unexpected skips, and incomplete coverage as unresolved regardless of exit status. Report actual exit status and diagnostics. The exact mapping of exit statuses and partial results was unverified during exploration. Preserve manifest dependency declarations, `uv.lock`, and the installed environment. Resolution, installation, synchronization, upgrades, and automated remediation are outside scope.

### Local secret-pattern review

Check added content in relevant staged and unstaged diffs and in explicitly approved new files. Cover private-key headers, common token prefixes, credential-bearing URLs, and suspicious sensitive-variable assignments. Report only file, location, and rule category. Classify known placeholders and synthetic fixtures using their local context. Use an isolated synthetic match to verify detection and assert that the diagnostic output excludes the matched value.

Exclude real dotenv files and virtual environments. This review covers the selected diff and files. A full history content scan is deferred, as is installation of Gitleaks. Require local secret-pattern inspection of the complete PR diff during KM-009.

## Tests and verification

Add focused negative and boundary tests using the existing mocks and fixtures where appropriate.

| Scenario | Required evidence |
| --- | --- |
| Valid JSON of `limit + 1` bytes | `413` before JSON parsing, service execution, or a database operation. Include valid multilingual JSON with fewer characters than the byte limit and more bytes than the limit. |
| Successfully parsed `Content-Length` exceeds the limit | Direct ASGI probe gets the exact plain-text `413` and records zero body receive calls. |
| Absent, understated, or nonnumeric `Content-Length` | Direct ASGI probes provide actual body bytes across chunks. Each gets the exact JSON `413` on the first exceeding chunk and leaves a queued tail unread. |
| Every rejected size case | Assert no document service execution, database connection, or query. Use a synthetic input marker and assert it is absent from both the response and captured logs. |
| Valid JSON at `limit - 1` and `limit` bytes | Receive `201`, preserve accepted Unicode text exactly, and verify the successful document path and connection cleanup. |
| Invalid JSON and invalid fields within the limit | Preserve existing `422` response behavior and verify that no database operation occurs. |
| OpenAPI | Compare the entire structural document against baseline and verify the two documented `413` media types and schemas. |

Use direct ASGI probes when the HTTP client would normalize headers or collect chunks. These probes establish application behavior for the ASGI messages received. Real HTTP server framing and request-smuggling protection require separate verification.

Use the existing `backend/.venv/Scripts/python.exe` and installed tools with the backend as the working directory. Use an environment or isolated source copy that excludes real `.env` files. Run database-independent pytest with `-m "not postgres" --hypothesis-show-statistics`, including the focused negative tests. Run Ruff lint and format check, mypy, and Import Linter with `--no-cache`. After separate permission, run the disposable PostgreSQL suite following the [README procedure](../../README.md#postgresql-integration-tests) with an explicit test DSN and verify cleanup. Run regular and full SAST, approved SCA, the local secret-pattern review, complete OpenAPI comparison, documentation link checks, and Git diff and scope verification. Record each result, including failures, skipped checks, and incomplete checks.

## Expected implementation files

- `backend/app/routers/documents.py` for the POST body budget and OpenAPI declaration.
- `backend/tests/test_documents.py` and `backend/tests/test_app.py` for document and OpenAPI acceptance checks.
- `backend/pyproject.toml` for Ruff security rules.
- `docs/security/threat-model.md`, `context/specs/01-core-module.md`, and `README.md` for the threat model, contract, and operating guidance.

Preserve `backend/uv.lock`, package versions, and `backend/.venv`. The approved implementation scope excludes authentication, tenant isolation, LLM/RAG/MCP integration, and KM-009 verification automation or Git hooks.
