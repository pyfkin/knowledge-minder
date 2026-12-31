# Knowledge Minder threat model

## Assets and trust boundaries

- Assets include service availability, database credentials, stored document text, URLs, and IDs. Treat that data and questions, excerpts, and provider credentials as private.
- Treat HTTP bodies, document metadata, questions, retrieved text, and generated candidates as untrusted.
- Current boundaries include the client and HTTP API, the application and PostgreSQL, and deployment settings and the process.
- The educational deployment is intended for controlled local use with synthetic data. It has no authentication or tenant isolation.
- The caller authorizes the primary and additional IDs. Planning discloses the question, primary prefix and all eligible ID/title offers. Treat metadata as private even when no tool executes. Sending private data to an external provider requires separate authorization.

## OWASP LLM Top 10 2025 threats

- **LLM01 Prompt Injection.** Questions and excerpts may contain instructions that manipulate answers. The adapter sends instructions separately from evidence data and verifies citation membership. The application owns source authorization. Semantic support for claims requires separate evaluation.
- **LLM02 Sensitive Information Disclosure.** Current controls include masked password representation, safe database diagnostics, and CLI redaction. Within the document body limit, a document `422` can reflect the caller's input. Keep validation payloads out of diagnostic captures and minimize any private data sent to the provider.
- Pydantic Settings can log raw source values before validation and `SecretStr` masking. With real credentials, disable `PYDANTIC_SETTINGS_DEBUG` and keep the `pydantic_settings` logger above `DEBUG`. This is an operational control with residual risk if misconfigured.
- Git ignores local secret files. The project has no established agent-specific ignore mechanism. Git ignore patterns and repository instructions do not enforce a file access boundary.
- **LLM03 Supply Chain.** Pins and the lockfile make dependency selection reproducible. Ruff security checks, the locked-graph OSV audit, and the local secret-pattern review address specific risk signals. Advisory coverage and diff patterns can miss vulnerable or compromised packages and secrets.
- **LLM10 Unbounded Consumption.** The document POST body limit is 1 MiB before JSON parsing and database access. The adapter bounds outbound bytes, inbound bytes, output tokens, attempts and workflow duration. Request bytes do not measure rendered prompt tokens. Local cancellation closes local resources. Ollama GPU work cessation, concurrency and model cost remain unverified.

## Answer delivery

- Restrict the endpoint to controlled local callers authorized for every supplied ID. It lacks per-user access checks. UUID syntax and offer membership cannot establish ownership.
- The 8192-byte raw cap precedes parsing. Fixed validation responses, progress values, public error codes and safe diagnostics limit reflection. Stage timing and missing-source errors can reveal existence. A validated final answer can still disclose source text or contain misleading instructions. Treat generated content as untrusted and keep SSE streams out of logs and intermediaries' caches.
- Direct delivery bounds each send to five seconds and charges progress against the shared deadline. Disconnect detection cancels local work. A successful send cannot prove client receipt, and cancellation cannot confirm termination of GPU inference. Proxies may buffer or close idle streams despite buffering hints. Incomplete streams have no replay guarantee. Automatic retries can duplicate work.

### Admission and internal response reuse

- Reserve input tokens, output tokens and cost before chat dispatch. The
  rolling ledger is atomic within one HTTP process or one CLI invocation.
  Separate processes and restarts have independent allowances. Input
  admission uses a serialized-request estimate. Attributable actual input
  usage can exceed the reservation and is charged in full, reducing remaining
  allowance. Output and external API cost admission remain prospective.
  Local provider activity requires explicit no-billing configuration and a
  verified local route, including the MCP server's interactive embedding path.
- Chat recovery can duplicate upstream inference when usage is unknown.
  Confirm local exchange cleanup before recovery and retain the uncertain
  reservation. The Agent never retries an MCP operation after an uncertain
  result.
- V2's bounded internal cache retains validated, eligible answer fields
  under the current tenant, authorized document scope and disclosed evidence
  identity. Recheck authorization, retrieval, citations and output controls
  on a hit. Recognized sensitive or redacted fields bypass caching. The
  detector can miss sensitive content. Cache entries remain private process
  state, and HTTP SSE responses remain `no-store`.

## External actions

### Guardrails and trace boundary

- The application checks interactive input and disclosed context for defined
  high-confidence instruction attacks. JSON fields and correlated tool roles
  delimit untrusted context. Ambiguous instructions may reach the model as
  evidence. The detector is heuristic. Authorization, strict tool validation,
  HITL, and local output checks define the enforceable boundaries.
- Redact recognized PII and secrets in outbound model text. Interactive hybrid
  search removes the sensitive span from both retrieval channels. This can
  reduce recall. The document API and persisted content keep their existing
  semantics, including document validation responses.
- Use a trusted deployment label for one controlled scope. Incoming public
  trace headers confer no authority. The loopback MCP endpoint authenticates
  the call before accepting trace correlation. Treat labels and correlation
  IDs as operational metadata.
- Trace metadata is the default. Keep content previews disabled for ordinary
  operation. An enabled preview is bounded and scrubbed, with residual risk
  from unrecognized sensitive text. Keep stderr access restricted. Trace loss
  can occur under writer pressure and cannot prove that a request or send did
  not happen.

- **LLM06 Excessive Agency.** A proposal can request only one read via `get_source_excerpt`. Strict argument checks and membership in the current offers precede content access. Unknown or invalid proposals and vanished rows yield fixed errors. The continuation preserves untrusted assistant arguments for correlation. Final calls cannot execute tools. Separate reads can observe changes between offer and disclosure. This restricts the external communication capability of the Lethal Trifecta.
- The application owns authorization and external actions. The adapter uses operator-configured HTTPS or loopback HTTP and application-selected data. It disables redirects, environment trust and transport-level retries. Operate with settings-source debugging disabled and HTTPX2 and HTTPCore2 logging at WARNING or higher. Published adapter diagnostics exclude raw provider and request data.
- The data-only Protocol and Import Linter contracts check shape and static dependencies. Runtime isolation requires separate controls.
