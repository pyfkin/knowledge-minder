# Knowledge Minder threat model

## Assets and trust boundaries

- Assets include service availability, database credentials, stored document text, URLs, and IDs. Treat that data and questions, excerpts, and provider credentials as private.
- Treat HTTP bodies, document metadata, questions, retrieved text, and generated candidates as untrusted.
- Current boundaries include the client and HTTP API, the application and PostgreSQL, and deployment settings and the process.
- The educational deployment is intended for controlled local use with synthetic data. It has no authentication or tenant isolation.
- The caller authorizes the primary and additional IDs. Planning discloses the question, primary prefix and all eligible ID/title offers. Treat metadata as private even when no tool executes. Sending private data to an external provider requires separate authorization.

## OWASP LLM Top 10 2025 threats

- **LLM01 Prompt Injection.** Questions and excerpts may contain instructions that manipulate answers. The adapter sends instructions separately from evidence data and verifies citation membership. The application owns source authorization. Semantic support for claims requires separate evaluation.
- **LLM02 Sensitive Information Disclosure.** Current controls include masked password representation, safe database diagnostics, and CLI redaction. Within the body limit, a `422` can reflect the caller's input. Keep validation payloads out of diagnostic captures and minimize any private data sent to the provider.
- Pydantic Settings can log raw source values before validation and `SecretStr` masking. With real credentials, disable `PYDANTIC_SETTINGS_DEBUG` and keep the `pydantic_settings` logger above `DEBUG`. This is an operational control with residual risk if misconfigured.
- Git ignores local secret files. The project has no established agent-specific ignore mechanism. Git ignore patterns and repository instructions do not enforce a file access boundary.
- **LLM03 Supply Chain.** Pins and the lockfile make dependency selection reproducible. Ruff security checks, the locked-graph OSV audit, and the local secret-pattern review address specific risk signals. Advisory coverage and diff patterns can miss vulnerable or compromised packages and secrets.
- **LLM10 Unbounded Consumption.** The document POST body limit is 1 MiB before JSON parsing and database access. The adapter bounds outbound bytes, inbound bytes, output tokens, attempts and workflow duration. Request bytes do not measure rendered prompt tokens. Local cancellation closes local resources. Ollama GPU work cessation, concurrency and model cost remain unverified.

## External actions

- **LLM06 Excessive Agency.** A proposal can request only one read via `get_source_excerpt`. Strict argument checks and membership in the current offers precede content access. Unknown or invalid proposals and vanished rows yield fixed errors. The continuation preserves untrusted assistant arguments for correlation. Final calls cannot execute tools. Separate reads can observe changes between offer and disclosure. This restricts the external communication capability of the Lethal Trifecta.
- The application owns authorization and external actions. The adapter uses operator-configured HTTPS or loopback HTTP and application-selected data. It disables redirects, environment trust and transport-level retries. Operate with settings-source debugging disabled and HTTPX2 and HTTPCore2 logging at WARNING or higher. Published adapter diagnostics exclude raw provider and request data.
- The data-only Protocol and Import Linter contracts check shape and static dependencies. Runtime isolation requires separate controls.
