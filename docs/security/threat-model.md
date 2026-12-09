# Knowledge Minder threat model

## Assets and trust boundaries

- Assets include service availability, database credentials, stored document text, URLs, and IDs. Treat that data and future questions, excerpts, and provider credentials as private.
- Treat HTTP bodies, document metadata, future questions, retrieved text, and generated candidates as untrusted.
- Current boundaries include the client and HTTP API, the application and PostgreSQL, and deployment settings and the process.
- The educational deployment is intended for controlled local use with synthetic data. It has no authentication or tenant isolation.
- LLM and RAG functionality is planned. Provider communication will create an external disclosure boundary even when the recipient is approved.

## OWASP LLM Top 10 2025 threats

- **LLM01 Prompt Injection.** Future questions and excerpts may contain instructions that manipulate answers. The current port carries data only. A future adapter must separate instructions from data, and the application must authorize sources and verify citations. Deceptive outputs remain possible.
- **LLM02 Sensitive Information Disclosure.** Current controls include masked password representation, safe database diagnostics, and CLI redaction. Within the body limit, a `422` can reflect the caller's input. Keep validation payloads out of diagnostic captures and minimize any private data sent to a future provider.
- Pydantic Settings can log raw source values before validation and `SecretStr` masking. With real credentials, disable `PYDANTIC_SETTINGS_DEBUG` and keep the `pydantic_settings` logger above `DEBUG`. This is an operational control with residual risk if misconfigured.
- Git ignores local secret files. The project has no established agent-specific ignore mechanism. Git ignore patterns and repository instructions do not enforce a file access boundary.
- **LLM03 Supply Chain.** Pins and the lockfile make dependency selection reproducible. Ruff security checks, the locked-graph OSV audit, and the local secret-pattern review address specific risk signals. Advisory coverage and diff patterns can miss vulnerable or compromised packages and secrets.
- **LLM10 Unbounded Consumption.** The POST body limit is 1 MiB before JSON parsing and database access. Concurrency, slow requests, server-side buffering, HTTP framing, and future LLM token and cost budgets require separate controls.

## External actions

- For Excessive Agency, exclude model-controlled arbitrary external actions and destinations. This restricts the external communication capability of the Lethal Trifecta.
- The application owns authorization and external actions. A future adapter may communicate with an approved provider using only application-selected data.
- The data-only Protocol and Import Linter contracts check shape and static dependencies. Runtime isolation requires separate controls.
