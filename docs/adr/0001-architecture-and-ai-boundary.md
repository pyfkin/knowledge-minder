# ADR 0001 — Architecture and AI Boundary

**Status** — Accepted

## Context

Knowledge Minder exposes health and document operations through FastAPI.
The document service coordinates PostgreSQL access and uses HTTP schemas.
Document text rules originally lived inside Pydantic validators.
The product specification calls for answers grounded in documents with source citations.

## Decision Drivers

- Preserve HTTP and PostgreSQL contracts and existing verification coverage.
- Give document rules and the AI port an infrastructure-independent home.
- Limit the AI interface to one product capability.
- Verify dependency direction with automated import contracts.

## Decision

Keep the layered backend and introduce a small, isolated `app.domain` package.
Move existing document text rules there and call them from the request validators.
Keep `app.services.documents` outside the domain core with its existing PostgreSQL, settings and schema dependencies.
Define an async `GroundedAnswerGenerator` port that accepts an immutable question and evidence context.
Return a five-field candidate using standard-library types and enforce citation membership and status invariants in the domain.
Keep provider settings, wire validation and HTTP outside the domain. The composition boundary owns one HTTP client and request execution controller per workflow.
Treat questions, excerpt text and generated candidates as untrusted data.
Keep authorization and decisions about external actions in application code.
Exercise the port with a deterministic fake in a contract and structural typing test.

## Consequences

The document API uses an independently testable core rule set.
Existing services retain their concrete PostgreSQL dependency.
The [KM-011 adapter](../../context/specs/05-llm-adapter-and-structured-outputs.md) implements the port at the provider boundary. The [KM-012 workflow](../../context/specs/06-document-context-and-safe-tool-calling.md) implements internal orchestration with optional source planning and one authorized tool read. The [KM-013 answer endpoint](../../context/specs/07-sse-and-http-api-integration.md) exposes the workflow through HTTP POST with awaited progress and a validated final answer over SSE.
Import contracts enforce static dependencies against a named set of external packages.
Persistence excludes adapter imports and HTTPX2 alongside its existing forbidden dependencies.
The denylist covers those packages. A universal restriction to the standard library and runtime controls require separate mechanisms.

## Rejected Alternatives

- Documentation and lint rules alone leave document policy in the HTTP layer.
- A full Ports and Adapters rewrite adds wiring and persistence abstractions before the document workflow needs them.

## Confirmation

Run the backend checks and disposable PostgreSQL integration suite, and compare OpenAPI with the baseline.
Exercise the document rules directly and type-check and call the fake through the port.
In an isolated package copy, verify rejection of direct external, sibling and transitive persistence imports.
Verify that imports within `app.domain` are allowed and both contracts pass after restoration.
