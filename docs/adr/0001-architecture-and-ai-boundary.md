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
Define an async `GroundedAnswerGenerator` port for a question and selected excerpts.
Return a candidate answer and cited document IDs using standard-library types.
Keep provider configuration and credentials in future adapter wiring.
Treat questions, excerpt text and generated candidates as untrusted data.
Keep authorization and decisions about external actions in application code.
Exercise the port with a deterministic fake in a contract and structural typing test.

## Consequences

The document API uses an independently testable core rule set.
Existing services retain their concrete PostgreSQL dependency.
A future adapter can implement the port with provider-specific behavior at the edge.
Import contracts enforce static dependencies against a named set of external packages.
The denylist covers those packages. A universal restriction to the standard library and runtime controls require separate mechanisms.

## Rejected Alternatives

- Documentation and lint rules alone leave document policy in the HTTP layer.
- A full Ports and Adapters rewrite adds wiring and persistence abstractions before the document workflow needs them.

## Confirmation

Run the backend checks and disposable PostgreSQL integration suite, and compare OpenAPI with the baseline.
Exercise the document rules directly and type-check and call the fake through the port.
In an isolated package copy, verify rejection of direct external, sibling and transitive persistence imports.
Verify that imports within `app.domain` are allowed and both contracts pass after restoration.
