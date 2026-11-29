# Knowledge Minder product specification

Knowledge Minder helps users maintain a knowledge base, find answers supported by its documents, and identify material that may need review. The project is currently at the documentation stage.

## Product requirements

- Users can manage documents in the knowledge base. The first milestone covers creation and retrieval.
- Users can ask questions and receive AI-generated answers grounded in knowledge base documents, with citations that identify the supporting sources.
- The assistant can flag potentially outdated information and potential contradictions in the knowledge base for user review.

## Initial application milestone

- Expose a backend health endpoint so callers can check that the service is running.
- Support document creation and retrieval through the backend and persist documents in PostgreSQL.
- Manage the database schema with SQL migrations.
- Introduce automated verification commands as implementation and tooling are added.

AI answers and citations, detection of outdated or contradictory documentation, and vector search are outside the initial milestone. Detailed document schemas, HTTP API contracts, and frontend screens will be scoped in subsequent implementation tasks.

## Open technical decisions

- PostgreSQL deployment method.
- Dependency versions.
- LLM provider.
- Vector search implementation.
