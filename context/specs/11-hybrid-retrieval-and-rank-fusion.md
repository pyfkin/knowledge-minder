# KM-017 — Hybrid Retrieval & Rank Fusion

Stage 2 specification proposed for owner approval. Implementation requires separate approval.

## Scope and governing contracts

Implement internal hybrid retrieval for [Knowledge Minder](../product-spec.md) using the existing [retrieval and PostgreSQL contracts](09-retrieval-contracts-and-postgresql-foundation.md) and [index publication guarantees](10-structural-chunking-and-idempotent-indexing.md). Follow [AGENTS.md](../../AGENTS.md) and [ADR 0001](../../docs/adr/0001-architecture-and-ai-boundary.md).

Reuse `SearchQuery`, `RetrievedChunk`, `EmbeddingPort`, `RetrieverPort`, and `ACTIVE_PROFILE`. Add the application entry point and `RetrieverPort` implementation in `backend/app/services/retrieval.py`, with a PostgreSQL candidate reader in `backend/app/database/retrieval.py`. Keep provider invocation and fusion in the service, and parameterized reads in persistence. Preserve the existing domain and persistence import boundaries.

Exclude schema and dependency changes, ANN indexes, external retrieval frameworks, answer generation, citation integration, SSE changes, new HTTP endpoints, and HW7.

## Scope resolution and query embedding

- The application entry point accepts the question, service name, requested document UUID tuple, and final result limit, with a trusted configured document allowlist supplied by its composition owner. Require **1–6 requested entries before deduplication** and validate that each entry is a UUID. Reject the entire request if any requested UUID is outside the allowlist. Deduplicate authorized UUIDs in first-occurrence order, construct `SearchQuery` with the active profile hash, and translate invalid caller input to `AnswerInputInvalid`. Complete these checks before provider or database I/O. Service selection only narrows the authorized document scope.
- The `RetrieverPort` implementation accepts an already authorized `SearchQuery`. A query profile hash that differs from `ACTIVE_PROFILE.profile_hash` raises `AnswerConfigurationInvalid` before I/O, including when a trusted caller invokes the port directly.
- Call the injected `EmbeddingPort` once with `texts=(query.text,)` and `purpose="query"`. Pass the original question unchanged. The existing adapter applies the profile’s query prefix and verifies model identity. Require exactly one vector that satisfies the existing dimension, finite-float, and norm contract. Raise `ProviderProtocolError` for an invalid embedding result. Open the database connection after embedding succeeds.
- The composition owner supplies the embedder and owns the embedding HTTP client, request controller, deadline, and cleanup. Standalone composition uses the approved embedding policy of two mandatory first sends, four total attempts, and a 180-second deadline. Retrieval uses the supplied `EmbeddingPort` without starting or resetting a controller. This allows KM-018 to inject an adapter using its shared budget and deadline.

## PostgreSQL candidate retrieval

Open one connection through the existing connection lifecycle. Run both candidate reads sequentially inside one **read-only `REPEATABLE READ` transaction**. Both queries see the snapshot established by the first read, including the same committed document metadata and index publication state. Release the transaction and connection before fusion.

Each query joins `document_chunks` to `document_indexes` and `documents` by document ID. Apply all three predicates to the eligible rows **before channel ordering and `LIMIT`**:

- The document ID is in the authorized tuple, bound as a `uuid[]` and matched with `ANY`.
- `documents.service_name` equals the bound service key. NULL service values are ineligible.
- `document_indexes.profile_hash` equals the bound active profile hash.

Use bound parameters for all request-derived values. Each channel returns at most **20** candidates, independent of the final result limit. Return the chunk ID, document ID, ordinal, stored header, and stored body in channel order.

| Channel | Matching and ordering |
|---|---|
| Semantic | Score every eligible chunk by exact cosine distance using `OPERATOR(km_extensions.<=>)` and the existing bound `text` to `km_extensions.vector` cast. Order by ascending distance, then ascending chunk UUID. |
| Lexical | Build a query from the original question using `plainto_tsquery('pg_catalog.simple'::regconfig, …)` and match it against the existing generated `search_vector` using `@@`. Order matches by descending `ts_rank_cd`, then ascending chunk UUID. A question that produces no lexemes yields no lexical candidates. |

Rely on KM-015 invalidation and KM-016 atomic publication for index freshness. A replacement committed between the two reads becomes visible to subsequent retrievals through their own snapshots.

## Fusion and failure semantics

Assign one-based ranks within each ordered channel. For every distinct chunk UUID, compute the Reciprocal Rank Fusion score as the sum of `1 / (60 + rank)` over the channels in which the chunk appears. Its best channel rank is the minimum of those ranks. Sort by:

1. Descending fused score.
2. Ascending best channel rank.
3. Ascending chunk UUID.

Return the first `query.limit` chunks as a tuple of `RetrievedChunk` values, with the fused score in `score`. A chunk present in both channels appears once. A successful empty channel contributes no candidates. Return `()` when both channels succeed and yield no candidates.

Preserve existing typed provider and deadline errors. Map database connection, transaction, query, result decoding, and connection-close failures to `SourceRetrievalFailed` with fixed, safe reason codes. Failure in either channel fails the whole retrieval. Propagate cancellation, clean up owned resources, and avoid additional sends or reads after cancellation. Keep questions, chunk text, vectors, credentials, connection details, and raw exception text out of diagnostics.

## Acceptance and verification

- **Offline behavior.** Verify that requests with zero or more than six entries fail before deduplication, including an oversized tuple that would deduplicate within the limit. Cover invalid and unauthorized IDs, mixed authorized and unauthorized requests, empty scope, profile mismatch, first-occurrence deduplication, and zero I/O on rejection. Verify one query embedding call with the original text, typed provider failure propagation, invalid embedding rejection before database access, and cancellation cleanup.
- **Fusion.** Assert scores for candidates in one and both channels, deduplication by chunk UUID, both tie-break levels, and the final limit. Cover one empty channel, two empty channels, and a channel failure after the other channel has returned candidates.
- **PostgreSQL integration.** With synthetic vectors and indexed documents, verify exact cosine order, header and body lexical matches, punctuation-only input, channel tie ordering at the cutoff, and 20 candidates per channel. Include enough higher-ranked unauthorized, wrong-service, or wrong-profile rows to expose filtering after `LIMIT`. Verify NULL service exclusion and reads under a restricted role. With two synchronized connections, commit an index replacement between the channel reads and verify that the in-flight retrieval sees one coherent old snapshot and a subsequent retrieval sees the replacement. Verify that a committed title or content change removes the invalidated chunks from subsequent retrievals.
- **Verification.** Run the [mandatory offline backend verifier](../../README.md#local-backend-verification), including both import contracts, and review the scoped diff. Under separate operational approval, run the [disposable PostgreSQL suite](../../README.md#postgresql-integration-tests) with explicit `KM_TEST_POSTGRES_DSN`, zero skips, no development fallback, and verified cleanup. Report offline and PostgreSQL evidence separately. Live inference is outside the acceptance criteria.

There are no material unresolved contract decisions for KM-017. Deployment wiring for the trusted allowlist and shared request-controller composition belongs to the integrating caller. Retrieval quality and latency remain unmeasured.
