# KM-015 - Retrieval contracts and PostgreSQL foundation

Stage 3 draft for owner review on `feature/hybrid-rag` at `9dfb3aba3f90fcc4b545850c278404ae370e4086`. Implementation requires separate approval. This is the foundation for the [product's](../product-spec.md) hybrid search milestone.

## Delivery boundary

Deliver immutable ports, a local Ollama embedding adapter, database provisioning instructions and a forward migration. Follow [AGENTS.md](../../AGENTS.md), [ADR 0001](../../docs/adr/0001-architecture-and-ai-boundary.md) and the [threat model](../../docs/security/threat-model.md). Preserve both import contracts, the verification runner and CI, startup and health independence, document HTTP behavior, OpenAPI and the complete v1 answer workflow, including generation settings, budgets, cancellation and SSE delivery.

KM-016 owns structural splitting, publication and the indexing CLI. KM-017 owns scope resolution, SQL search and RRF. KM-018 owns grounded v2 and SSE integration. KM-019 owns release evidence. Exclude approximate vector indexes, new Python dependencies, general provider factories, authentication infrastructure, agents, MCP, HITL and unrelated refactoring.

## Domain contracts

Use standard-library frozen dataclasses, tuples and async structural protocols in `app.domain.retrieval`.

```python
@dataclass(frozen=True)
class SearchQuery:
    text: str
    service_name: str
    document_ids: tuple[UUID, ...]
    profile_hash: str
    limit: int = 3

@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: UUID
    document_id: UUID
    ordinal: int
    context_header: str
    content: str
    score: float

class EmbeddingPort(Protocol):
    async def embed(
        self, *, texts: tuple[str, ...], purpose: Literal["document", "query"]
    ) -> tuple[tuple[float, ...], ...]: ...

class RetrieverPort(Protocol):
    async def retrieve(
        self, *, query: SearchQuery
    ) -> tuple[RetrievedChunk, ...]: ...
```

- Validate on construction without coercion. Apply the existing UTF-8 and NUL rules to all text. Questions and bodies must be nonblank. Preserve accepted text. Limit questions to 384 UTF-8 bytes, headers to 128 and bodies to 768. An empty header is valid. Require actual UUIDs, a nonnegative integer ordinal starting at zero, a finite positive float fusion score and integer limit 1–3. Reject booleans as numbers.
- Require 1–6 distinct document IDs, the service key defined below and a lowercase 64-hex profile hash. The application rejects a requested ID outside its configured allowlist before provider or database access. It supplies the deduplicated permitted tuple and active profile. An empty scope fails closed. Each future channel restricts IDs, service and profile before its own LIMIT. Service selection narrows scope and grants no access rights.
- The retriever returns at most limit distinct chunk IDs in deterministic fused order. No matches yield (). A requested profile different from the active profile fails before I/O. Ignore stored rows from other profiles. Propagate database failures as SourceRetrievalFailed and provider failures as typed errors. Never substitute empty results for failures.
- Use ValueError with fixed reasons for invalid records and port arguments. The application translates invalid caller input to AnswerInputInvalid. Use AnswerConfigurationInvalid for incompatible configured profiles or model identity. Reuse existing domain errors for the remaining outcomes below. Keep HTTP, asyncpg, Pydantic, settings and adapters outside domain. Services compose the ports. Persistence consumes domain values and never imports orchestration or provider code.

## Embedding identity and input

Resolve lazy EmbeddingSettings in the existing configuration module using the project's settings precedence and redaction. Default EMBEDDING_BASE_URL to http://127.0.0.1:11434 and accept only an HTTP numeric loopback origin with optional port and root path. Reject credentials, query, fragment and path prefixes. Append fixed /api/tags and /api/embed paths. Use a separate client without generation credentials, redirects, environment trust or low-level retries.

Use the fixed model qwen3-embedding:0.6b-q8_0 and expected manifest digest
`ac6da0dfba84a81fdbfbaf330198c33cd77c4cdfc53e8bc50eb581914a15621d`.
Before each logical batch, GET /api/tags and require exactly one matching name, full digest (allow one sha256: prefix) and Q8_0 quantization. Only inspect the required metadata. Missing, ambiguous or different identity blocks embedding. Malformed inventory is a protocol failure. Verify the response model name on every successful POST. Treat the local operator and runtime as trusted to keep the mapping stable throughout the operation, including retries. The response carries no digest. Concurrent tag replacement is outside this guarantee. Stop serving and indexing during changes, verify the approved replacement and rebuild under its new profile.

Compute profile_hash as lowercase SHA-256 over compact sorted-key UTF-8 JSON with ensure_ascii=False and no trailing newline. Use these exact initial entries.

```json
{
  "provider": "ollama/api/embed",
  "model": "qwen3-embedding:0.6b-q8_0",
  "digest": "ac6da0dfba84a81fdbfbaf330198c33cd77c4cdfc53e8bc50eb581914a15621d",
  "dimensions": 1024,
  "query_prefix": "Instruct: Given a question, retrieve the passage that answers it.\nQuery:",
  "document_format": "header-lf-body-v1",
  "chunking": "sections-v1-768-96",
  "header": "title-path-v1-128",
  "normalization": "provider-l2-v1"
}
```

Changing these semantics requires a new profile and reindexing. A dimension change also requires a forward migration. Endpoint location, batch count, byte caps, timeouts, retry settings and runtime patch versions alone do not change compatibility. Verify output compatibility before adopting runtime changes. Service reassignment affects filtering only.

The active profile is the single source of preprocessing rules. Its document_format selects one pure domain formatter. Its query_prefix supplies the adapter's exact instruction. Derive the fingerprint from the same values. Version any compatibility-affecting formatter or splitting change in the profile and reindex before using the new profile.

EmbeddingPort accepts 1–4 strings of one purpose. Validate purpose, count, text and byte limits before I/O. Use the same model for both purposes.

- document — KM-016 validates header and body separately and calls the formatter once. It joins a nonempty header and original body with one LF, otherwise returns the body alone. The adapter sends this composed input unchanged (maximum 897 UTF-8 bytes).
- query — The caller supplies the original question (maximum 384 UTF-8 bytes). Only the adapter prepends query_prefix, once per question, even if the user's text begins with similar words.

Sufficient runtime context for each fully formatted input is an operational prerequisite. Recommend 4,096 tokens for the verified local environment. Keep truncate=false and omit request-level context overrides. A provider context rejection fails the batch with ProviderRequestFailed without shortening or retrying. Review any required override with the owner. Context alone requires no reindex when complete inputs and embedding compatibility are preserved. Maximum-length batches and production resource use remain unverified.

## Wire contract and execution

- Send compact UTF-8 JSON to POST /api/embed with model, a string array input and explicit truncate=false. Omit dimensions and context overrides. Use the runtime context and reject overflow. Never shorten input or retry with truncation. Cap the actual serialized body at 24,576 bytes, covering four maximum inputs even with six-byte JSON escapes. Reject overflow locally with AnswerInputTooLarge.
- Require HTTP 200, identity encoding and strict JSON with duplicate keys and nonstandard constants rejected. Cap inventory at 524,288 bytes and embedding responses at 131,072 bytes. Enforce declared and streamed bounds before decoding. Ignore unrelated metadata. Require the exact model and one ordered embedding per input. Each must contain exactly 1,024 finite JSON numbers excluding booleans. Convert to immutable floats. Require positive L2 norm with absolute deviation from one at most 0.001. Reject the entire batch on any violation with ProviderProtocolError. Never repair, reorder or renormalize results.
- The composition owner opens and closes the client and starts one deadline. Inject the client and active controller. Reuse [KM-011 transport policy](05-llm-adapter-and-structured-outputs.md#reliability-and-budget), including phase timeouts, retry eligibility, backoff and Retry-After. Close responses before waiting. Propagate cancellation, close resources and prevent later sends. Deadline expiry raises AnswerDeadlineExceeded.
- The owner configures the controller's count of mandatory first sends. Standalone embedding starts with two (identity GET and embedding POST), four total attempts and 180 seconds. Future v2 starts with three (including final generation), five total attempts and one 180-second deadline shared across clients. KM-018 owns v2 wiring. The adapter identifies only first sends and retries of its own operations.
- Add an optional outstanding count and retry capacity check to the controller. Leave v1 on its existing path by default. Immediately before each actual send charge one attempt, including failed sends. Only the first send of a mandatory operation also decrements outstanding. Retries never decrement it. If generation is unnecessary, end without spending its reserved slot.
- Allow at most two shared transport retries and one final-generation validation retry. Embedding validation failures are terminal. Check the deadline first. For an eligible failure, exhausted transport allowance raises ProviderRequestFailed and a second invalid final answer raises AnswerValidationExhausted. Otherwise require remaining attempts strictly greater than outstanding mandatory sends before backoff or regeneration and again before each retry send. Insufficient capacity raises ProviderBudgetExceeded without further waiting or sending. Two transport retries consume all v2 retry capacity. Terminal HTTP failures raise ProviderRequestFailed.
- Publish only fixed phase/outcome codes, numeric HTTP status, elapsed time, counts and sizes. Suppress raw provider data, model inventory, prompts, vectors, credentials, connection details and exception text using the existing adapter safeguards.

## PostgreSQL provisioning and storage

Use the following image for linux/amd64 development and disposable integration after approval.

```text
pgvector/pgvector:1.0.0-pg17-bookworm@sha256:35519c3e550002c96a1365dbca74da31f128f3fa26000fd69ed86f53c414b389
```

Preserve the Compose service, existing named volume at /var/lib/postgresql/data, loopback binding and healthcheck. Before separately approved development replacement, confirm the intended cluster, backup and restore plan, current schema versions and volume identity. Stop on mismatch. Reuse the existing volume, verify the same cluster and document counts before and after, then follow [connectivity and restart verification](../../README.md#connectivity-and-restart-verification). Never initialize over existing data or remove the volume. Reverting the image alone cannot undo a committed migration.

An administrator provisions km_extensions in each target database before application migrations. Restrict schema CREATE to the administrator. Install vector WITH SCHEMA km_extensions VERSION '1.0.0' when absent. Check pg_extension joined to pg_namespace for the exact version and schema even on rerun. Fail on mismatch. Grant schema USAGE to the migration and application roles. Qualify km_extensions.vector and OPERATOR(km_extensions.<=>) explicitly.

Keep the migration role's isolated application search_path, application schema CREATE and ownership or equivalent rights on documents. Runtime access needs application schema USAGE and table privileges for its actual operations. Grant the index writer SELECT and row-lock rights on documents plus required index-table DML. Document updates need permission to invalidate indexes under the trigger's invoker rights. Neither role requires database CREATE, extension schema CREATE or administrative privileges. Avoid privileged trigger functions.

Add 0002_create_document_chunks.sql through the [existing migration runner](../../README.md#apply-sql-migrations). Verify extension schema and version before DDL. Keep 0001 immutable. The new file and version record commit together. Use regular transactional indexes.

- Add nullable documents.service_name TEXT with no default. Require 1–64 ASCII characters matching [a-z0-9][a-z0-9._-]{0,63} as a full string in Python and PostgreSQL with C collation. Compare exactly. Reject whitespace or uppercase instead of normalizing. Existing rows start NULL and cannot match a service filter. Document a parameterized operator assignment by UUID. Keep this field out of document API input and output.
- document_indexes has document_id UUID primary key referencing documents(id) ON DELETE CASCADE, content_hash TEXT, index_fingerprint TEXT, profile_hash TEXT, chunk_count INTEGER constrained to 1–4096 and indexed_at TIMESTAMPTZ default now(). Require all fields. Validate all hashes as exactly 64 lowercase hexadecimal characters.
- document_chunks has id UUID primary key default gen_random_uuid(), document_id UUID referencing document_indexes(document_id) ON DELETE CASCADE, ordinal INTEGER in 0–4095, context_header TEXT, content TEXT, content_hash TEXT, embedding km_extensions.vector(1024) and stored generated search_vector TSVECTOR. Require all fields, unique (document_id, ordinal), positive vector norm, the same hash format, header at most 128 bytes and body 1–768 bytes. Use octet_length on a UTF-8 database. The writer also enforces nonblank bodies and numerical validation.
- Generate search_vector using to_tsvector with explicit pg_catalog.simple regconfig over header, LF and body. Preserve positions for ts_rank_cd. Add a GIN index on search_vector. The primary and unique keys cover document-scoped lookups. Use bound text parameters cast through text to km_extensions.vector. Exact cosine ordering belongs to KM-017.
- Document and chunk content_hash cover exact original UTF-8 content and exact chunk body respectively. Compute index_fingerprint using the profile serialization rules on the object with keys title, content_hash and profile_hash. Use the entire title. Exclude source_url, timestamps and service_name.

### Consistency contract

An application-schema trigger on documents deletes its index parent in the same transaction whenever title or content actually changes. Use null-safe comparison and schema-safe object resolution independent of the caller's search_path. Cascades remove every old chunk. No-op writes and changes confined to service_name, source_url or timestamps retain the index. Rollback restores the prior state. Deleting a document cascades through both tables.

KM-016 must compute embeddings outside database transactions. Before publishing, lock and reread the document, reject disappeared or changed sources, and recheck the active profile and stored fingerprint. Skip a complete matching index without embedding on the initial check. Concurrent equivalent writers skip redundant publication after locking. Serialize profile transitions operationally. Replace the parent and all children in one transaction, verifying contiguous ordinals, exact count and matching source identity before commit. The count range constraint alone cannot enforce completeness. Readers use one snapshot. Failure rolls back replacement, while an already invalidated source remains unindexed. KM-015 verifies the database guarantees with direct SQL fixtures.

## Accepted Stage 2 evidence and limits

The capability probes at the stated baseline passed on PostgreSQL 17.12, pgvector 1.0.0, asyncpg 0.32.0 and Ollama 0.40.22. Runtime versions identify the verified environment. The image digest, extension contract and model identity above are deliberate compatibility controls. The restricted role used the qualified type and operator. Four vectors round-tripped, a wrong dimension failed with SQLSTATE 22000 and distances ordered as 0, 0.292893, 1, 2.

Eight of eight direct inference requests were used with zero retries. A four-passage batch matched four singletons at cosine 1.0 to nine decimals against a threshold of 0.999. All successful vectors had 1,024 finite components and passed the 0.001 norm tolerance. English and Russian paraphrases ranked their intended passage first. Oversized input at context 512 returned HTTP 400 without embeddings. The existing qwen3:4b-instruct completed normally.

The cold batch took 41.730 s. The warm two-query batch and short generation totaled 4.013 s across separate calls with the overflow probe between them. Both models were resident at the last sample, embedding at reduced context 512 and generation at 4,096. Maximum-length batching, full workflow deadline compliance, concurrent load, peak memory and general retrieval quality remain unverified. The full PostgreSQL suite was not run. The owned container and successful acquisition scratch were removed. Cleanup of an earlier interrupted Docker acquisition directory remains unconfirmed.

## Implementation scope and acceptance

Proposed groups for later implementation are domain retrieval contracts and profile helpers, lazy core settings, Ollama embedding adapter and narrowly shared transport and controller support, Compose and migration 0002, focused backend tests and disposable fixtures, README and .env.example. Keep the existing dependency graph and lockfile.

1. Offline tests exercise both protocols through typed fakes, immutability, bounds, invalid scopes and service keys, stable hash fixtures and compatibility changes. Capture exact query and document bodies with mock transport. Test 1/4/5 inputs, maximal escaping, exact byte limits and overflow, malformed inventories and digest drift, wrong counts, types, dimensions, nonfinite and zero vectors, norm boundaries, encoding and declared/actual response overflow. Verify safe diagnostics, actual sends, retry reservations, deadline expiry, cancellation during GET, POST, response reading and backoff, and response/client closure. Verify existing document, health, v1, OpenAPI and lazy configuration behavior. Run [mandatory verification](../../README.md#local-backend-verification) with both import contracts.
2. With separate Docker approval, run the complete [disposable PostgreSQL suite](../../README.md#postgresql-integration-tests) against the pinned image with explicit test DSN, synthetic credentials and isolated inputs. Provision the extension separately from test schemas. Exercise fresh and populated 0001 upgrades, reruns, missing or mismatched provisioning, restricted CLI and application roles, qualified casts and operator, metadata validation, generated lexemes and GIN, keys and bounds. Check invalidation, no-op updates, rollback, cascade, atomic replacement visibility and competing source updates using two connections. Require zero skips, verified cleanup and no development fallback.
3. Check scoped diff, relative links and documented procedures. Report offline, integration and any live evidence separately. No live rerun is required for KM-015. Before relying on maximum batches, separately authorize a focused adapter check with four maximum formatted inputs if that capability is needed. Development replacement, extension provisioning, migrations and restart checks require explicit operational approval. Follow the [existing extended verification procedures](../../README.md#extended-verification) when applicable.
