# KM-019 — Integrated Demonstration & Release Verification

Stage 2 proposal for owner approval. Temporary demonstration artifacts and exact operating commands require separate operational review before execution.

## Requirements and scope

Use `feature/hybrid-rag` at `b660c95`, with `9dfb3ab` as the pre-HW6 comparison base. The local mentor HW6 assignment governs the deliverables and grading criteria. The [product specification](../product-spec.md) and approved [storage and embedding](09-retrieval-contracts-and-postgresql-foundation.md), [indexing](10-structural-chunking-and-idempotent-indexing.md), [retrieval](11-hybrid-retrieval-and-rank-fusion.md) and [answer](12-grounded-rag-answers-and-sse.md) specifications govern the implementation under review.

| HW6 requirement | Release evidence |
|---|---|
| Domain ports and isolated implementation | Verify `RetrieverPort` and `EmbeddingPort`, the typed search and chunk contracts, and both Import Linter contracts. |
| Structural chunking, content hashes and index lifecycle | Show section-based chunks and contextual headers, SHA-256 identity and an idempotent rerun. Cite integration evidence for index invalidation on source edits, rebuilding on subsequent explicit indexing and cascade deletion of stale chunks, including their lexical and vector data. |
| Hybrid retrieval and filtering | Verify PostgreSQL FTS with `ts_rank_cd`, parameterized `plainto_tsquery`, exact cosine distance, RRF and service and authorized-document predicates before either channel's limit. Identify the active-profile predicate separately. Cite automated evidence for FTS punctuation handling. |
| Grounding and indirect prompt injection | Verify that system instructions tell the model to treat the separately serialized evidence as untrusted data. Cite automated evidence for rejection of invented or undisclosed chunk IDs and empty-result abstention. Report the implemented controls without claiming general injection immunity. |
| Offline checks and PR demonstration | Report accepted and current automated checks. The PR must include a real log or screenshot of the exact-code hybrid search and a supported answer containing actual chunk citations. |

Record the owner-authorized deviations in the release evidence. The repository uses the existing `domain`, `database`, `adapters` and `services` packages instead of the assignment's literal `infrastructure/retrieval/` layout. `SearchQuery.limit` and typed scope fields, plus the typed `RetrievedChunk` source and context fields, preserve the approved contracts. The project uses [backend/verify.py](../../backend/verify.py) in place of the named Make or npm commands. These are owner dispositions. Mentor acceptance and rubric equivalence remain unconfirmed.

This stage creates this specification only. Later tracked work is limited to [README.md](../../README.md) and the planned `docs/verification/hw6-release.md`. Keep production architecture, public API contracts, dependencies and CI infrastructure unchanged. A confirmed implementation blocker requires separate owner resolution. KM-015 through KM-018 remain accepted. HW7, frontend, additional document-management APIs, agents, MCP and unrelated refactoring are outside scope.

## Frozen corpus and evaluation

Create these documents through `POST /api/v1/documents` in A–C order. Use the exact titles and UTF-8 bodies with LF line separators and no final newline. Assign services with parameterized operator SQL. Expect four chunks with zero-based ordinals within each document.

| Document | Exact title | Service | Sections in ordinal order |
|---|---|---|---|
| A | Atlas recovery guide | `atlas` | Recovery, Retention |
| B | Atlas incident reference | `atlas` | Incident codes |
| C | Boreal incident reference | `boreal` | Incident codes |

**A**

```text
# Recovery
After an outage, restore the latest snapshot and restart the worker.

# Retention
Snapshots are retained for 14 days.
```

**B**

```text
# Incident codes
ZXQ742 means the snapshot lock is stale. Clear the lock before recovery.
```

**C**

```text
# Incident codes
ZXQ742 requires rotating the access token. Snapshots are retained for 90 days.
```

Allowlist all three generated UUIDs through `RAG_ALLOWED_DOCUMENT_IDS` and supply them in A–C order in every request to `POST /api/v2/answers`. Execute E1–E6 sequentially once. C is authorized for the caller and excluded by the service predicate.

| ID | Exact question | Service | Engineering expectation | Quality target |
|---|---|---|---|---|
| E1 | How do I bring the background process back after a failure? | `atlas` | Semantic candidates and an empty lexical channel under the lexical conjunction | A's Recovery chunk ranks first semantically. The answer cites it and describes snapshot restoration and worker restart. |
| E2 | ZXQ742 | `atlas` | B is the sole lexical match. Both channels contribute to B's fused score. C is excluded. | The answer identifies the stale snapshot lock and cites B's actual disclosed chunk. **Mandatory live PR example.** |
| E3 | snapshot recovery | `atlas` | A's Recovery chunk and B occur in both channels. Verify their lexical contributions, fusion and deduplication. | The answer describes recovery and the stale-lock prerequisite where applicable, with supporting citations. |
| E4 | How long are snapshots kept? | `atlas` | C is absent from both channels and the disclosed evidence. Verify citation membership and document association. | The answer states 14 days and cites A's Retention chunk. |
| E5 | What is the monthly subscription price? | `atlas` | Semantic retrieval yields eligible chunks. Observe generation and enforce the structured result contract. | The model abstains with no citations and identifies the missing pricing information. |
| E6 | ZXQ742 | `orion` | Both channels and fusion are empty. Emit `preparing`, `retrieving`, and the fixed local abstention in `final` with empty citations and zero generation sends. | Not applicable. |

Independently recompute RRF with one-based ranks and `1 / (60 + rank)` per channel. Sort by descending total, ascending best channel rank and ascending chunk UUID, then take up to three. Check eligible scope, exact order and deduplication. Check that transmitted evidence consists of whole eligible chunks selected under the existing body limit, and that generation retries use identical evidence. Validate each citation's membership in the evidence supplied to generation and its source association. Verify SSE order and the terminal payload. EOF without a complete terminal frame is incomplete.

Record engineering and quality outcomes per scenario as pass, fail, inconclusive or not applicable, with reasons and unexecuted cases identified explicitly. Independently assess the support for each substantive claim. A rejected invalid completion can demonstrate enforcement while leaving the expected answer incomplete. E2 requires a supported cited answer in the live transcript. A terminal error or unsupported answer leaves the mandatory HW6 deliverable incomplete. Report rank, answer quality and timing for these examples only. This corpus supports no comparative retrieval superiority claim, general benchmark, production capacity estimate or latency threshold.

## Operations, observation and budget

Use a reviewed isolated execution copy without the repository dotenv or real credentials. Use the existing backend environment, explicit synthetic settings and loopback endpoints. Provision a separately identifiable disposable PostgreSQL 17.12 instance using the [pinned pgvector 1.0.0 image and provisioning procedure](../../README.md#provision-postgresql-for-retrieval) plus the existing migrations. Verify instance identity, extension version and effective privileges before fixture writes or inference. Confirm actual required privileges from the committed SQL and restricted-role checks before correcting README guidance. Retrieval reads `documents`, `document_indexes` and `document_chunks` and uses the extension operator and cast.

Use the approved local `qwen3-embedding:0.6b-q8_0` model at Q8_0 and digest `ac6da0dfba84a81fdbfbaf330198c33cd77c4cdfc53e8bc50eb581914a15621d`, and `qwen3:4b-instruct` at approved model ID `0edcdef34593`. Confirm identities with one local inventory check before the workload. Record actual Ollama version and available context. Ollama 0.40.22 is the documented verified target. Use the existing profile, default 3,584-byte generation request limit, provider policies and 180-second work deadlines.

Create and tag A–C, then index each explicit UUID with the existing CLI. The committed splitter produces 2, 1 and 1 chunks, respectively. Batching up to four inputs per document therefore gives one batch per document. After confirming complete indexes, rerun indexing once per UUID without source or profile changes. Require three skips, unchanged chunk IDs and publication metadata, and zero provider sends. Before live use, confirm the frozen chunk boundaries and evidence fitting offline with synthetic UUIDs and the existing serializer. Execute the live requests through Uvicorn and a streaming HTTP client. Check health and verify cleanup of the approved disposable resources.

| Operation | First sends on the expected path | Expected without retries | Maximum on the specified path |
|---|---|---:|---:|
| Preflight inventory | One GET | 1 | 1 |
| Initial indexing, three batches | Inventory GET and embedding POST per batch | 6 | 12 |
| Idempotent reindex, three skips | None | 0 | 0 |
| E1–E5 | Inventory GET, query embedding POST and generation POST per request | 15 | 25 |
| E6 | Inventory GET and query embedding POST | 2 | 4 |
| **Campaign total** | | **24** | **42** |

The workload accounts for 23 expected and 41 maximum sends before preflight. Each indexing batch reserves two mandatory first sends and allows four attempts, including up to two transport retries. Each v2 request reserves three first sends and allows five attempts shared across both clients. E1–E5 have two extra slots for transport retries and at most one final-validation retry within those same slots. E6 leaves the generation reservation unused and can spend only its two transport retries on the expected path. The generic controller permits a fifth send if E6 reaches generation. Treat that as a contract failure and stop on detection. Count attempted sends even when no response arrives.

Use small, directly reviewable temporary wrappers around `CandidateReader.read` and `HybridRetriever.retrieve` to capture actual ordered channel IDs and fused IDs and scores from the same request. At the existing HTTP client send boundary in the CLI and server, record provider operation, attempt count and monotonic duration. Derive generation request size, disclosed chunk IDs and evidence identity from the already serialized outgoing body in memory. Resolve synthetic text through the frozen chunk map. The original code owns response reading, streaming, retries, deadlines, cancellation and cleanup. Delegate every wrapped call exactly once, preserve results and exceptions, and observe only already available values. Verify this offline with synthetic inputs. Stop preparation if accurate observation requires substantial instrumentation, lifecycle changes or additional retrieval or provider calls.

Record tested commit, reproduction commands, corpus and chunk map, model identities, profile hash, environment and role setup, channel ranks, fused scores, disclosed evidence, SSE events and terminal payloads, citation assessment and provider attempts. Measure indexing duration, provider durations, and client-observed times to first progress, generation progress when emitted and terminal frame. Record available model residency, context and resource observations from existing tooling, plus measurement limits. Keep credentials, DSNs, vectors, unrestricted provider payloads and raw exception text out of evidence.

Obtain separate operational approval for the exact observer source and commands, isolated copy, disposable database operations and verified cleanup, model inventory and live workload, and retained evidence. Missing images, models, runtimes or dependencies require separate acquisition approval. Stop on identity or isolation mismatch, authorization leakage, unexpected external access, unsafe diagnostics, observer interference or an execution-boundary violation. Preserve partial evidence and identify remaining unexecuted cases. Reruns and expanded live diagnostics require separate authorization.

## Independent review and release acceptance

1. Review the complete HW6 change set from `9dfb3ab` through the candidate, including intermediate commits and staged, unstaged or untracked candidate changes. Prioritize deferred KM-017 and KM-018 review of scope before I/O, SQL snapshots and pre-filtering, FTS safety, RRF, whole-chunk evidence fitting, citation resolution, shared provider budgets, cancellation, SSE and v1 compatibility. Check cross-component integration, permissions, safe diagnostics and regressions. Reuse applicable KM-015 and KM-016 independent review evidence with candidate provenance. Investigate gaps and later interactions directly. Resolve blocking findings and review the temporary observer before the live campaign. Review resulting evidence and release claims after execution.
2. Reuse accepted `b660c95` evidence when relevant inputs remain unchanged. The reported results are 715 offline tests passed with 25 PostgreSQL tests deselected, 25 PostgreSQL integration tests passed, 400 passing Hypothesis examples, static gates passed and existing v1 OpenAPI contracts preserved. Reuse the local verifier result for documentation-only changes. When an approved correction changes relevant inputs, rerun affected checks and verify any affected OpenAPI contracts. Rerun PostgreSQL only when affected, against an isolated instance with explicit test configuration, zero skips and verified cleanup. Verify relative links, reproduction instructions and release claims. Run the existing extended SAST and full PR secret-pattern procedures for the HW6 candidate and commit range. Carry forward unresolved SCA limitation R-04.
3. Prepare the PR from `feature/hybrid-rag` to `main`. Include the real E2 log or screenshot showing the exact code, both retrieval channels and their fused result, plus the supported answer with its actual chunk citation. Attach or link the full reproduction procedure, per-scenario evidence, tested and reviewed commit identities, findings and dispositions, reused and current verification, the disclosed literal assignment deviations and known limitations. Ensure mentor access for a private repository. Obtain authorization before publication. Verify the actual hosted Ubuntu workflow result for the final PR candidate using the existing CI workflow.
4. Require the mandatory live E2 artifact, applicable engineering checks passing, all planned observations accounted for, blocking review findings resolved and hosted CI passing. Obtain explicit owner disposition of other quality failures or incomplete observations and owner acceptance before merge. A missing mandatory live example remains an incomplete HW6 deliverable.
