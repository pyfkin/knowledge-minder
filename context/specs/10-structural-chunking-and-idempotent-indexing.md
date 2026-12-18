# KM-016 — Structural chunking and idempotent indexing

Stage 2 specification proposed for owner approval. Implementation requires separate approval.

## Scope and governing contracts

Provide explicit indexing of existing documents for the [Knowledge Minder product](../product-spec.md). Follow [AGENTS.md](../../AGENTS.md), the [architecture ADR](../../docs/adr/0001-architecture-and-ai-boundary.md), the [threat model](../../docs/security/threat-model.md), and the approved [KM-015 specification](09-retrieval-contracts-and-postgresql-foundation.md).

Add a pure domain splitter, an indexing service, PostgreSQL persistence for indexing, and a module CLI. Add focused tests and document the CLI in the README during implementation. Preserve the existing dependencies, migrations, import contracts, HTTP and OpenAPI behavior, startup and health independence, and v1 answer workflow. Hybrid retrieval, rank fusion, RAG answer generation, new HTTP endpoints, and HW7 are outside scope.

## Deterministic preprocessing

Use the active profile to select `sections-v1-768-96` and `title-path-v1-128`. Reject unsupported preprocessing versions before inference. Use the existing [text and formatting rules](09-retrieval-contracts-and-postgresql-foundation.md#domain-contracts) and [profile compatibility contract](09-retrieval-contracts-and-postgresql-foundation.md#embedding-identity-and-input). All sizes below count UTF-8 bytes. Unicode text retains its original code points. Apply Python `str.isspace()` for whitespace classification and `str.strip()` for blank detection.

### Sections, blocks, and fresh spans

1. Scan physical lines in source order. Recognize LF, CRLF, and lone CR as line endings, with CRLF treated as one delimiter. Keep the original delimiter attached to its line for structural splits. A final unterminated line participates normally. Fallback may split at code-point boundaries within a delimiter if necessary. Preserve the original characters in emitted spans.
2. Outside fences, an ATX heading starts a section at the start of its line. Recognize zero to three leading ASCII spaces and one to six consecutive `#` followed by ASCII space, tab, or end of line. For the label, remove the opening marks and any terminal run of `#` preceded by space or tab, ignoring trailing ASCII spaces or tabs. Trim the label. Remove heading levels greater than or equal to the new level and then record the new label at its level, including an empty label. The original heading line belongs to the new section. The preamble starts with an empty heading path.
3. Recognize fence openers outside fences with zero to three leading ASCII spaces and a run of at least three backticks or tildes. A backtick opener's remaining text must contain no backtick. A closer has zero to three leading ASCII spaces, the same marker repeated at least as many times as in the opener, and only ASCII spaces or tabs afterward. Treat the opener through the closer, or through end of input for an unclosed fence, as one block. Ignore heading syntax inside the fence. Other Markdown syntax receives ordinary text handling.
4. Within each section, use each fenced block as a unit and split the surrounding text into blocks at blank lines. After a nonblank run, attach consecutive blank lines to the preceding block. A leading blank run is its own block. Keep delimiters in all units. Recursively split each unit over 768 bytes into progressively finer units. For an oversized block use its physical lines, for an oversized line use maximal whitespace and non-whitespace runs, and for an oversized run use the longest successive whole-code-point prefixes of at most 768 bytes. A fitting unit remains whole. Greedily pack consecutive resulting units left to right, flushing the current span when adding the next unit would exceed 768 bytes. Flush again at section end.
5. These packed spans are fresh content. Drop a span only if it is blank. Assign emitted chunks contiguous ordinals starting at zero. Fail the document before any embedding if it yields zero chunks or more than 4,096. Every non-whitespace source character must appear in fresh content exactly once and in source order. Retained fresh spans are contiguous slices of the original source.

### Overlap and contextual headers

For each retained fresh span, prepend the longest whole-code-point suffix of the immediately preceding fresh span in the same section that fits both the 96-byte overlap limit and the remaining room under 768 bytes. A dropped blank span breaks adjacency. Use no separator and give fresh content priority. The first span in a section has zero overlap. Take the suffix from fresh content only, so a prefix copied into one chunk cannot propagate into the next. The result is the stored body, including overlap.

Build the header from the document title followed by the current nonempty heading labels in increasing level order. Collapse each component's whitespace runs to one ASCII space and omit empty components. Join with ` / `, then keep the longest whole-code-point prefix of at most 128 bytes. Preserve the resulting prefix exactly, including any partial trailing separator. Title-first truncation can omit deeper labels. Pass the header and body once to the profile's existing document formatter. Hash the exact stored body, including overlap. Use the original document content and full title for document identity as specified in [KM-015 storage](09-retrieval-contracts-and-postgresql-foundation.md#postgresql-provisioning-and-storage).

### Golden fixtures

Escapes below denote literal characters after decoding. `x × n` means repeat the indicated literal exactly `n` times. Expected outputs are ordered `(header, body)` pairs with consecutive ordinals.

| Title and source | Expected result |
|---|---|
| Title `"  Guide\tA  "`, source `"Intro\r\n\r\n# Main ###\r\ntext\r\n### Deep\r\nmore\r\n## Next\r\nlast"` | `("Guide A", "Intro\r\n\r\n")`, `("Guide A / Main", "# Main ###\r\ntext\r\n")`, `("Guide A / Main / Deep", "### Deep\r\nmore\r\n")`, `("Guide A / Main / Next", "## Next\r\nlast")` |
| Title `"T"`, source `"# Outer\n~~~md\n# literal\n~~\n## still literal\n~~~~\n## Child\ntext"` | `("T / Outer", "# Outer\n~~~md\n# literal\n~~\n## still literal\n~~~~\n")`, `("T / Outer / Child", "## Child\ntext")` |
| Title `"T"`, source `("é" × 384) + "🙂"` | `("T", "é" × 384)`, then `("T", ("é" × 48) + "🙂")`. Fresh sizes are 768 and 4 bytes. Overlap is 96 bytes. |
| Title `"T"`, source `("a" × 700) + "\n\n" + ("b" × 700) + "\n\n" + "end"` | `("T", ("a" × 700) + "\n\n")`, then `("T", ("a" × 61) + "\n\n" + ("b" × 700) + "\n\nend")`. The second fresh span is 705 bytes and gets 63 overlap bytes. |
| Title `"T"`, source `("a" × 700) + "\n\n" + ("b" × 20) + "\n\n" + ("c" × 760)` | Fresh spans are the first two blocks together (724 bytes) and the last block (760 bytes). The second body is `("b" × 6) + "\n\n" + ("c" × 760)`. |
| Title `("a" × 126) + "界"`, source `"# H\nbody"` | One header of `"a" × 126`, original source as body. The next code point would exceed 128 bytes. |
| Title `"T"`, source `"x" × (768 × 4096)` | Exactly 4,096 chunks, each with a 768-byte fresh body and zero overlap. Appending one more `"x"` fails before inference. |
| Title `"T"`, source `" \t\r\n"` | Zero chunks. Fail before inference. |

Additional fixtures must cover an empty heading, an unclosed fence, exact 128-byte headers, overlap reduced at a multibyte boundary, and blank-span omission between retained spans. Assert exact formatted input as well as exact header and body bytes.

## Indexing service and persistence

- **Completeness** means a parent exists and its actual child ordinals are exactly `0..chunk_count-1`. The existing unique ordinal constraint makes actual count and ordinal bounds sufficient to check this. **Identity** means stored document content hash, profile hash, and canonical fingerprint match the expected values. **Freshness** means the index represents the current title and content for the active profile. It is maintained by source revalidation and the KM-015 trigger. Completeness and identity checks do not audit chunk bodies, generated search data, or vector semantics.
- Read the source and index status from one consistent snapshot. Return a failure for a missing source and skip inference and writes for a complete match. Otherwise prepare and validate the chunk set. Use the existing connection lifecycle and release the initial read connection before inference.
- Submit sequential, ordered batches of up to four formatted inputs using [`EmbeddingPort`](09-retrieval-contracts-and-postgresql-foundation.md#domain-contracts) with `purpose="document"`. Associate results by position. Reject wrong counts, dimensions, nonfinite components, or invalid norms under the existing numerical contract. Do not repair vectors. The CLI composition uses a fresh standalone controller for each batch, with four HTTP sends, two mandatory first sends, and 180 seconds, under the [KM-015 execution policy](09-retrieval-contracts-and-postgresql-foundation.md#wire-contract-and-execution). There is no document-wide deadline, parallelism, or background processing.
- Once every batch succeeds, begin a publication transaction. Lock the document row and reread it, then reject a missing row or any difference in exact title or content from the embedded snapshot. Metadata changes alone do not reject publication. Confirm that the prepared profile still matches the active profile and recheck the committed index identity and completeness under the row lock. If an equivalent writer finished first, return skipped. Duplicate inference is acceptable. Follow the existing operational procedure for profile transitions.
- Otherwise replace the parent and all children in the same transaction. Use bound parameters and the KM-015 qualified vector cast. Verify the inserted parent metadata and exact child count and contiguous ordinals before commit. Rely on [KM-015 invalidation and cascade semantics](09-retrieval-contracts-and-postgresql-foundation.md#consistency-contract) for later source changes or deletion. Readers using one snapshot see a complete old or new index when replacing a committed index. A write failure rolls back replacement. A source previously invalidated by a committed change remains unindexed if publication fails.
- Any preprocessing or embedding failure stops that document before publication. A missing or changed source under lock is a document failure with no automatic replay. On cancellation propagate cancellation, close owned resources, and stop further document processing and sends. A lost commit acknowledgement is a failed attempt with uncertain outcome. Rerunning the command checks committed state and skips a complete matching index.

## CLI contract

From `backend/` with the existing backend environment, run exactly one mode:

```text
python -m app.index_documents --document-id UUID
python -m app.index_documents --all
```

- Validate the mutually exclusive modes and UUID before database or provider access. Usage errors exit 2. `--all` captures the UUID list once, in ascending UUID order, and indexes it sequentially. Documents added afterward are eligible on the next run. A listed document deleted before processing is a document failure. An empty list succeeds.
- Use existing database and lazy embedding settings. Open the embedding client only if a batch is needed. The command owns cleanup. It does not run migrations or assign service names. Required grants and provisioning follow [KM-015](09-retrieval-contracts-and-postgresql-foundation.md#postgresql-provisioning-and-storage).
- Continue after document-level failures in `--all`. A command-level failure, such as invalid configuration or failure to enumerate documents, stops the command. Report indexed, skipped, and failed counts with fixed reason codes where applicable. Exit 0 when all selected documents were indexed or skipped, and 1 on any document or command failure. Interruption terminates processing and exits nonzero. Keep document IDs, text, provider payloads, vectors, credentials, DSNs, and raw exception text out of diagnostics.

## Acceptance and verification

| Area | Acceptance evidence |
|---|---|
| Preprocessing and identity | Golden fixtures plus focused offline cases for structural boundaries, byte caps, overlap from fresh content only, nonblank source coverage, stable hashes, and the full-title fingerprint. Test that changes beyond the displayed title prefix still change identity. |
| Service and CLI | Use fake ports or mock transport to verify a matching complete index makes zero embedding calls, batches preserve order and use fresh budgets, and an invalid result or later batch failure prevents publication. Cover lazy client ownership, cancellation and closure, invalid CLI usage, empty selection, mixed outcomes, and diagnostics. |
| PostgreSQL publication | Exercise the actual indexing writer against isolated PostgreSQL with fake embeddings. Check incomplete and mismatched indexes rebuild, idempotent reruns preserve child IDs and `indexed_at`, restricted-role writes work, and later-batch failure leaves committed state intact. Use synchronized connections to check replacement visibility, rollback after a child write fails, equivalent writers, source edits and deletion during embedding, and metadata-only changes. Verify trigger invalidation after publication. |
| Regressions and documentation | Run the [mandatory offline backend verification](../../README.md#local-backend-verification), including both import contracts. Run the [disposable PostgreSQL suite](../../README.md#postgresql-integration-tests) under separate operational authorization with explicit `KM_TEST_POSTGRES_DSN`, zero skips, no development fallback, and verified cleanup. Verify the scoped diff, relative links, and CLI instructions. Report actual results for each check. |

Live inference is outside the required acceptance evidence. The [KM-015 runtime evidence and limitations](09-retrieval-contracts-and-postgresql-foundation.md#accepted-stage-2-evidence-and-limits) still apply, including unverified maximum-length batches.
