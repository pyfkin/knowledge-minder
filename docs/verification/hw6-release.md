# Homework 6 release verification

The approved [KM-019 specification](../../context/specs/13-integrated-demonstration-and-release-verification.md) defines the campaign and acceptance criteria. The local merge base of the feature branch and `origin/main` is `9dfb3aba3f90fcc4b545850c278404ae370e4086`. The reviewed execution candidate combines `f35f70cd9acc396cdb3e2ff0af4ada3111bfda85` with the focused HW6 corrections. The final publication commit and hosted CI result are pending.

## Reproduction and provenance

The single authorized run took place on 2026-12-18. The digest-pinned review package retains the exact PowerShell runbook, observer, campaign driver, candidate diff and execution archive. The runbook verifies a separately approved manifest and every listed artifact before extracting the archive. Reproduction requires separately authorized execution.

| Retained item | SHA-256 |
|---|---|
| Reviewed `manifest.csv` | `125cb8dd977ce5b084ea5dd2f881e6b37b45a5afd786edf8a8e2f53e1a49372f` |
| Reviewed `candidate.diff` | `825a0ec402aa2d940e77ed643ebd8b8d4af7e5c7445ec0e2fd7f0479ff050495` |
| `candidate-source.zip`, retained as `application.zip` in the run | `fdf4626fa22314a323be017b01b002d58c05fcbb4d2cc0287166f5a23b7f2310` |
| Live `campaign.jsonl` | `ee25055a04d93b9cd730cde16e29cdaa159411d09b36f24f9a46eb6c231cf544` |
| Live `host-observations.jsonl` | `535a167c6b03dafb1be79bf174be63721e1df3e9cae3992dbde158941b230714` |

The local review directory is `%TEMP%/km019-stage3-review-b660c95`. Run evidence is in its `live-79acd3c8835c42118f2c80461ea86084` subdirectory. The record below preserves the corpus, commands at the application boundary and the relevant live transcript so readers can evaluate the example without access to the local directory.

Final integrity verification matched all 38 runtime files in the retained ZIP against the working-tree implementation. The extracted run directory currently exposes 23 of those files, all byte-identical to the ZIP. Use the complete pinned ZIP for replay.

1. Use the reviewed dotenv-free execution archive and Python 3.14.10. Start disposable PostgreSQL from the [pinned image](../../README.md#provision-postgresql-for-retrieval), provision the extension, apply the existing migrations and verify restricted-role access. The campaign verified PostgreSQL 17.12 and pgvector 1.0.0. It used the existing Uvicorn application and numeric loopback endpoints. The owner confirmed Docker Desktop 4.103.0, Engine 29.10.2, Ollama 0.40.22, configured context of 4,096 tokens, and initially unloaded models. Effective per-model context and residency were unmeasured.
2. Use the single counted inventory preflight. It confirmed `qwen3-embedding:0.6b-q8_0` at Q8_0 with digest `ac6da0dfba84a81fdbfbaf330198c33cd77c4cdfc53e8bc50eb581914a15621d` and `qwen3:4b-instruct` with digest `0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0`. The active profile hash was `1e2f1264bf75726b8c9b478145630d0555779e4bbde7c04d8f75b14f318f8434`.
3. Create A–C via `POST /api/v1/documents` in the order below. Set service keys using bound operator SQL. From the backend environment, run `python -m app.index_documents --document-id UUID` for each returned ID, then repeat once per ID to check publication stability. The first pass produced 2, 1 and 1 chunks and used six provider sends. The repeat produced three skips, preserved chunk IDs and publication metadata, and used zero sends.
4. Set `RAG_ALLOWED_DOCUMENT_IDS` to the three UUIDs and send each [frozen E1–E6 question](../../context/specs/13-integrated-demonstration-and-release-verification.md#frozen-corpus-and-evaluation) exactly once in order to `POST /api/v2/answers` with its service key and the A–C UUID list. Use the reviewed observer to record channel order, fused output, disclosure, provider sends and SSE.

| Document | Exact title | Service |
|---|---|---|
| A | Atlas recovery guide | `atlas` |
| B | Atlas incident reference | `atlas` |
| C | Boreal incident reference | `boreal` |

Bodies are UTF-8 with LF separators and no final newline.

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

## Live outcomes

| Scenario | Engineering behavior | Model-quality outcome | Sends | Terminal receipt |
|---|---|---|---:|---:|
| E1 | A0 ranked first semantically, lexical was empty, and the expected final was missing. | Both generation attempts failed validation. Owner accepted the incomplete observation. | 4 | 14.697 s |
| E2 | B0 led both channels and fusion. The final citation resolved to B0. | Passed. The answer explained the stale lock and the required action. | 4 | 11.326 s |
| E3 | Both channels and fusion matched expectations. The expected final was missing. | Both generation attempts failed validation. Owner accepted the incomplete observation. | 4 | 12.249 s |
| E4 | Scope and citation checks passed. | Passed. The answer stated 14 days and cited A1. | 3 | 3.799 s |
| E5 | The structured abstention passed with empty citations. | Passed. The model identified missing pricing information. | 3 | 2.840 s |
| E6 | Both channels were empty. Fixed local abstention, zero generation sends. | Not applicable. | 2 | 0.082 s |

E1 and E3 terminated with `answer_validation_failed`. The ledger does not retain rejected drafts, so their specific defects and factual support are unknown. The campaign completed with exit 0. It used **27 of 42 authorized sends** against 24 expected. Inventory preflight used one send, initial indexing six, reindex zero, and E1–E6 twenty. E1, E2 and E3 each used one generation validation retry. Across all phases there were 10 inventory, 9 embedding and 8 generation sends.

### Mandatory E2 example

Request `ZXQ742` with service `atlas`. A0 is Recovery, A1 is Retention, and B0 is the Atlas Incident codes chunk. C0 was outside the requested service.

| Chunk | Actual chunk ID | Semantic rank | Lexical rank | Fused rank and RRF score | Disclosed | Cited |
|---|---|---:|---:|---|---|---|
| B0 | `913fb482-05c3-4c04-bbf4-7b5a89ff9d60` | 1 | 1 | 1 · 0.03278688524590164 | Both attempts | Yes |
| A0 | `34d49f4d-0322-4fb9-ae8c-091a42e973c6` | 2 | — | 2 · 0.016129032258064516 | Both attempts | — |
| A1 | `deeb8417-cb41-492e-972b-8a892ea8736f` | 3 | — | 3 · 0.015873015873015872 | Both attempts | — |

Both generation requests disclosed the listed chunks in fused order with evidence SHA-256 `6a465d039e9704419f748aaafe654079fec90133904e4744e006daf429cb6498`. The Boreal distractor was absent from both channels and the disclosed set.

> ZXQ742 means the snapshot lock is stale. Clear the lock before recovery.

The final citation pairs B0 with document `efef3ce7-db55-4d2d-8af5-0212df82a695`. The cited chunk explicitly states the diagnosis and corrective action. **Mandatory supported-answer criterion passed.**

### Timings and cleanup

Inventory took 0.180 s. Indexing A–C took 3.528 s, 0.101 s and 0.107 s. Initial SSE progress arrived in 4.2–8.8 ms. E2 reached generation progress at 78.8 ms, and its generation sends took 6.962 s and 4.276 s to response headers. Client measurements end at receipt of the terminal event, including any retry. These timings describe one sequential local synthetic run without measurements of throughput, peak resource use or production behavior.

The ledger confirms final health, Uvicorn shutdown and removal of the owned PostgreSQL container and its temporary storage. The Docker lookup for run label `km019-da7265be3be348c1be4226b31b927c76` returned no matching container.

## Verification and release status

- Independent HW6 review and focused HW6-01–05 re-review were approved. The corrected candidate passed the mandatory backend verifier with 719 passed, 25 PostgreSQL tests deselected, 400 passing Hypothesis examples, and all static gates and import contracts passing. The pinned temporary package passed 13 focused offline tests.
- The accepted 25 PostgreSQL integration tests remain applicable to the unchanged database implementation. The live campaign additionally verified effective restricted-role grants. The accepted v1 OpenAPI comparison remains applicable because the corrections and release documentation leave its routes and schemas intact.
- Explicit indexing remains the approved lifecycle. Edits invalidate stale chunks and a subsequent explicit indexing command rebuilds them. The accepted integration coverage establishes publication, invalidation and cascade deletion. Live evidence covers initial publication and idempotent reindexing.
- The owner authorized the existing domain, database, adapters and services layout in place of the literal assignment layout, the typed `SearchQuery` and `RetrievedChunk` fields including `limit`, and `backend/verify.py` as the offline entry point. Formal mentor acceptance and rubric equivalence are unconfirmed.
- Extended SAST used the approved isolated Ruff security scan with inline suppressions disabled. Ruff exited 1 with 672 `S101` diagnostics, all ordinary assertions under `backend/tests`. Review disposition passed with zero application diagnostics and zero other test diagnostics.
- The full-range secret-pattern review covered the base-to-working-tree diff, staged and unstaged layers, all nine intermediate commits individually, and this new release record in full. All four synthetic detection checks passed without printing matched values. The 13 matches, including repeats across layers, were model token-count fields. No credential finding remained. The review covers the selected PR range and candidate files.
- R-04 remains **UNRESOLVED**. The historical SCA result did not establish exact audited dependency coverage or response completeness. Hosted CI and publication are pending.
