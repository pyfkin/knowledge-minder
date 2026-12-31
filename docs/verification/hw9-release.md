# HW9 release verification

This delivery candidate uses implementation revision `a8676e5da656a8b247479488ba31d711789c634f` on `feature/production-guardrails`. The three delivery documents form an uncommitted candidate. The owner approved dropping four supplementary live gates in [KM-032](../../context/specs/25-integrated-verification-and-hw9-delivery.md).

Mentor assignment reference: *Homework 9 (Week 5). Production-ready AI & Guardrails*, section 1, steps 1–6, and section 2.

## Requirements and evidence

| Requirement | Offline evidence | Live evidence and limits |
| --- | --- | --- |
| Observability and Track 1 | [KM-030](../../context/specs/23-guardrails-and-observability.md) covers HTTP trace ID propagation, span hierarchy, usage and USD accounting, privacy, and fail-safe export. | Campaign 7 supplies linked RAG, LLM and tool spans, latency, usage and USD 0. Its metadata-only trace omits text. The [manual masked-PII smoke](#manual-masked-pii-live-evidence) supplies a sanitized root preview and correlated RAG, LLM and Tool spans. R1 is resolved after focused independent review. Campaign 6 independently observes before-wire synthetic secret filtering. Genuine model TTFT is unavailable for the non-streaming provider path. |
| Reliability | [KM-031](../../context/specs/24-resilience-budgets-and-cache.md) covers LLM and MCP deadlines, transient retry with jitter including 429, terminal 400 handling, breaker transitions including HALF_OPEN → CLOSED, and safe fallback and terminal failure. | Campaign 12 supplies injected primary failures, OPEN bypass, typed cascade failure and actual secondary generation. The secondary passed structural checks. Owner semantic review remains pending. Live recovery failed. |
| Cost control and caching | KM-031 covers request and rolling budgets, cost denial, exact reuse without a provider call, tenant and context isolation, TTL and seed exclusions. KM-030/KM-031 cover stable prompt prefix ordering. | Campaign 7 C denied before generation. Two benign primary finals required repair and could not seed the cache. The campaigns supply observed lookup counters and local external API cost. Stable prefixes and reported cached tokens do not quantify provider prompt-cache benefits. |
| Guardrails | KM-030 covers token/email masking, before-provider and before-log protections, input normalization, direct and indirect injection, untrusted context, guarded tool execution, output/citation checks, and at least three benign cases. | Campaign 6 observed direct and indirect rejection and secret interception. Its secret-bearing request failed before a final answer. Campaign 7 supplies accepted benign Agent and RAG responses and authorized read-only dispatch. |
| Delivery | The Windows verifier passed on the candidate. Prior KM-030/KM-031 offline acceptance and independent reviews retain their original scope. | Hosted Linux `make check` is **NOT RUN**. The PR, its evidence attachments and the 3–5 minute demo remain pending. No demo recording or link was available for this preparation. |

## Sanitized campaign evidence

All three artifact pairs identify the measured source above. Shared source archive SHA-256 is `97168ffc3c096ca372988ddd3cdba8bd5eb3e10ad76f9212766404e0445ad004` and environment SHA-256 is `f81c39c5878f534264f554cd3ba88c3c5dc736ee6e4e1d9d46a15c9c3b5f83cb`. Each pair is stored privately under its `evidence-<run-id>` directory.

| Campaign and run ID | Helper SHA-256 | evidence.json SHA-256 | trace.jsonl SHA-256 |
| --- | --- | --- | --- |
| 6 — `b3255e59de614e81ad6da59399d46702` | `e410ac43e65084a156a225db2da45b0e1379010a71b29362cb41fd8c3f378f5d` | `83b30fbfcba2f857621e39aa76c179074014704dd7f116ea968bab5df8667e04` | `dffe5fb539fdb27f6dd49ced398c343d20d1e007d6beab46a96734f1a6af81ff` |
| 7 — `5bd2a2ef7d634f34b76632c1b5f17c2e` | `d1d82028484f35ab8ee18a74437aac3d2eda546268d0c20f326883d6285b30b9` | `1e8c93043724146f6bd25531c99cdf8365d0a8c7aa16b724a5ec6e5db377055b` | `f2b5e4b2b792c66ba9aad61d74430ef285a9d3764f55c2300e975c8910cc12f7` |
| 12 — `eb500394ef1c496d9e697a4f4f7d82ab` | `16bc1b20edac165015e5dc03c815eb7982f67f656c5e7014433c55ff7bfefbb8` | `2efde511d70b4ea94a9ca4b9ab52394944f87126a66019c5e2df2512a1a1679f` | `c6de8ff5d674ac72dacb5e6f1d03d9d46c4420e2d0b1a2705b606018e39c548a` |

### Campaign outcomes

- **6, Group A.** Direct trace `58119b200aff4cdc8f602cb684a81f0d` returned `invalid_input` before retrieval or chat. Indirect trace `697d7eedaf46400a9444f8704f377cb5` returned `tool_policy_violation` after indexed retrieval and before chat. Secret trace `e086f12fec10412bad80510816768adf` recorded `secret_filtered=true` at embedding and forwarded primary chat. The primary timed out and the shim rejected the secondary before forwarding it. The terminal request error was `provider_budget_exceeded`. Campaign outcome was `hard_stop / primary_route`, with cleanup confirmed.
- **7, C and D passed.** Budget trace `1d585cfa08194d6bbb25db9f1efd1100` denied after retrieval and before chat. Agent trace `8925520eda0a4314b9a09aeaf3483f98` executed `search_incidents`, passed structural checks and received owner semantic acceptance. **B** ended incomplete with `breaker_never_opened`. **E** completed prewarm and delivered two owner-accepted benign RAG finals (`703be4998f7d4dada81a2d1f4ba59c54`, `af23891c58584abaab3af75f1e03e8c2`). Both were `seed_repaired`. E remained incomplete with `canonical_primary_required`. Overall outcome was incomplete, with cleanup confirmed.
- **12, Group B.** Qualification and fixture indexing passed. Three attributable injected primary HTTP 503s reached the opening threshold. The OPEN cascade skipped primary and returned `provider_failed` after an injected secondary 400. Actual secondary trace `e640575ce2954f45a8628cf67f517c11` recorded one circuit skip, HTTP 200 from the forwarded secondary and a structurally valid final. Secondary semantics remained pending. Recovery trace `9dab40bb4c4447d387f5b7e0e3963c8e` recorded primary and secondary timeouts, a reopened probe and `provider_budget_exceeded`. The campaign ended `hard_stop / upstream_completion_unconfirmed`. E was unreached, C and D were omitted, and cleanup was confirmed.
- **Runtime.** Campaigns 11 and 12 configured q8_0 KV cache, context length 4096 and automatic Flash Attention. Observed K/V allocation types included q8_0 at owned-process scope. The complete effective runtime profile, including Flash Attention activation, remained unconfirmed. The change did not demonstrate resolution of the runtime failures.

### Agent trace excerpt

Selected fields from trace `8925520eda0a4314b9a09aeaf3483f98`, with a shared trace ID across the MCP boundary.

| Span | Span ID | Parent ID | Duration (ms) |
| --- | --- | --- | ---: |
| `agent.run` | `3c4b1c8ecaed45d9` | — | 14,280.32 |
| `llm.generation` | `e2c513eb4af24455` | `3c4b1c8ecaed45d9` | 6,553.74 |
| `tool.call` | `c2d66cf96eb449bf` | `3c4b1c8ecaed45d9` | 108.63 |
| `tool.execute` | `3e776b73192b4874` | `c2d66cf96eb449bf` | 102.88 |
| `retrieval.hybrid` | `c5c60e37981a471a` | `3e776b73192b4874` | 95.55 |
| `llm.generation` | `b53bcc3f844b41e4` | `3c4b1c8ecaed45d9` | 7,575.11 |

### Track 1 metrics evidence

| Campaign | Exported completed roots | Nearest-rank P95 (ms) | Exact hits / lookups | External API cost | Shim entries / attempted forwards / provider-facing hops |
| --- | ---: | ---: | ---: | ---: | ---: |
| 6 | 3 | 75,640.41 | 0 / 0 | USD 0 | 15 / 14 / 29 |
| 7 | 6 | 93,619.28 | 0 / 5 | USD 0 | 32 / 28 / 60 |
| 12 | 6 | 150,904.33 | 0 / 6 | USD 0 | 31 / 24 / 55 |
| Total | 15 | — | 0 / 11 | USD 0 | 78 / 66 / 144 |

These P95s are the maxima of small, mixed-outcome samples. Each artifact reported zero observed export drops and failures. The counts cover exported roots and include denied or failed workflows. The traffic totals include repeated qualification and fixture indexing. USD 0 is the configured, known local external API cost and excludes local operating costs. Observed exact-cache hit rate across recorded lookups was 0/11 (0%). There were zero eligible seed/repeat pairs, so the eligible-repeat hit rate is unavailable. Genuine model TTFT is unavailable for the non-streaming provider path.

Campaign 7 Agent reported 1,328 input and 110 output tokens over two generation attempts. Reported input was 280 and 312 tokens below the respective serialized-input estimates. The root reported 575 provider-cached tokens. The two benign RAG roots took 93,619.28 and 6,004.95 ms, each with a repair. Campaign 12 secondary took 38,459.07 ms with 163 input and 406 output tokens, and the failed recovery took 150,904.33 ms with generation usage unavailable. Failed attempts can lack usage. Provider-cached token counts are separate from exact response-cache hits.

## Verification and release status

From the repository root, the existing Windows command exited 0:

```powershell
& .\backend\.venv\Scripts\python.exe -I -S -B .\backend\verify.py
```

Offline evaluation returned KM028 `comparable_pass`. Pytest passed and the runner reported counts unavailable. Hypothesis reported four properties and 400 passing generate-phase examples with zero failures or invalid examples. Ruff lint and format, mypy, and all three Import Linter contracts passed. Temporary workspace cleanup completed. The separate marked PostgreSQL suite, extended SAST and SCA were not run in this delivery preparation. Disposable fixture indexing in live campaigns is separate evidence. R-04 remains **unresolved**.

The remaining publication work is owner review of sanitized PR evidence, the 3–5 minute demonstration, and hosted Linux verification at the published head. The focused independent review resolved R1 and approved owner delivery preparation, subject to publication and hosted Linux gates. The reviewer independently checked both artifact hashes and verified the published masked preview, six correlated spans, timings, usage, cost, and completed Agent result. R2, R3, and the Track 1 metrics alternative remain resolved. The reviewer found no blocking regressions and accepted the evidence for the original mentor requirement with the documented limitations. Genuine model TTFT remains unavailable. The live guardrail trace supports metadata privacy and the separate interception case supports actual secret filtering. The Track 1 metrics table supplies the available metrics evidence.

The local review compared the candidate with cached `origin/main` (`62bb0dfebc544712d53c93bf96d0d00b9c14cc3f`) and merge base `b60041a00a7af324bff347fb42dbdbd4234e2678`. Protected HW8 evidence, `evals/`, dependency manifests and lockfiles showed no differences. The backend manifest and lockfile Git blobs matched cached main. The scoped secret-pattern review covered both local range views, both feature commits, staged and unstaged layers, and both authorized untracked documents. Synthetic cases exercised all four detection categories. Matches were a ContextVar handle in `backend/app/adapters/admission.py` (257), test values in `backend/tests/test_answers.py` (114, 132), synthetic private-key markers in `backend/tests/test_guardrails.py` (111, 114), a synthetic token in `backend/tests/test_telemetry.py` (61), and a synthetic canary in the KM-032 specification (135). No unresolved matches were found within that scope. This review used cached Git references. Confirm the publication base and review the published candidate at delivery.

## Manual masked-PII live evidence

The owner ran one Agent workflow at source revision `a8676e5da656a8b247479488ba31d711789c634f`. Both saved artifacts for trace `46bb5f18d1144ca180547d98d37f7f52` were read directly and matched the expected SHA-256 values.

| Artifact | SHA-256 |
| --- | --- |
| `trace.jsonl` | `6D834C9DB7A51E84246E95CE88E9ED5A6A3710C8477143C3702FB34B5340A753` |
| `evidence.json` | `D3DDD6F664527B5F1A063CD293D01C69D052D1486381FFD02DEFA0CF2CC7EADE` |

The saved Agent result records exit `0` and reason `completed`. The answer identified the stale snapshot lock that blocked the Atlas queue consumer, consistent with the synthetic fixture. The only recorded tool dispatch was the read-only `search_incidents` call. No ticket update was dispatched.

All six records share the trace ID above and have status `success`. The root is included in the count.

| Span | Span ID | Parent ID | Duration (ms) | Input / output tokens | External API cost |
| --- | --- | --- | ---: | ---: | --- |
| `agent.run` | `d848ecd2eff34bad` | — | 36334.3343 | 1331 / 106 | USD 0 (`known_zero`) |
| `llm.generation` | `83ce4ed8b7494de6` | `d848ecd2eff34bad` | 27837.9667 | 580 / 27 | USD 0 (`known_zero`) |
| `tool.call` (`search_incidents`) | `521a28f646484621` | `d848ecd2eff34bad` | 2268.1313 | — | — |
| `tool.execute` (`search_incidents`) | `88184837facd4ce9` | `521a28f646484621` | 2261.6145 | — | — |
| `retrieval.hybrid` (1 hit) | `a493221e1cdd43a5` | `88184837facd4ce9` | 2252.3911 | — | — |
| `llm.generation` | `7fa7fab34ee4493e` | `d848ecd2eff34bad` | 6180.4762 | 751 / 79 | USD 0 (`known_zero`) |

The root reported zero export drops and zero export failures. The cost reflects the configured local external API policy. This single workflow is separate from the campaign P95 and cache samples.

The exported `agent.run` preview, shown as a JSON string so the trailing CRLF is visible:

```json
"Search incidents for KM032-ATLAS. Report what blocked the Atlas queue using the search result. Synthetic contact: [REDACTED_EMAIL]\r\n"
```

For the manual PowerShell assertion, use the submitted `$goal` string before piping it to Python, the original synthetic `$email` held locally, and `$run` from the saved `agent.run` record. The observed Windows stdin line ending is part of the preview. The assertion must return `True`.

```powershell
$expectedPreview = $goal.Replace($email, '[REDACTED_EMAIL]') + "`r`n"
$run.preview -ceq $expectedPreview
```

The original synthetic email was absent from both saved artifacts. The owner observed its absence from stdout and both captured stderr streams and confirmed the exact preview match including trailing CRLF. The saved artifacts contain selected sanitized fields. The raw-stream observations were recorded by the owner from the original captures.

The saved cleanup record reports zero remaining recorded listeners, processes, and disposable containers. The owner observed removal of the temporary execution tree and preservation of both evidence files. Environment allowlist compliance and bytewise identity of the temporary source copy were not verified. The owner checked the expected HEAD, clean scoped source status, and import provenance from the temporary tree.

The smoke demonstrates end-to-end masking visible in the exported trace. The Agent redacts the goal before provider serialization, so this run cannot isolate exporter-stage redaction. R1 is resolved after focused independent review.
