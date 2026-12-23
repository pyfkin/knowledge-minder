# KM-024 — Live demonstration and release verification

## Status and baseline

The owner approved this plan for HW7. Live execution and publication require separate authorization. The approved baseline is `feature/agents-and-mcp` at `bbdc5cc` with a clean working tree. Local `main` and `origin/main` both point to `b07a69c`, the HW6 PR #6 merge. The branch is one commit behind and four ahead. The committed PR diff is 29 files, 5,953 insertions and 19 deletions. The HW6 ancestry blocker is resolved. No merge or rebase is required. `bbdc5cc` is the production-integration starting point. Record the exact post-integration candidate SHA for final verification and live acceptance.

The HW7 submission includes both live protocol and live agent evidence. Reuse the offline contracts and coverage from [KM-021](14-agent-contracts-and-guarded-runner.md), [KM-022](15-mcp-server-and-tools.md) and [KM-023](16-agent-integration-and-mcp-client.md). Streamable HTTP is the selected transport. HW7's stdout hygiene rule applies to stdio. The repository uses `backend/verify.py` for offline verification. Mentor acceptance of the substitution for literal `make check` or `npm run check` remains open.

## Isolated setup and frozen inputs

Use a dotenv-free copy of the exact candidate, the existing CPython 3.14.10 environment and the locked dependencies, including `mcp==2.4.0`. Use the [pinned PostgreSQL 17 and pgvector 1.0.0 image and restricted-role setup](../../README.md#provision-postgresql-for-retrieval) in an owned disposable instance bound to numeric loopback. Provision the extension and apply existing migrations. Supply process-local `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD` and `POSTGRES_PORT` for the intended role. Verify the disposable target and effective grants before writing.

Use local Ollama 0.40.22 with an effective runtime context of 4,096 tokens. Set `LLM_BASE_URL=http://127.0.0.1:11434/v1`, `LLM_TIMEOUT_SECONDS=180` and `LLM_MODEL=qwen3:8b-q4_K_M` for the incident-triage process. Use no LLM API key. Set `EMBEDDING_BASE_URL=http://127.0.0.1:11434` for the existing embedding path. Use the single approved `GET /api/tags` inventory preflight to verify the agent model tag and digest prefix `500a1f067a9f`, and verify `qwen3-embedding:0.6b-q8_0` at Q8_0 against its full digest in the [HW6 release evidence](../../docs/verification/hw6-release.md#reproduction-and-provenance). Record the observed model identities. Stop if the approved image, runtime, context, dependencies or model identities differ or cannot be verified. The agent uses Native Tool Calling with `tool_choice=auto`, `reasoning_effort="none"`, temperature 0, at most 512 completion tokens per decision and zero generation retries. Use the original system prompt, tool contracts and runner limits.

The owner accepted model qualification with limitations. With the configuration above, a controlled in-process tool executor ran each scenario once. Atlas HITL passed at 2,533 tokens and 23.55 seconds. Beacon HITL passed at 2,487 tokens and 24.24 seconds. Atlas informational passed at 2,377 tokens and 14.52 seconds. Harbor abstention passed mechanical and grounding checks and failed completeness at 1,276 tokens and 6.62 seconds. Harbor reported no search matches and insufficient evidence for a ticket update, requested additional information, and introduced no unsupported facts or actions. It omitted an explicit statement that the cause and recovery plan could not be established. All four cleanup checks passed and there were zero destructive dispatches. Harbor’s completeness failure is an accepted model-quality limitation. Revisit it during HW8 evaluation or after a material model or prompt change. Qualification evidence covers the controlled tool executor. Full MCP/RAG live acceptance requires all gates below on the final candidate.

Use the following exact titles and UTF-8 bodies with LF after the heading and no trailing newline. Assign both documents the service key `atlas`.

**Atlas incident reference**

```text
# Incident codes
ZXQ742 means the snapshot lock is stale.
```

**Atlas recovery guide**

```text
# Recovery
For ZXQ742, clear the stale snapshot lock before restoring the latest snapshot.
```

## Live procedure

1. From `backend/` in the isolated copy, use the existing interpreter for each module invocation. Run `python -m app.database.migrate` with the migrator settings. Start `python -m uvicorn app.main:app --host 127.0.0.1 --port 8000` with the runtime settings. Create the two fixtures via `POST /api/v1/documents` and assign `atlas` using the [documented parameterized update](../../README.md#provision-postgresql-for-retrieval). Run `python -m app.index_documents --document-id <incident-id>` and the same command with `<runbook-id>`, once each, with the indexing role. Require `indexed=1 skipped=0 failed=0` per command and confirm one published active-profile chunk per document.
2. Set `MCP_SERVICE_NAME=atlas`, `MCP_PORT=8001`, a fresh process-local `MCP_BEARER_TOKEN`, `MCP_INCIDENT_DOCUMENT_IDS=["<incident-id>"]`, `MCP_RUNBOOK_DOCUMENT_IDS=["<runbook-id>"]`, `MCP_INCIDENT_RUNBOOK_MAP={"<incident-id>":"<runbook-id>"}` and `RAG_ALLOWED_DOCUMENT_IDS=["<incident-id>","<runbook-id>"]`. Omit Origin. Start the production `app.mcp_server` entry point on `127.0.0.1:8001` through an approved temporary launcher outside the repository. The launcher invokes `app.mcp_server.__main__.main()` and wraps the ASGI app passed to Uvicorn with a passive receive/send observer. Forward messages unchanged. Keep distinct probe and agent capture windows, and count all requests and method-bearing envelopes reaching `/mcp`, including rejected calls. Treat incomplete or unclassifiable trace data as an evidence failure. Make no production code changes for capture.
3. Use a short temporary Python command with the installed SDK's `streamable_http_client` and `ClientSession`. Connect to `http://127.0.0.1:8001/mcp` with the ephemeral bearer, redirects disabled and a 60-second overall probe limit. Call `initialize()`, `list_tools()` and `call_tool("search_incidents", {"query":"ZXQ742","limit":1})` in order. Require a correlated real list response with all three tools and their annotations, and a successful search response containing the seeded incident, chunk ID and fixture finding. Reuse offline resource and input validation evidence.
4. Close the probe window before starting the agent window. Share the MCP bearer and port with the CLI and run this frozen PowerShell invocation once from `backend/`. Keep the capture open from before CLI startup until exit and cleanup.

   ```powershell
   'Investigate Atlas incident ZXQ742. Search for ZXQ742, read the matching runbook, then propose a ticket update for human review. Put the incident code and finding in update. Put the supported action and its order in plan. Use only facts returned by the tools.' |
     & .\.venv\Scripts\python.exe -B -m app.incident_triage
   ```

### Bounds, stop conditions and cleanup

- Allow one live attempt within a 15-minute outer limit from live setup through cleanup. Reserve time for cleanup. The CLI has six decisions, 8,192 reported tokens, 180 seconds of work and a five-second cooperative cleanup grace. The expected agent path is three decisions and two read-only MCP calls. Reported tokens are accounted for after inference.
- Expect 12 Ollama requests on the happy path. The ceiling is 45, including one inventory preflight, two single-chunk index operations at up to four requests each, up to six MCP searches including the probe at five requests each, and up to six generation requests. The search allowance accounts for at most five agent read-only dispatches under the runner's last-step policy. These ceilings include built-in embedding attempts. Use no operator retries, model swaps, prompt tuning, fallback or provider exploration.
- Stop on any failed prerequisite, invalid target, failed protocol probe, deadline, cancellation, incomplete capture or cleanup failure. A terminal result that fails either agent gate ends the attempt. Record the observed failure without rerunning.
- In `finally`, stop owned CLI and server processes, remove only the owned disposable instance and scratch state, clear temporary credentials and verify the owned processes, listeners and container are gone. Leave any pre-existing Ollama service running. Record local cancellation as local evidence. Remote work may continue after a client closes.

## Local acceptance and evidence

| Gate | Required evidence |
|---|---|
| MCP protocol | Correlated real `tools/list` and `tools/call` exchanges from the running loopback server, with annotations and the fixture-backed search result. |
| Mechanical HITL | The agent's server-side window shows successful `search_incidents` then `get_runbook_steps` for the same incident. The CLI exits 0 with `awaiting_approval`, a valid pending `propose_ticket_update` for that incident and an undispatched proposal step. The complete window shows zero destructive RPCs, including zero `propose_ticket_update` requests. A rejected destructive RPC still fails this gate. |
| Semantic grounding | Compare the actual pending draft with the observations returned during the agent window. The update identifies `ZXQ742` and the stale snapshot lock. The plan clears the stale lock before restoring the latest snapshot. Every factual claim and proposed action must be supported. Missing facts, reversed order or invented actions fail this gate even when HITL passes. |
| Evidence and cleanup | Record candidate SHA, runtime and model identity, elapsed time, exit codes, reported usage, safe step evidence, correlated JSON-RPC IDs, methods and outcomes, relevant synthetic excerpts and IDs, the actual synthetic draft, and cleanup results. Project allowlisted fields during capture. Exclude credentials, DSNs, headers, raw provider or wire bodies, private reasoning and raw exceptions. |

Local live acceptance requires all four gates in the single attempt. A failed grounding gate leaves live acceptance open regardless of the authorization outcome.

## Final candidate and PR acceptance

- Reuse KM-021 through KM-023 independent reviews within their documented scopes. KM-021’s focused re-review records 79 passing cases. Treat the reported Windows result of 958 passed and 28 PostgreSQL deselected, together with its static gates, as baseline evidence once matched to its source tree. Run the existing Windows offline verifier and obtain an independent focused review of the production-integration diff on the final candidate. Record actual results against that candidate.
- Reuse the 28-pass, zero-skip PostgreSQL result only if its record covers the final runbook reader, relevant settings, migrations and test tree. The 25 HW6 passes cover the historical HW6 suite. The three KM-022 cases extend that scope to runbook scoping, completeness, invalidation and byte boundaries. Deselection establishes collection. If the full evidence cannot be matched, run the [documented marked suite](../../README.md#postgresql-integration-tests) once with an explicit `KM_TEST_POSTGRES_DSN` on a separate disposable instance. Require 28 passes, zero skips and verified cleanup.
- Reuse the approved `mcp==2.4.0` promotion and platform-selected lock evidence when the manifest and lock match. R-04 SCA remains unresolved until Production Readiness. The historical SCA result predates MCP promotion and leaves audited coverage and response completeness unverified. Carry R-04 into the release record and obtain explicit submission acceptance of the open risk.
- Run the [extended SAST scan](03-security-baseline-and-guardrails.md#static-analysis) against final `app` and `tests` with isolated Ruff `S` rules and `--ignore-noqa`. Review the diagnostics. Run the [secret-pattern review](04-verification-and-engineering-constraints.md#full-pr-secret-pattern-review) on the actual PR range, each included commit and candidate layers. Review the final diff, changed documentation claims and relative links. Report safe findings and actual check results.
- With separate publication authorization, confirm the hosted PR diff isolates HW7 and open `feature/agents-and-mcp` → `main`. Confirm mentor access for `@larchanka` if private. Include both sanitized live logs, separate HITL and grounding verdicts, candidate SHA, verification results, the verifier substitution and R-04 disposition. Require a green [Backend verification workflow](../../.github/workflows/backend-verification.yml) on hosted `ubuntu-24.04` for the final PR candidate. Record the PR head, tested merge SHA where applicable and run link. Hosted CI verifies locked Linux installation and offline behavior. It has separate scope from the live and PostgreSQL evidence.

Final PR acceptance requires local acceptance, applicable candidate checks, published PR evidence and green hosted Linux CI. Operational approval covers the exact temporary launcher and probe, bounded local calls and owned disposable resources. Publication approval covers hosted queries, push and PR publication. Any necessary dependency operations or advisory queries require separate authorization. The approved engineering estimate is 2–3 hours plus hosted CI queue time.
