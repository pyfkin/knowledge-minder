# KM-023 — Agent Integration & MCP Client

**Status:** Approved, including S01–S08

**Baseline:** Clean `feature/agents-and-mcp` at `2575bfd`

## 1. Objective and scope

Deliver a local incident-triage CLI that composes the existing `AgentRunner`, an Ollama Native Tool Calling adapter implementing `LLMPort`, and an official-SDK MCP client implementing `ToolExecutorPort`. The workflow can search for incident evidence, read the mapped runbook, and either return a final answer or pause with a proposed ticket update for human review.

Preserve KM-021’s runner semantics, public ports, stop reasons and evidence projection. Preserve KM-022’s server wire contracts, authorization scope and independent tool deadline. Use the existing dependency pins and offline verifier. Approval ends the run at `awaiting_approval`. Approval issuance, resume and ticket mutation are outside scope, as are REST endpoints, frontend work, migrations, evaluation infrastructure, semantic validation and Structured Outputs fallback.

Governing sources are the original HW7 assignment retained locally, the [KM-021 contract](14-agent-contracts-and-guarded-runner.md), the [KM-022 contract](15-mcp-server-and-tools.md), the accepted KM-020 capability evidence, and the [project instructions](../../AGENTS.md). The repository records the HW7 live verification and submission criteria in the [KM-024 specification](17-live-demonstration-and-release-verification.md).

## 2. Entry point and composition

Run `python -m app.incident_triage` from `backend/` with the existing environment. Read one UTF-8 goal from stdin to EOF, using a bounded read that can detect the 385th byte. Reject invalid UTF-8, NUL, blank input or input over 384 bytes before opening clients. The limit covers the input as received, including any terminal newline. Preserve accepted goal text.

Load client settings from the process environment. Reuse the `LLM_` settings validation and model selection. Require an Ollama base URL with a numeric loopback address and exact `/v1` path. Construct the MCP endpoint as `http://127.0.0.1:<MCP_PORT>/mcp`, with the existing port default of `8001`. Require `MCP_BEARER_TOKEN` with the existing bearer validation. The CLI needs neither the MCP server’s document configuration nor database settings. Keep the two clients and their credentials separate. For the KM-024 demonstration, set `LLM_MODEL=qwen3:8b-q4_K_M` in the incident-triage process environment only. Preserve the shared `LLMSettings` defaults and existing HW5/HW6 configuration behavior.

Write one JSON object to stdout for an ordinary outcome or classified CLI failure. Always include `reason` and `evidence`. Include `failure` when a safe failure code is available, `answer` only for `completed`, and `pending` only for `awaiting_approval`. `pending` contains the tool name and validated argument object. Project evidence from KM-021’s `StepEvidence`.

Ordinary agent outcomes retain the existing `StopReason` values. The CLI defines four additional result reasons without extending the domain enum.

| CLI reason | Condition |
|---|---|
| `invalid_input` | Stdin fails goal admission |
| `configuration_failed` | Required process configuration is missing or invalid |
| `initialization_failed` | A classified local client or resource setup failure prevents entry into the runner. MCP initialize and discovery inside the runner retain their KM-021 failure mapping |
| `cleanup_failed` | Cleanup is the sole failure. Preserve safe step evidence from any runner result |

Use an empty evidence array when no runner result exists. Preserve the outcome precedence in Section 5. Exit `0` for `completed` and `awaiting_approval`, and `1` for other ordinary outcomes or classified failures. External cancellation propagates through the async workflow. On Ctrl+C, the CLI exits `130` after cleanup and emits no normal result. JSON encoding must escape terminal control characters. Drafts and answers are explicit result fields for local review. Diagnostics exclude goals, drafts, arguments, observations, provider prose, credentials, raw exceptions, and wire bodies.

## 3. Ollama decision adapter

Send one non-streaming request per initiated decision to `POST /v1/chat/completions`. Use Native Tool Calling with the discovered and verified tool schemas, `tool_choice="auto"` and temperature `0`. Every agent decision request includes the top-level JSON field `reasoning_effort` with the string value `none`. The field is specific to the agent decision adapter. Reuse the existing HTTP client factory, request policy, and bounded response-reading logic. Use zero retries and zero regeneration. Keep the existing HW5 and HW6 adapter behavior intact.

**Outbound policy.** Set `trust_env=False`, disable redirects and transport retries, and restrict every send to the configured numeric loopback Ollama origin and exact `/v1/chat/completions` path. The Ollama client uses only its own configured credentials. Never attach the MCP bearer token to an Ollama request. The adapter sends no metadata or capability probe requests.

**Decision envelope.** Require one choice with an assistant message and a supported `finish_reason`.

| Finish reason | Accepted shape |
|---|---|
| `stop` | Valid, nonblank assistant text and absent or empty tool calls |
| `tool_calls` | Exactly one function call with a nonblank case-sensitive name, a valid wire ID, and a JSON string containing the argument object |

On a tool-call turn, nullable or string assistant content may accompany the call. The finish reason and call shape identify the sole decision. Discard accompanying prose and private reasoning. A provider-generated `tool_call_id` must encode as UTF-8, be nonblank, be at most 128 UTF-8 bytes, and contain neither NUL nor Unicode control characters (category `Cc`). Reject malformed call metadata, multiple choices or calls, inconsistent finish reasons, truncation, duplicate wire IDs within the run, and unsupported argument encodings. Validate the original argument string directly with `JsonObject` before any inner decode. This preserves omitted fields, array order, string values, and numeric distinctions such as `1` versus `1.0`, and rejects duplicate keys, non-finite numbers and lossy decimals. A well-formed proposal with an unknown name or invalid tool arguments reaches the runner’s existing `invalid_proposal` checks.

**Context and correlation.** Start with a fixed system instruction and the goal as a user message. Direct the model to treat the goal and observations as data, base triage on incident and runbook evidence, and report insufficient evidence when appropriate. For each `CompletedTurn`, append the assistant function call with its original argument string and a tool message containing the canonical observation. Pair them using the original `tool_call_id`. Keep IDs and original wire strings only in adapter-local state and verify that each replayed pair corresponds to the runner’s completed turn. Rebuild the full context in runner order. A turn enters replay only after dispatch returns a valid success or expected tool error.

**Budgets and accounting.**

| Limit | Enforcement |
|---|---|
| Goal, 384 UTF-8 bytes | CLI admission before client activity |
| Native request, 8,192 bytes | Measure the complete serialized UTF-8 body, including `reasoning_effort`, schemas, instructions and all replayed turns, before sending. |
| Ollama wire response, 65,536 bytes | Count received bytes before parsing, reject a declared oversized body early, and reject unexpected content encodings |
| Provider tool-call ID, 128 UTF-8 bytes | Validate before accepting or storing the call |
| Observation, 1,024 canonical UTF-8 bytes | Enforce after validating the result contract |
| Completion, `min(512, remaining_reported_tokens)` | Send as `max_tokens` for each decision |
| Reported usage, 8,192 tokens | Charge validated prompt and completion counts once per attempt through the runner |
| Work, six decision attempts and 180 seconds | Apply the existing KM-021 limits and precedence |

Require each reported `prompt_tokens` and `completion_tokens` count to be an exact integer in [0, 2^63 - 1], excluding booleans. Invalid or missing usage produces `ProviderFailure` with unknown usage. Accepted counts and their derived sum remain exact without clamping, rounding, or saturation. If `total_tokens` is present, require an exact integer equal to that sum, which may exceed 2^63 - 1. Preserve validated usage on a typed provider failure when the decision envelope is unusable. Keep global Python integer conversion limits and the `JsonObject` and domain usage contracts intact. The runner retains the 8,192 reported-token budget and its established precedence for overrun, equality, last-step behavior, repeated proposals, and HITL.

Request overflow yields `ProviderFailure` with unknown usage and zero sends for that attempt. Keep every completed turn intact. Provider response overflow yields `ProviderFailure` with unknown usage before parsing. Provider context rejection also yields `ProviderFailure`, carrying usage only when the response safely supplies valid counts. A byte count measures serialization. `max_tokens` limits requested generation. The model’s rendered context capacity is a separate provider constraint, and the token ledger uses reported counts after inference. KM-020 observed a 4,096-token context in its probe configuration. KM-023 has no exact pre-dispatch prompt or total-token guarantee.

## 4. MCP discovery, dispatch and response validation

Use the pinned SDK’s `ClientSession` with Streamable HTTP. Enter one transport and session per run. Initialize and list tools on the first `list_tools` call, under the runner work deadline. Freeze the verified catalog for that run.

| Tool | Trusted local classification |
|---|---|
| `search_incidents` | Read-only |
| `get_runbook_steps` | Read-only |
| `propose_ticket_update` | Destructive, approval required |

Require one complete page with exactly those three distinct names. Compare the discovered input and output schemas against the canonical schemas generated from the local KM-022 contract, including absence of a ticket success schema. Require the exact explicit KM-022 safety hints. Reject missing or additional tools, duplicates, pagination, missing or inconsistent hints, and schema drift before inference. Advertise the local descriptions and verified schemas to the model. Discovered metadata supplies no authority and cannot select headers, endpoints, or additional capabilities.

Implement synchronous argument validation against the frozen catalog and existing strict KM-022 Pydantic validators. Reuse the validators for rules beyond the schema, including exact types, nonblank text and UTF-8 limits. Validate the original `JsonObject` without replacing it with a model export. Independently recheck catalog membership, arguments and trusted safety at `execute`. Only the two read-only names may reach `tools/call`. The ticket tool is refused in the client before SDK dispatch, even if a caller invokes the port directly. The server independently applies its bearer and document-scope checks.

**Transport.** Use a dedicated authenticated `httpx2` client. Disable environment trust, proxy discovery and connection retries. Set both `follow_redirects=False` and `max_redirects=0` because the SDK handles same-origin redirects independently. Check the exact loopback destination and `/mcp` path before sending. Use the stateless JSON profile and accept empty notification acknowledgements. Reject SSE, session IDs, redirects and unexpected encodings. Disable session-termination HTTP calls for this stateless profile. Bound the raw response to 16,384 bytes by counting actual received bytes, with early rejection of a declared oversized body. Validate original UTF-8 JSON before SDK parsing can discard duplicate keys or round numbers. Preserve SDK JSON-RPC response correlation. Keep SDK and HTTP diagnostics from logging payloads or credentials.

**Result order.** Validate the wire and logical result before checking the canonical observation size.

| Condition | Outcome |
|---|---|
| Valid success or expected error, canonical observation at most 1,024 bytes | Construct `ToolResult` and pass it to the runner |
| Valid result contract, canonical observation over 1,024 bytes | Return the fixed expected tool error `{"error":"observation_too_large"}` |
| Malformed or oversized wire response, protocol failure, or invalid result contract | Raise `ToolFailure`. A call already dispatched has an unknown outcome |
| Invalid or unavailable catalog, including drift | Raise `ToolFailure` during discovery. The runner stops before inference with `invalid_or_unavailable_catalog` |

Require one `structuredContent` object and the KM-022 empty `content` list. Require a boolean `isError` consistent with the structured payload. Validate a success against the verified output schema. Validate an expected error against the fixed KM-022 codes and permitted reason and guidance combinations for that tool. An arbitrary error string or unrecognized structured field is a contract failure. A structurally invalid result remains a failure even if its canonical payload also exceeds 1,024 bytes. Keep search order and all returned identifiers. Present a valid runbook as the complete returned set. The client never trims an observation or returns a partial runbook.

## 5. Deadline, cancellation and ownership

- **Runner work.** The existing 180-second monotonic timer owns discovery, inference, tool validation and execution. MCP initialization and listing occur inside discovery. Request or port timers can end an operation earlier. A provider timeout maps to `ProviderFailure`, and an MCP timeout maps to `ToolFailure`. A valid KM-022 server `deadline_exceeded` observation remains an expected tool error. A runner-owned timeout retains `deadline_exceeded`. External cancellation propagates without an `AgentResult`.
- **Transport timeouts.** Use the existing Ollama connect/read/write/pool defaults of 3/90/5/2 seconds and the validated provider attempt timeout. Use MCP connect/write/pool limits of 3/5/2 seconds, a 10-second response limit for initialization and listing, and a 40-second tool response limit. The MCP call limit allows room for KM-022’s independent 30-second tool deadline and five-second server cleanup grace. A shorter remaining runner deadline still takes precedence.
- **Resource owner.** The CLI composition owns both HTTP clients, the SDK transport and session, and all explicitly created I/O and close tasks. Enter and exit SDK scopes in the same task and in reverse order. Pass completed results to the runner only after the operation has produced a valid result. Give the runner cancellable waits on owner-tracked I/O. Use a protected close operation for each acquired response so cancellation of a wait cannot interrupt a close already in progress. Keep explicit closes outside shorter transport work timers. Close the session and transport before closing their HTTP client.
- **One terminal cleanup grace.** After the runner work timer exits, start one shared, absolute five-second cleanup deadline for the run. Stop pending work cooperatively, join any close already under way, unwind the SDK, and close both clients within that same grace. If expiry and cancellation overlap an already-started close, join that close instead of restarting it. Repeated cancellation, a later close, or a close error does not reset the deadline. On grace expiry, cancel and drain unfinished owned work. This is a cooperative cleanup bound. Assert that no owned task survives and report a fixed cleanup failure code if closure fails or the grace expires.
- **Outcome precedence.** Preserve an initiating work failure or deadline result when cleanup also fails. Report the cleanup failure as a secondary safe diagnostic. Propagate external cancellation received before result delivery, including during cleanup. If cleanup is the only failure, report `cleanup_failed` instead of a successful CLI exit and preserve the safe step evidence. Local cancellation or client closure does not establish that the Ollama inference or already-dispatched server operation stopped remotely.

Implement KM-023 ownership at the composition and adapter boundaries. The runner’s work timer and the MCP server’s work and cleanup behavior stay intact.

## 6. Implementation file scope

| Files | Change |
|---|---|
| `backend/app/incident_triage.py`, `backend/app/core/config.py` | CLI, environment-only client settings, resource ownership, result projection |
| `backend/app/adapters/ollama_agent.py`, `backend/app/adapters/ollama.py` | Native decision adapter and narrowly scoped reuse of the HTTP factory and bounded body reader |
| `backend/app/mcp_server/client.py`, `backend/app/mcp_server/contracts.py`, `backend/app/mcp_server/tools.py` | SDK client and shared input contract mapping, preserving existing server behavior and wire shapes |
| `backend/tests/test_ollama_agent.py`, `backend/tests/test_mcp_client.py`, `backend/tests/test_incident_triage.py` | Focused adapter, MCP boundary, CLI and integrated lifecycle tests |
| `README.md`, this specification | Local operation, result and exit contract, and verification instructions |

The existing manifest, lockfile, verifier, import contracts, public runner ports and server protocol remain in force. SDK imports stay inside `app.mcp_server`.

## 7. Acceptance and verification

**KM-023 implementation acceptance**

1. **Real SDK path, offline dependencies.** Exercise the production composition with mocked Ollama HTTP and the real pinned MCP SDK against the in-process KM-022 ASGI app with fake retrieval. Verify initialize and one list, then `search_incidents` → `get_runbook_steps` → `awaiting_approval`. Assert actual calls, argument fidelity, assistant/tool correlation, safe step evidence, exact reported usage, and zero ticket RPCs. Also exercise a final answer after a returned observation and continuation after an expected tool error. Assert that every captured agent request carries the process-selected model and `reasoning_effort` set to `none`, including decisions with replayed turns.
2. **Native decision, budgets and outbound policy.** Test valid stop and tool-call shapes, including single-call responses that contain prose. Test ambiguous or malformed envelopes, duplicate IDs and JSON keys, object-form arguments, lossy numbers, invalid counts, and known usage on a rejected decision. Assert zero extra sends on request overflow, context rejection or truncation. Test 384/385-byte goals, 8,192/8,193-byte requests, and 65,536/65,537-byte wire responses, including an oversized declaration and actual overflow without a length header. Test 128/129-byte tool-call IDs with multibyte input and reject blank, NUL-containing and control-containing IDs. Verify exact endpoint and path, disabled environment trust, redirects and retries, and absence of the MCP bearer token on every Ollama request. Verify that serialization retains every completed turn and that a reported overrun prevents tool dispatch. With the reasoning field included, an 8,192-byte body sends once and an 8,193-byte body fails with `ProviderFailure`, unknown usage and no send for that attempt. Verify that HW5 source-planning and grounded-answer requests and HW6 initial and regenerated RAG answer requests omit the field.
3. **MCP admission and result boundaries.** Test drift and unavailable catalogs before Ollama activity. Test direct destructive refusal, strict validation with no default injection, exact endpoint and bearer scope, same- and cross-origin redirects with no follow-up send, response size at the wire boundary, and malformed, duplicate-key, compressed, stateful or streamed responses. Verify 1,024/1,025-byte valid observations and a malformed oversized observation that stays a failure. Confirm that safe diagnostics exclude sentinels placed in credentials, wire data, arguments and observations.
4. **Lifecycle overlaps and CLI results.** Use synchronization barriers at initialization, listing, inference, tool dispatch, response close and client close. Test a port timeout during active work, runner expiry during work and during an already-started close, and external cancellation on both sides of work expiry and during cleanup. Exercise a stalled cooperative close and a close failure. Assert actual closure, a single non-resetting grace, preserved failure and cancellation outcomes, correct unknown-dispatch evidence, and zero surviving owned tasks. Prove a new run starts with a fresh session and correlation state. Assert the four CLI failure reasons and the existing runner stop reasons, evidence and conditional fields, ordinary exit codes, and Ctrl+C exit `130` without a normal result. Verify that MCP initialization failure inside the runner remains an agent catalog failure, and that cleanup failure preserves an initiating failure and the available safe evidence.
5. **HW7 offline checks.** Keep KM-021 coverage of `max_steps`, the reported token budget, doom-loop detection and HITL. Keep KM-022 coverage of tool and resource listing, validation and search through the MCP interface. Run the existing verifier from the repository root with `& .\backend\.venv\Scripts\python.exe -I -S -B .\backend\verify.py` on Windows, or `./backend/.venv/bin/python -I -S -B backend/verify.py` on Linux. Report pytest results, Hypothesis statistics, Ruff, mypy and all three Import Linter contracts. Review the scoped diff and documentation links. Report PostgreSQL integration, extended checks and hosted Linux results separately according to actual execution.

For S08, test both count boundaries, invalid counts outside them including the 4,300-digit counterexample, an exact derived total above 2^63 - 1, and valid CLI JSON with the original 8,192-token budget.

**Reusable evidence.** The historical KM-020 Windows probe established MCP SDK discovery and calls over in-process and loopback transports, redirect behavior, correlation, restart and local cleanup. It also observed server work continuing after local cancellation. The native diagnostic selected the three tools and produced a structurally valid proposal in 289 completion tokens, but the draft omitted both required evidence codes. Historical KM-021 independent review passed 79 focused tests, including six interruption cases. Reuse this evidence for established capabilities. The KM-023 tests must exercise the new composition and its resource ownership. The KM-022 server and storage checks retain their own evidence and scope.

**KM-024 live demonstration and release verification.** The detailed HW7 submission requirements call for both MCP protocol evidence and a live agent run, although the final checklist uses “or.” Collect both. Record a sanitized real MCP `tools/list` and `tools/call` exchange or Inspector evidence, plus a real multi-step run against synthetic incident and runbook data. For the Track 1 scenario, verify actual search and runbook calls, a HITL pause, zero ticket dispatch, and a draft supported by the fixture evidence. `awaiting_approval` establishes a mechanical authorization stop. It carries no semantic grounding guarantee. Record applicable Linux and release verification against the actual candidate.

**Open decisions.** Mentor acceptance of `backend/verify.py` in place of literal `make check` or `npm run check` remains a HW7 submission question. The exact live fixture, model and evidence capture procedure belong to KM-024. Neither decision blocks KM-023 implementation.
