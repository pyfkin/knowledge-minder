# KM-021 — Domain Contracts and Guarded AgentRunner

## Status and scope

Owner approved the KM-021 specification, including the last-step dispatch rule and the observation bound. Governing sources include the [product specification](../product-spec.md), [ADR 0001](../../docs/adr/0001-architecture-and-ai-boundary.md), [threat model](../../docs/security/threat-model.md), [HW5 tool policy](06-document-context-and-safe-tool-calling.md) and [HW6 grounded RAG contract](12-grounded-rag-answers-and-sse.md). The original HW7 mentor assignment is retained locally.

KM-020 is accepted with limitations. Native Tool Calling is the approved provider decision mechanism. The live diagnostic completed the three native selections and produced a structurally valid ticket proposal in 289 completion tokens. Its draft omitted both required evidence codes. Semantic reliability remains unverified, injection resistance remains inconclusive, exact pre-dispatch total-token guarantees remain unestablished, and Linux MCP SDK runtime verification remains pending. HW7 still requires real MCP protocol evidence and a successful live multi-step agent or HITL demonstration. The Structured Outputs fallback is deferred.

KM-021 adds a standard-library domain and application loop through ports and offline fakes. Existing HW5 and HW6 public contracts remain unchanged. MCP server and client integration, the Ollama agent adapter, dependency promotion, database work, REST endpoints, evaluation infrastructure and additional provider experiments are out of scope.

## Domain and ports

Use frozen, slotted contracts with tuples and immutable nested values. JSON arguments and schemas are immutable canonical JSON object text. Reject duplicate keys, non-object roots, non-finite numbers and non-JSON values. Sort keys recursively and preserve array order and string values. Distinguish integer and floating-point representations such as 1 and 1.0. Apply no defaults or coercion when authorizing or comparing proposals.

Reject fractional and exponent-form numbers if their decimal value would change when serialized through Python's float representation. This applies to arguments, observations and schema constraints. Adapters preserve source JSON through this check, as values rounded before construction cannot be recovered.

- AgentLimits defaults to six decision attempts, 8,192 reported tokens and a 180-second monotonic work deadline. Counts must be positive integers excluding booleans. The timeout must be positive and finite.
- ToolSpec contains a unique case-sensitive name, description, JSON Schema object and explicit read-only or destructive classification. Trusted wiring supplies the catalog. Missing or ambiguous safety classification must be resolved at the adapter boundary before advertisement.
- DecisionResponse contains exactly one nonblank FinalAnswer or one ToolProposal, with validated prompt and completion counts. Counts are nonnegative integers excluding booleans. Derive their total. A typed provider failure may carry validated usage. The step ordinal correlates accepted tool calls and observations.
- AgentState holds the goal and ordered immutable history. Derive the number of initiated decision attempts and total known usage from that history. Each step retains its decision, usage, disposition, dispatch status and returned tool result where available.
- AgentResult holds terminal state, reason, structured evidence and applicable safe failure code. Only completed carries a final answer. Only awaiting_approval carries a pending proposal.

LLMPort asynchronously decides from the goal, immutable completed turns, advertised tool specs and remaining reported-token hint. Completed turns are prior dispatched proposals paired with their returned observations. Provider wire IDs, roles, envelopes, finish reasons and exceptions stay outside these contracts.

ToolExecutorPort asynchronously lists specs and executes a tool by name and arguments. Its synchronous argument validator checks the exact advertised schema with no I/O, coercion or effects. The executor independently enforces validation and authorization at the actual tool boundary.

## Runner semantics and precedence

Start each run with empty state. Discover and validate one catalog. Invalid, duplicate or unavailable catalogs stop before inference. An empty catalog allows a final answer. The runner is sequential and does not retry or regenerate decisions or tools. A provider proposal alone grants no authority.

1. Before inference, check the deadline, then the cumulative token budget, then the step limit. Increment the step counter immediately before invoking the LLM, including failed or interrupted attempts.
2. Charge validated prompt and completion usage once per attempt. Missing or invalid usage ends the run with provider_failed and leaves that attempt's usage unknown. Record known usage from typed failures. If known usage exceeds the budget, stop with budget_exceeded before acting on the response. A typed provider failure within budget produces provider_failed.
3. Accept a valid final answer within budget, including at exact budget equality or on the last allowed step.
4. For a tool proposal, validate catalog membership and arguments before considering dispatch. Unknown names or invalid arguments yield invalid_proposal. A valid destructive proposal yields awaiting_approval, including at budget equality or on the last step. Return the pending proposal without dispatch. This task adds no approval token or resume path.
5. For a valid read-only proposal, exact budget equality yields budget_exceeded. Otherwise, a last-step proposal yields max_steps_reached. Otherwise, a second consecutive identical eligible proposal yields loop_detected before repeat dispatch. Compare the tool name and canonical arguments with the immediately preceding dispatched proposal, including one that returned an expected tool error. A different name or argument value breaks the sequence.
6. Dispatch at most one authorized read-only call per decision. Mark dispatch before invoking the port. Feed a returned success or expected tool error back as untrusted data on the next decision. A typed executor failure or invalid result produces tool_failed. Dispatch without a valid returned result has an unknown outcome.

Check the monotonic deadline around phases and before an ordinary terminal result. Runner-owned expiry interrupts the active await and returns deadline_exceeded. A port timeout while the run deadline is still active is a port failure. External cancellation propagates and returns no agent result. The runner creates no background tasks. Ports own and unwind their resources under cooperative cancellation. Local interruption cannot establish the outcome of an already-dispatched remote operation. Unexpected programming errors propagate. Invalid caller input is rejected before port activity.

Budget accounting happens after provider usage arrives. Budget exhaustion or overrun stops further inference and tool dispatch according to the precedence above. The budget hint gives future adapters a way to cap generation where supported.

## Tool observation bound

A successful or expected-error ToolResult carries one immutable model-facing JSON object. Its compact canonical encoding with sorted keys and ASCII escaping disabled must be at most 1,024 UTF-8 bytes, including any tool error code or truncation marker. Exactly 1,024 bytes is allowed. The domain constructor enforces the limit. The top-level error field is reserved for classified tool errors. When present it must match the ToolError classification, and a classified error must carry that field. The runner only admits a valid ToolResult into workflow history and stops with tool_failed on a contract violation.

Executor adapters compact results before construction. If trimming is safe for the tool schema, trim designated text fields, mark the truncation explicitly and remeasure the complete object. Otherwise return the fixed expected tool error of {"error":"observation_too_large"}. Keep oversized payloads out of diagnostics and evidence. This per-observation limit reuses the KM-020 probe's individual observation bound and HW5/HW6 bounded disclosure practice. Provider request and accumulated context limits belong to their own boundaries.

## Execution evidence

Return ordered step evidence with ordinal, decision kind, trusted tool name where applicable, usage or unknown, cumulative known total, proposal disposition, dispatch status and result category. The evidence constructor validates field types, positive ordinals and nonnegative cumulative counts that cover the step's known usage. AgentResult supplies the terminal reason and any safe failure code. Workflow values such as goal, arguments, full observations and answer text are omitted from this evidence projection along with private reasoning and raw exceptions. No evidence persistence or evaluation pipeline is included.

## Acceptance and verification

- Offline fakes exercise a correlated multi-step completion and assert actual calls, observations and counters.
- Cover exact budget equality, overrun, unknown usage, final answers and HITL on the last step, read-only suppression on the last step, and budget/step/loop precedence. Test canonical consecutive repeats, changed argument values and nonconsecutive repeats.
- Test catalog errors, invalid proposals, recoverable tool errors and executor contract violations. Verify 1,024 and 1,025-byte observations using multibyte and escaped text, bounded fake compaction and fixed oversized errors.
- Use synchronized fakes to verify cancellation, deadline classification, resource unwinding, unknown dispatch outcomes and absence of surviving owned tasks.
- Run the existing offline verifier. Preserve domain isolation and persistence independence, and enforce application isolation from infrastructure with Import Linter. The literal difference between the existing verifier and the mentor's make check or npm run check remains subject to mentor acceptance.

## Approved file scope

- backend/app/domain/agent.py
- backend/app/application/__init__.py
- backend/app/application/agent_runner.py
- backend/tests/test_agent_contracts.py
- backend/tests/test_agent_runner.py
- backend/pyproject.toml for import contracts
- backend/verify.py for contract reporting
- This specification
