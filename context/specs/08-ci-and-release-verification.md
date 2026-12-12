# KM-014 — CI and Release Verification

## Scope and approvals

Complete Homework 5 release verification using the existing backend. After approval of this specification, implementation is limited to `.github/workflows/backend-verification.yml`, `README.md`, and `.env.example`. Application code, tests, dependencies, the lockfile, and the verification runner are outside that scope.

Stage 2 authorizes creation of this specification only. The Dependency Approval Gate covers the exact CI provisioning below. Local installation or synchronization, workflow execution, Docker operations, temporary live instrumentation, live Ollama requests, model unloading, push, and PR creation require separate authorization as applicable.

## CI

Create one verification job on `ubuntu-24.04` with `timeout-minutes: 15` and `permissions: { contents: read }`. Trigger on `pull_request` targeting `main`, `push` to `main`, and `workflow_dispatch`.

| Action | Immutable commit | Release comment | Inputs |
| --- | --- | --- | --- |
| `actions/checkout` | `3d3c42e5aac5ba805825da76410c181273ba90b1` | `v7.0.1` | `persist-credentials: false` |
| `astral-sh/setup-uv` | `36300bab3f61b84e19f32b6bd26b7897f3c7e951` | `v10.4.2` | `version: "0.13.10"`, `enable-cache: "false"`, `checksum: "bf65ac1a0af10f92c522d91ac096c7c0a39657647b155577e7836c2cbbb4526c"` |

Run these commands from the repository root, with provisioning and verification in separate steps.

```sh
uv python install 3.14.10
uv sync --locked --directory backend
./backend/.venv/bin/python -I -S -B backend/verify.py
```

Capture `uv --version` and `./backend/.venv/bin/python -I -S -B --version` in the CI log. Require uv 0.13.10, CPython 3.14.10, all five runner stages passing, and successful temporary cleanup. Propagate nonzero exit codes. Provisioning uses the network and the existing lockfile, including development dependencies. The verification step requires no external services and runs without application secrets, a live provider, or a database. The hosted runner retains network access. Use no Actions dependency cache or service containers.

## Local release verification

1. Reconfirm the candidate revision. Run the [mandatory Windows verification](../../README.md#local-backend-verification) with the existing backend interpreter. Record all five outcomes, both import contracts, pytest and Hypothesis counts, and cleanup. Investigate unexplained differences from the accepted baseline of 412 passed, 11 deselected, and 400 passing Hypothesis examples.
2. Run the [complete PostgreSQL suite](../../README.md#postgresql-integration-tests) against disposable PostgreSQL 17.12 with tmpfs storage, an ephemeral loopback port, synthetic credentials, and explicit `KM_TEST_POSTGRES_DSN`. Require all 11 existing integration tests to pass with no skips.
3. Use a fresh disposable instance for live checks. Create a temporary allowlisted copy of the backend source and migrations outside the checkout. Exclude real dotenv files and use explicit child environments with only required OS settings, synthetic database settings, and approved loopback Ollama settings. Before live traffic, verify that the application and instrumentation import from the temporary copy and dependencies resolve from the approved environment. Apply migrations and seed synthetic documents through the API. Start real Uvicorn on loopback with one worker and no reload. Keep development databases outside this procedure.
4. Run L1–L8 in order. For L1, collect complete SSE frames over TCP and timestamp them on receipt. Require HTTP 200 with `text/event-stream` and the [KM-013 event sequence](07-sse-and-http-api-integration.md#sse-contract) for a successful tool read. Observe progress before inference completes. Verify real PostgreSQL retrieval, one naturally selected authorized read, matching call and result IDs, one validated five-field `answered` final with the fact available only from the additional source and its correct citation, then normal EOF.
5. For L8, close the client TCP connection after `generating` while the outbound provider operation is observed in flight. Require server-side disconnect detection, workflow cancellation, HTTP operation closure, task and database connection cleanup, and no retry or terminal-send attempt after disconnect detection. Compare cleanup to the [KM-013 delivery rules](07-sse-and-http-api-integration.md#deadline-and-delivery-rules) and the existing five-second cleanup grace. Check health afterward. A request that finishes before disconnect detection is inconclusive and may be repeated once within budget. Backend cancellation establishes local cleanup only. Provider GPU inference cessation requires separate provider evidence.
6. Clean up from success and failure paths. Stop only owned processes and containers, account for connections and scratch directories, and report cleanup failures and retained diagnostics. Publish sanitized diagnostics without credentials, DSNs, raw prompts, responses, or unrestricted subprocess output.

## Live campaign

Verify Ollama 0.40.22, `qwen3:4b-instruct`, model ID prefix `0edcdef34593`, and active context against the previously observed 4,096 tokens. Proceed with that target only. Preserve the 3,584-byte serialized request cap, 128-token planner cap, 768-token final cap, 180-second workflow deadline, and existing application retry and fitting policies. Record cold or warm status from observed model residency. If residency is unknown, record it as unverified. Unloading requires separate approval.

| ID | Scenario | Nominal requests |
| --- | --- | ---: |
| L1 | Ordinary ASCII, real HTTP tool workflow, cold start when verifiable and authorized | 2 |
| L2 | Short ASCII direct generation as a control | 1 |
| L3 | Near-limit ASCII direct generation | 1 |
| L4 | Ordinary multilingual direct generation as a control | 1 |
| L5 | Near-limit multilingual direct generation with quotes, backslashes, newlines, and mixed scripts | 1 |
| L6 | Near-limit planning with bounded offers and natural correlated tool continuation | 2 |
| L7 | Constructed worst-case fitting correlated continuation with the largest fixed validation feedback | 1 |
| L8 | Real-network disconnect during direct generation | 1 |
| | **Total** | **10** |

Run sequentially within 30 minutes and at most **16 actual provider HTTP attempts**, including transport and validation retries, repeats, and inconclusive attempts. Set one monotonic deadline at campaign start. Route every inference send, including L7, through the same temporary outbound transport guard and shared counter. Immediately before delegating each send to the real transport, reject expired or exhausted requests and reserve one slot atomically. Count the slot even if the attempt fails or is cancelled. Disable transport retries and redirects below the guard, as in the production adapter. Prove with a synthetic transport that the guard blocks a seventeenth attempt and an expired attempt before either reaches the transport. If coverage of an outbound path cannot be established, pause the campaign. At the deadline cancel active verification work and perform cleanup without further inference.

Follow the [KM-011 context envelope](05-llm-adapter-and-structured-outputs.md#context-envelope) and [KM-012 exact request budgeting](06-document-context-and-safe-tool-calling.md#exact-request-budgeting). Before live traffic, measure direct, planning, successful and error continuation, and reserved feedback forms using the production builders. Exercise the maximum allowed call-ID length and argument escaping. Verify that oversized indispensable history fails before transmission. Size near-limit fixtures to the largest useful fitting request under the input ceilings, including feedback reservation. For L7 use the production serializer and a synthetic correlated exchange, preserving the real request shape. Treat L7 as evidence about that shape only. If L6 yields no usable natural proposal, allow at most one repeat within the shared budget.

Put independent synthetic markers near both ends of the disclosed evidence and require both values in the answer without revealing them in the question. Use both sources in continuation cases. Record identity, active context, actual outbound and reserved retry bytes, disclosed evidence sizes, per-attempt available prompt and completion counts, total tokens when available, finish reason, latency, validation outcome, marker correctness, and citations. Compare short and near-limit controls. Investigate plateaued usage, lost markers, length termination, and provider truncation indicators using safe provider metadata where available. A missing marker alone cannot establish truncation. Successful retrieval supports only the tested inputs. Record missing usage and inconclusive evidence as incomplete. Escalate material truncation evidence before acceptance and obtain approval before changing any operational limit or introducing a tokenizer.

## Release security and documentation

Reconfirm the merge base with the intended `main` before reviewing the final candidate. The established local baseline is `ca01761c5a0b993533d19b1e591be2e0faa47762`. Resolve a changed base before claiming full PR coverage.

- Review the complete base-to-candidate diff and applicable staged, unstaged, and approved untracked changes. Inspect metadata before content. Review additions in every relevant feature-branch commit, including later removals. Apply the [KM-009 secret-pattern procedure](04-verification-and-engineering-constraints.md#full-pr-secret-pattern-review) with the Homework 5 range. Validate detection and redaction with synthetic controls and report exclusions and safe findings.
- Run the existing [extended Ruff security scan](03-security-baseline-and-guardrails.md#static-analysis) against application, tests, and `verify.py`. Review findings individually. Check workflow pins, checksum, permissions, credential persistence, and absence of unsafe event interpolation. Preserve [R-04](04-verification-and-engineering-constraints.md#accepted-sca-limitation) as **UNRESOLVED** under the accepted SCA limitation. Use the existing security tools.
- Update README implementation status, CI and release procedures, actual evidence, and limitations. Update `.env.example` to describe optional local answer workflow settings and retain placeholders and defaults. Verify relative links, anchors, commands, and claims against the candidate. Keep Linux, live, and cold-start status tied to recorded evidence.

## Release acceptance

| Milestone | Required evidence |
| --- | --- |
| Implementation complete | Review confirms the three-file implementation scope and the approved workflow configuration. |
| Local release verification complete | Windows checks and the complete PostgreSQL suite pass, security findings are resolved or explicitly accepted, documentation checks pass, and R-04 remains unresolved. |
| Live integration verification complete | L1 demonstrates live tool calling, validated citation, and incremental SSE. L8 demonstrates bounded local cancellation and cleanup. Context results have measured evidence, with material uncertainty or truncation escalated for owner disposition. Account for all owned resources and report observed cold-start status. |
| PR published | Separately authorized publication identifies the reviewed range and feature HEAD. |
| Hosted CI passed | A real GitHub-hosted run succeeds for the final candidate or its PR merge revision. Record the run link, runner, actual versions, feature HEAD, and tested revision. Opening the PR may be required for the first run. Manual dispatch requires the workflow on the default branch. |
| Homework 5 accepted | The owner reviews the final PR evidence covering implemented requirements, automated and hosted results, real model execution, tool calling, SSE, and limitations. Distinguish current runs, accepted historical evidence, constructed probes, and incomplete or skipped checks. |
