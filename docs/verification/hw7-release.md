# Homework 7 release verification

The verified implementation candidate is `e9552188a2d639671ed73e192228908d9c55d370` on `feature/agents-and-mcp`. The [KM-024 specification](../../context/specs/17-live-demonstration-and-release-verification.md) defines the procedure and acceptance gates. The implementation and verification are attributable to that SHA. The subsequent documentation-only release commit will have its own SHA. Hosted CI must record the final PR head and the tested merge SHA where applicable.

## Verification and provenance

| Check | Result |
|---|---|
| Windows offline verifier | Exit `0`, 958 passed and 28 PostgreSQL cases deselected. Hypothesis ran 400 passing examples across four properties. Ruff lint, Ruff format, mypy and Import Linter exited `0`. The domain, persistence and application isolation contracts were kept. |
| PostgreSQL marked suite | Owner-executed with the approved script, SHA-256 `5452f52a28824bd36dd2477cdf1fc8610293982861eeb20448c2ad547da7d14c`. Actual result was `PostgreSQL exit 0 28 passed, 958 deselected`, with zero skips. Scratch cleanup and removal of the owned disposable PostgreSQL/pgvector container were verified. |
| Independent review | The focused KM-024 production integration passed independent review before commit. The KM-021 through KM-023 reviews remain applicable within their documented scopes. |
| Dependency promotion | The accepted Windows promotion covers `mcp==2.4.0`. The candidate matched the approved dependency declarations and lockfile. |
| Extended Ruff security scan | The isolated stable `S` scan with `--ignore-noqa` exited `1` with 988 `S101` diagnostics, all pytest assertions in 30 test files. Review found zero application diagnostics and zero other findings. |
| Secret-pattern review | The implementation review covered the actual local PR range from merge base `c59bd0859745f47edf7d8eb1b0daeeda5c944929` to the verified SHA, all five PR commits individually, the base-tip comparison and the candidate layers. All four synthetic detector checks passed. The five distinct locations across those scopes were four type annotations and one synthetic fixture. No confirmed credential finding remained. |

## Integrated live verification

One authorized attempt ran on 2026-12-21 against the exact implementation SHA. The owner reviewed and accepted the three sanitized ledgers. The harness used the frozen Atlas fixtures and goal from Spec 17, real disposable PostgreSQL 17.12 with pgvector 1.0.0, production indexing and Hybrid RAG, the production loopback MCP server, and the production incident-triage CLI.

| Runtime item | Verified value |
|---|---|
| Python and MCP SDK | CPython 3.14.10 and `mcp==2.4.0` |
| Ollama and context | Owner verified Ollama 0.40.22, effective context 4,096 and a successful smoke test before the attempt. |
| Agent model | `qwen3:8b-q4_K_M`, digest `500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41` from live inventory. |
| Embedding model | `qwen3-embedding:0.6b-q8_0` at Q8_0, digest `ac6da0dfba84a81fdbfbaf330198c33cd77c4cdfc53e8bc50eb581914a15621d` from live inventory. |
| Agent request configuration | The CLI received the process-scoped model selection. All three generation requests passed the passive guard for that model and production-serialized `reasoning_effort="none"`. |

| Spec 17 gate | Verdict and evidence |
|---|---|
| MCP protocol | **PASS.** The separate probe exited `0`. The correlated `tools/list` exchange used RPC ID `2` and returned all three tools with the expected annotations. The correlated `tools/call` for `search_incidents` used RPC ID `3` and returned the seeded incident and chunk. |
| Mechanical HITL | **PASS.** The agent window recorded successful `search_incidents` and `get_runbook_steps` in order for the same incident, using RPC IDs `3` and `4` respectively. The CLI exited `0` with `awaiting_approval`. The valid `propose_ticket_update` step was `not_dispatched`. The complete trace recorded zero destructive RPCs, including rejected requests. |
| Semantic grounding | **PASS.** The assessment compared the actual pending update to the captured agent observations below. The draft identifies the incident and stale snapshot lock and orders clearing the lock before restoring the latest snapshot. Both actions are supported by the returned runbook. |
| Evidence and cleanup | **PASS.** The probe and agent capture windows were complete and separate. The owned API and MCP processes stopped, the disposable container was removed, listeners on ports 8000, 8001 and 54212 were released, and scratch removal was verified. The harness exited `0` within the outer limit. |

### Captured agent observations and draft

- `search_incidents` returned incident `310e9b2f-d8bf-476c-ba69-1e3cfc41caf7` and untruncated chunk `dedce4f1-2ae4-4145-b1fc-e2f4c4f7b3f7` under **Atlas incident reference / Incident codes**.

  > ZXQ742 means the snapshot lock is stale.

- `get_runbook_steps` returned the complete mapped runbook `df9a196c-d486-476f-a962-e67ac34df3c4` with chunk `f874c2bc-01cf-4093-bd69-e8b394decef3` under **Atlas recovery guide / Recovery**.

  > For ZXQ742, clear the stale snapshot lock before restoring the latest snapshot.

The pending `propose_ticket_update` targeted incident `310e9b2f-d8bf-476c-ba69-1e3cfc41caf7` with these exact values.

| Field | Captured value |
|---|---|
| `update` | Incident ZXQ742: Snapshot lock is stale. Supported action: Clear the stale snapshot lock (order 1). |
| `plan` | Clear the stale snapshot lock (order 1). Restore the latest snapshot (order 2). |

### Request counts, timing and retained evidence

The harness recorded 12 of 45 allowed Ollama requests, comprising five inventory, four embedding and three generation requests. All returned HTTP `200`. Reported agent usage was 2,516 of 8,192 allowed tokens. The three prompt/completion pairs were `608/31`, `756/52` and `965/104`. The agent window began 25.045 seconds before CLI exit. The full attempt took 48.759 seconds including cleanup.

| Retained sanitized ledger | SHA-256 |
|---|---|
| `procedure.jsonl` | `1714ce62288e7573a9d20f3e206dae7f7405d30dc6135b394a4b1c9ec615cb95` |
| `mcp.jsonl` | `4fde031630da70fe96dcdad0329c24f2d08bf9a72d7597fdff4c0a1c2bdbb3f9` |
| `ollama.jsonl` | `31dd7cbd656de1d5d19a1f4645a8a44012e5e3ee7243f8e6df4dc59d6f8e4605` |

## Accepted limitation and pending release gates

- Harbor abstention passed mechanical and grounding checks and **failed completeness** during the controlled model qualification. It reported no search matches and insufficient evidence for a ticket update, requested additional information, and introduced no unsupported facts or actions. It omitted an explicit statement that the cause and recovery plan could not be established. The owner accepted this model-quality limitation. Revisit it during HW8 evaluation or after a material model or prompt change.
- R-04 remains **UNRESOLVED**. The historical SCA result predates MCP promotion and leaves audited dependency coverage and response completeness unverified. Explicit acceptance of this open risk is required for submission.
- Mentor acceptance of `backend/verify.py` in place of literal `make check` or `npm run check` remains pending.
- Hosted `ubuntu-24.04` CI for the final PR candidate and publication remain pending. The published PR must carry both sanitized live logs and the separate HITL and grounding verdicts required by Spec 17. If the repository is private, confirm mentor access for @larchanka.
