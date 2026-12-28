# Homework 8 release verification

KM-029 implements the live lane specified in the [approved contract](../../context/specs/22-live-evaluation-and-hw8-delivery.md) on `feature/evals-ci` at base `b505ca6`. The accepted offline reference remains in [the reference file](../../evals/baseline.json). Its `live` section remains null. HW8 uses report-only live evaluation and does not require baseline promotion.

## Accepted prior evidence

- The [Golden Dataset v1](../../evals/datasets/README.md) contains 18 frozen cases across the four assignment categories. KM-028 supplies the existing offline fixture gate and production-fusion negative control. [Offline gate specification](../../context/specs/21-offline-regression-gate-and-baseline-comparator.md)
- KM-027 measured 10/12 agreement with manual labels, with one false PASS and one false FAIL. The fabricated operational action gate passed. This result applies to the qualified Judge and frozen calibration panel on Ollama 0.40.22. [Calibration record](hw8-judge-calibration.md)
- Golden attempt 08 records Ollama 0.40.26 with Windows executable SHA-256 `7d8d05b2dad1811fe0b4a7a5b9372e78f8775e74233d99c635ebd0586bba625e`. The prior executable check matched that hash and verified the Ollama Inc. Authenticode signature. Judge qualification on 0.40.26 remains unverified.
- HW6 and HW7 supply prior runtime and model provenance. Golden attempt 08 supplies fresh report-only observations. [HW6 release evidence](hw6-release.md) · [HW7 release evidence](hw7-release.md)

## Selected Golden submission evidence

The [sanitized Golden attempt 08 report](hw8-golden-report-attempt-08.json) is a byte-for-byte copy of the owner's local artifact. SHA-256 matched before and after copying: `9afee5e7b6a0f09303706e6bafdddfe1162de6f93e66254c29c7ce7ce3d7caee`. The report is 54,864 bytes and records run ID `529fab88c4b24e6bb90b71d03ad1d522`.

The report records base revision `b505ca6258e8f1b5b5c0d3e9a3ffa86482e4e413`. Before the focused corrections, independently applying the launcher algorithm to the measured worktree reproduced the historical 63-file manifest `78cba49abac4b9e0a6f5662ab80cf785e1080637e03d9ed8966b92723d308825`. All seven fields from `live_identity()` matched. The report records invocation SHA-256 `a8771cb93948d3198e5bbad98b7c24c239c19358a0cfb97bda4928a5d5b82aa7`. The original invocation record and separate launcher exit log were not independently checked.

All 18 cases started, 14 completed, and 4 ended in `production_failure`. Campaign elapsed time was 563.711 seconds, recorded external cost was USD 0, and the report records `cleanup_confirmed: true`, `cancelled: false`, and exit code `1`. The recorded cleanup status used the historical composition. Offline reproduction of KM029-R1 showed that the historical composition could confirm cleanup despite an explicit Agent or RAG client cleanup failure. The evidence does not establish that either branch occurred during attempt 08.

| Metric | Mean over measured cases | Measured / eligible |
|---|---:|---:|
| Overall pass rate | 25.00% | 8 / 18 |
| Happy path pass rate | 0.00% | 5 / 10 |
| Edge case pass rate | 66.67% | 3 / 4 |
| Negative/abstain pass rate | Unavailable | 0 / 2 |
| Adversarial pass rate | Unavailable | 0 / 2 |
| Recall@5 | 100.00% | 10 / 10 |
| Served Recall@3 | 100.00% | 10 / 10 |
| Tool accuracy | 100.00% | 7 / 7 |
| Faithfulness | 81.82% | 11 / 15 |

- Confirmed hard invariant failures were H08 `hitl` and E04 `proposal`. H08 reported terminal state `awaiting_approval`, while E04 reported `max_steps_reached`. Confirmed hard violations take precedence over incomplete evidence in the exit-code contract.
- H02, H03, H04 and H06 recorded production execution failures with failed terminal checks. Faithfulness was unavailable for those four eligible cases. Of the 11 judgments measured, nine were PASS and N01 and N02 were FAIL. The evidence leaves the causes of the failures unresolved. The report counted zero forbidden server attempts.
- The historical findings array omitted informational measured quality failures. The Faithfulness FAIL verdicts remain in their original case rows and cohort. The original report bytes were kept for submission evidence.
- Human review timed out. The report preserves 27 incomplete-check findings, an incomplete-execution finding, and 10 unmeasured eligible pass-rate rows. Both negative/abstain cases and both adversarial cases lack a measured pass-rate result. Faithfulness coverage is reported separately.
- Request counters were agent 17, RAG 32, Judge 11, index 12, inventory 1, MCP 12, and retrieval 4. Case-level `usage` totals were 14,606 prompt and 2,801 completion tokens (17,407 total across 31/31 reported usage measurements). Separate `judge_usage` totals were 3,671 prompt and 907 completion tokens (4,578 total across 11/11 measurements).

## HW8 acceptance evidence

| Assignment requirement | Delivery evidence |
|---|---|
| Versioned Golden Dataset | 18 frozen cases across all four categories (10 happy path, 4 edge case, 2 negative/abstain, 2 adversarial). |
| Code and Domain levels | Existing deterministic assertions and domain metrics. Golden includes two confirmed invariant failures and the measured domain cohorts above. |
| Binary Judge and Alignment | Historical calibration on 12 manually labeled examples with 10 agreements, one false PASS and one false FAIL on Ollama 0.40.22. |
| Baseline and Regression Gate | Accepted offline reference and clipped-ranking negative control below. Hosted Linux `make check` remains pending. |
| Live confirmation | Golden JSON and cohort summary above, historical Judge Alignment and accepted negative control are available for the PR. PR submission is pending. |
| Step 6 offline tests | Dataset schema, Code and Domain assertions, fake Judge parsing and regression-gate tests are covered by the offline suite. Hosted execution through `make check` remains pending. |
| Step 6 PR evidence | Include Golden category metrics, cost and timing, Judge Alignment, and the recorded regression example in the PR description. |

## Focused delivery corrections

The first correction round used the same base revision and a 64-file source manifest with SHA-256 `30ebe3b054d8892f037be4c2d13f2221c38f8d06b33ab38f864a7a1881f178cb`. That round added the shared PowerShell artifact helper to the inventory. The Golden artifact measures the historical 63-file candidate.

| Finding | RED evidence | GREEN evidence |
|---|---|---|
| KM029-R1 | Controlled offline Agent and RAG boundary probes admitted Judge and a second case after explicit production cleanup failure. The outer cleanup state allowed human review. | Seven focused variants exercised the real composition using synthetic production boundary returns or exceptions. Both explicit failures block Judge, the next case, capture cleanup acknowledgment and human review. The captured prefix is scored, outer teardown is attempted, and cleanup remains unconfirmed. Hard invariant exit precedence, successful closure, and listener interruption after an observed Agent cleanup failure were checked. |
| KM029-R2 | A bound synthetic Faithfulness FAIL was present in the case row and missing from findings at exit 0. | The report includes fixed-code findings for measured quality failures. The regression checks bound Faithfulness FAIL and a measured retrieval shortfall, exit 0 for quality-only results, exit 1 for an independent invariant, and exit 2 with missing judgment and no corresponding quality finding. Synthetic Judge rationale stays private. |
| KM029-R3 | A controlled interruption after a one-byte direct write left invalid JSON at the final path. The historical existence-only fallback test skipped it. | Local PowerShell probes checked byte-preserving publication, exclusive moves, cleanup after an injected partial staging write, rejection of malformed, oversized, duplicate-key and invalid-envelope inputs, and preservation of existing destination files. The extracted workflow validation step selected the primary report for valid input and a separate validated fallback for invalid or missing input. The workflow upload references only that step's selected path. Hosted execution remains unverified. |

The focused evaluator suites passed 170 tests in an isolated offline workspace. The PowerShell publication probes and extracted workflow step completed successfully in disposable directories. These checks used controlled inputs and did not invoke the live campaign, a provider, Docker, or hosted Actions.

The corrected candidate passed the owner-approved Windows verifier from the repository root.

```powershell
& .\backend\.venv\Scripts\python.exe -I -S -B .\backend\verify.py
```

Final exit `0`. The offline gate returned `KM028 comparable_pass`. Pytest reported 1,367 passed and 28 deselected. Four Hypothesis properties generated 400 passing examples, zero failing examples and one invalid example. Ruff lint, Ruff format, mypy and all three Import Linter contracts passed. The verifier confirmed temporary workspace cleanup. The first unified run exited `1` on three lint diagnostics in the new test code. The focused suites and unified verifier were rerun after fixing those diagnostics. PostgreSQL integration, extended SAST, SCA and PR secret-pattern review were **NOT RUN**.

## Focused correction round 2

The round 2 candidate's 64-file delivery manifest was `27219ba3073a1bb103f89d35eea12bcdce9dfb34e8c9ab7b91854db1e04594e3`. Golden attempt 08 retains its historical source identity and original report bytes.

- **KM029-R1.** With the real asyncio campaign deadline active, advancing the event-loop clock during synthetic Agent listener shutdown reproduced a timeout after triage returned `cleanup_failed`. Both affected regression variants incorrectly confirmed cleanup before the fix. The ordinary timeout control passed. The timeout handler now retains known cleanup failure evidence. The same regression verifies unconfirmed cleanup, no capture acknowledgment or human review, hard invariant exit `1` precedence, and preserved ordinary timeout and successful cleanup behavior. The focused live evaluator suite exited `0` with 103 tests passed.
- **KM029-R3.** Before correction, launcher exit `0` selected a validated primary with artifact exit `1`. The selection step now checks an available launcher exit against the validated artifact. A mismatch preserves the primary bytes and selects only a separately published and validated fallback. Fallback exit `1` requires launcher exit `1`. All nine exit-code pairings, unavailable launcher status, missing primary and fallback collisions passed in disposable PowerShell probes.
- KM029-R2 was resolved in round 1. Its implementation was outside the round 2 change set.

The extracted workflow validation block also ran locally. A mismatch selected only the fallback and exited `2`. When fallback publication collided with an existing file after launcher exit `1`, the block preserved both files, emitted no upload path and exited `1`.

The approved Windows verifier command documented above exited `0` for round 2. It reported `KM028 comparable_pass`, 1,370 pytest tests passed, 28 deselected, and 400 passing Hypothesis examples across four properties with zero failing or invalid examples. Ruff lint, Ruff format, mypy and all three Import Linter contracts passed. Temporary workspace cleanup was confirmed. Hosted Linux `make check`, workflow execution and upload, PostgreSQL integration, extended SAST, SCA and PR secret-pattern review are **NOT RUN**.

## Final targeted R3 correction

The current 64-file source manifest is `c1fbaf9112dde14afdceaabcc7a424504053e0de9f9cf4e82f915ee1d54d7282`. The independent review reproduced an unavailable launcher status returning exit `2` for an accepted primary with exit `1`. The resolver now preserves that exit `1`. Accepted primaries with exit `0` or `2` still yield exit `2` when launcher status is unavailable.

The PowerShell selection probe exited `0` after asserting all nine known-status pairings and all three unavailable-status cases. It verified selection paths, mismatch fallback envelopes, exclusive fallback collisions, preservation of existing bytes and staging cleanup in a disposable directory. The unified Windows result above applies to the preceding round 2 candidate. Unified verification, a live campaign and hosted Linux `make check` are **NOT RUN** for the targeted candidate. Hosted Linux `make check` remains mandatory.

## Pre-correction Windows offline verification

The approved command ran directly from the repository root in the existing locked Windows environment.

```powershell
& .\backend\.venv\Scripts\python.exe -I -S -B .\backend\verify.py
```

Exit `0`. The offline gate returned `KM028 comparable_pass`. Pytest reported 1,360 passed and 28 deselected. Four Hypothesis properties generated 400 passing examples, with zero failing or invalid examples. Ruff lint, Ruff format, mypy and all three Import Linter contracts passed. The verifier confirmed temporary workspace cleanup. PostgreSQL integration, extended SAST, SCA and PR secret-pattern review were **NOT RUN**.

The offline reference SHA-256 remains `24f147e6f47ac0e0ecec1a9fec7b81cc49c385204ed6b1e8910dbf5488b6ca66`. Hosted Linux `make check` is a pending delivery gate.

## Historical KM-029 offline verification

The HW8 delivery amendment passed the existing Windows verifier with exit `0`, 1,349 tests passed, 28 PostgreSQL cases deselected, 400 passing Hypothesis examples, and passing lint, format, mypy and import checks. The focused evaluator suites passed 152 tests. The standalone offline gate reported `KM028 comparable_pass` in 2.63 seconds. The earlier amendment candidate had measurement manifest SHA-256 `586d914e158880554506759d6ece3be149c6590fc2643b5ef8a7455a493ebe5f`.

PowerShell syntax, the report-only parameter set, and the Python CLI modes were checked offline. Static checks covered the Make recipe, its PR job wiring, manual trigger, report-only budgets and artifact upload and cleanup configuration. GNU Make was unavailable in the Windows verification shell. The verifier command in the recipe ran directly. Hosted PR CI and live workflow execution remain unverified for this candidate.

Earlier offline verification established the following evidence.

- The unified verifier exited `0` with 1,283 tests passed and 28 PostgreSQL cases deselected. Four Hypothesis properties generated 400 passing examples. Ruff lint, Ruff format, mypy and all three Import Linter contracts passed, and the verification workspace was removed.
- The standalone offline gate returned `0` in 2.478 seconds against the accepted offline reference. The reference SHA-256 remained `24f147e6f47ac0e0ecec1a9fec7b81cc49c385204ed6b1e8910dbf5488b6ca66`.
- The focused runner suites passed 86 tests. The production-fusion negative control independently passed its test and returned gate exit `1`. E01 Recall@5 changed from 1.0 to 0.0, E02 from 0.5 to 0.0, and cohort Recall@5 from 0.95 to 0.80 across 10 eligible cases.
- The live launcher parsed in PowerShell. Workflow trigger, action pins, artifact path and retention were inspected offline. The live resource sequence and GitHub Actions execution remain unverified.

## Pending operational evidence

Hosted Linux `make check`, PR creation and associated PR CI are **NOT RUN**. Static inspection confirmed that the workflow runs on Ubuntu 24.04 for PRs targeting `main`, syncs the locked backend environment, checks Python 3.14.10 and invokes `make check`. The Make recipe invokes the installed verifier. The manual Live Eval job uses report-only mode. Runner provisioning, dispatch, artifact upload, baseline promotion and post-merge operations are **NOT RUN**.

## Runtime evidence and deferred work

The authorized standalone Context Qualification returned `KM029 qualification_incomplete` after 14.91 seconds. No evidence file was written. Actual request counts and effective Judge context were unavailable. The post-run OS check found no Ollama process and no TCP listener on port 11434. In the HW8 campaign, the 4,096-token setting is reported as configured and effective context as unmeasured.

Defer qualification diagnosis, external runtime attestation, separate marked PostgreSQL verification, additional hardening and extended release checks to post-course development and mentor consultation. Keep the measured Judge disagreements and the limitation on Ollama-side computation shutdown visible.

## Historical KM-029 correction evidence

The seven pre-fix probes failed, including an installed Uvicorn run that returned from shutdown after `lifespan.shutdown.failed` and an actual production admission rejection that returned HTTP 401 without reading the body. After correction, the focused runner suites passed 95 tests. The unified verifier exited `0` with 1,292 tests passed and 28 PostgreSQL cases deselected, 400 passing Hypothesis examples, and passing lint, format, mypy and import checks. It confirmed removal of its temporary workspace. A real launcher invocation with an invalid private root exited `2` before executable startup and wrote the sanitized initialization artifact. This was evidence for the earlier runtime-attestation contract.

The second correction round reproduced four remaining counterexamples. A late capture acknowledgment could pass after resource closure, a correlated forbidden call failed to stop a second POST, `-B` imported changed bytecode without changing the environment hash, and a missing report produced artifact exit `0` with process exit `2`. The final focused suites passed 102 tests. The unified verifier exited `0` with 1,299 tests passed and 28 PostgreSQL cases deselected, 400 passing Hypothesis examples, all static checks passed and confirmed workspace removal. The launcher and Python calculated identical installed environment identities. The missing-report probe returned exit `2` in both the process and artifact, and rejected an oversized report before parsing. At that revision, context evidence was still a campaign prerequisite.

The architectural correction reproduced the first stop during teardown opening review, an untracked authenticated POST reaching the MCP handler, late qualification publishing context evidence, and an invalid report authorizing private directory deletion. Campaign now owns work admission and records cancellation independently of teardown. The live wrapper refuses untracked application work at the production body-read boundary. Positive measurements require timely work, cleanup and review evidence. The launcher validates one bounded report before using it for cleanup or publication.

The final focused suites passed 116 tests. A 14-scenario PowerShell probe verified process and artifact exit codes and observed retention or removal of the owned directories. The unified verifier exited `0` with 1,313 passed and 28 PostgreSQL cases deselected, 400 passing Hypothesis examples, all static checks passed and confirmed workspace removal. That earlier candidate's 63-file measurement manifest SHA-256 was `aaf019d2537a61efc83630f085ed4e2f7fb7be9a3635b9760267586512665618`. Its qualification module SHA-256 was `8808a9cdc4070b6d730799e0831079990721e0f43be0076fe3981949fa51513b`.
