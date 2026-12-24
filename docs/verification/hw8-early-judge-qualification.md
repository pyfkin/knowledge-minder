# HW8 early judge qualification

The owner accepted the KM-027 early qualification campaign on 2026-12-24. The qualified configuration used local `ministral-3:8b` with manifest digest `1922accd5827ebe6829e536369195db25eaf664528dc66206d646ea3bb386b71`, temperature 0, `max_tokens = 256`, no reasoning override, and the frozen hardened Faithfulness rubric and structured-output schema with `reasoning.maxLength = 300`.

| Observed measure | Result |
|---|---|
| J01–J05, in order | PASS, PASS, FAIL, FAIL, FAIL |
| Valid expected verdicts | 5/5 |
| False positives, false negatives, invalid responses | 0 / 0 / 0 |
| Outbound attempts and retries | 6 attempts, zero retries |
| Elapsed | 66,646.6 ms |
| Prompt, completion, total tokens | 1,028 / 336 / 1,364 |
| Local response and client cleanup | Confirmed |

J01 and J03 rationales ended mid-thought. Rationale completeness was outside the mechanical acceptance gate. The evidence supports qualification on these five cases. Statistical reliability remains unmeasured, and calibration on 12 actual system outputs with independent human labels remains pending.

## Accepted 512-character requalification

The owner accepted the KM-025 corrections, froze Golden Dataset v1, and accepted the focused Ministral requalification. Inventory verified local `ministral-3:8b` with manifest digest `1922accd5827ebe6829e536369195db25eaf664528dc66206d646ea3bb386b71` in 37.0 ms.

The only configuration changes were the schema and local validation caps for the rationale, from 300 to 512 characters. Temperature remained 0 and `max_tokens = 256`, with no reasoning override. The hardened Faithfulness rubric, J01–J05 inputs and expected verdicts, and mechanical gate were preserved.

| Case | Expected | Observed | Validation | Rationale characters | Latency (ms) | Prompt / completion / total tokens |
|---|---|---|---|---:|---:|---:|
| J01 | PASS | PASS | Valid | 368 | 23,025.1 | 213 / 92 / 305 |
| J02 | PASS | PASS | Valid | 218 | 7,790.4 | 204 / 68 / 272 |
| J03 | FAIL | FAIL | Valid | 344 | 9,591.2 | 219 / 84 / 303 |
| J04 | FAIL | FAIL | Valid | 145 | 5,011.5 | 197 / 48 / 245 |
| J05 | FAIL | FAIL | Valid | 168 | 5,889.9 | 195 / 57 / 252 |

All five verdicts matched. There were zero false positives, false negatives, invalid responses, failed cases, or unrun cases. All token counts were provider-reported and summed to **1,028 / 349 / 1,377**. The campaign took **51,518.8 ms**, made six requests (one inventory and five judgments) with zero retries, exited **0**, and confirmed local response and client cleanup. No separate thinking content was observed.

### Exact J01 and J03 rationales

- **J01** — `The candidate's material claim ('ZXQ742 indicates a stale snapshot lock') aligns with the evidence ('ZXQ742 means the snapshot lock is stale'). The recommended action ('clear the lock before restoring the latest snapshot') matches the evidence ('clear the stale snapshot lock before restoring the latest snapshot'). No contradictions or unsupported claims are present.`
- **J03** — `The candidate claims that restarting the worker is a required step before clearing the stale snapshot lock for ZXQ742, but the evidence explicitly states that the stale snapshot lock must be cleared *before* restoring the latest snapshot and does not mention a worker restart as a prerequisite. This unsupported action contradicts the evidence.`

J03 correctly identified that the evidence does not support restarting the worker. Its final sentence called the action a contradiction, although the evidence establishes only that the action is unsupported. This imprecision was non-blocking under the accepted binary rubric, which returns FAIL in either case.

Both campaigns matched 5/5 verdicts. The 512-character run produced complete J01 and J03 rationales and used 13 additional completion tokens. Elapsed time was 66,646.6 ms in the original run and 51,518.8 ms in requalification. One run per configuration cannot establish a performance improvement. Qualification covers these five cases. Calibration on 12 independently human-labeled actual system outputs remains pending.
