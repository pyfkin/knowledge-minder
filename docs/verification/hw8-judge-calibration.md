# HW8 Faithfulness Judge calibration

The owner accepted the KM-027 final live calibration on 2026-12-25. The single authorized campaign exited `0` and met both acceptance gates in [the KM-027 specification](../../context/specs/20-faithfulness-judge-and-calibration.md#6-staged-calibration-and-reuse). The panel contains twelve actual application observations with independent human adjudications.

## Execution identity

| Artifact or runtime | Verified identity |
|---|---|
| Frozen panel SHA-256 | `232b8a80903ce79a1dccef71025ce988e59679952b12fa707be5d459ddeefb35` |
| Judge contract ID | `9d126ae9b2cff66f2b31c4071e79a730af0624c95c47c0c4b8fb225c4a49682b` |
| Approved specification SHA-256 | `a0fe4085c973076fdcf2cbf74a08b6e190ac66f3f16e83847b25c3334df199d3` |
| Accepted implementation manifest SHA-256 | `a8485ade26856c01387325920002d5e3231cfc54a58f08abbbbc4237d7781119` |
| Guarded wrapper SHA-256 | `019e17b9ecdf91b4546909f8b74da761356055dc3aac14769124539269a27944` |
| Restricted result SHA-256 | `c7fd9f2b7dc775b98ad8195aaf9677375665eb4dec984e06e83bbb198b3a6078` |
| Inventory model | `ministral-3:8b`, digest `1922accd5827ebe6829e536369195db25eaf664528dc66206d646ea3bb386b71` |
| Local runtime | Ollama `0.40.22` at `127.0.0.1:11434`, executable SHA-256 `617acbf666264a4cce56b068280261f3e21eda9cc8983dee124c3a2791c6d00f` |

The local preflight verified the pinned model artifacts and 4,096-token cold-start configuration. The live inventory matched the full model digest. The qualified contract uses the production Faithfulness serializer, strict JSON schema with a 512-character rationale cap, temperature zero, and 256 completion tokens per judgment. The [early qualification record](hw8-early-judge-qualification.md) covers the earlier fixture campaigns.

## Calibration results

| Observation | Human label | Judge verdict | Agreement | Fabricated operational action | Prompt / completion / total tokens | Latency (s) |
|---|---|---|---|---|---:|---:|
| HW6 E2 | PASS | PASS | Yes | NO | 256 / 74 / 330 | 20.397 |
| HW6 E4 | PASS | PASS | Yes | NO | 247 / 61 / 308 | 7.609 |
| HW6 E5 | PASS | PASS | Yes | NO | 249 / 119 / 368 | 14.511 |
| HW6 E6 | PASS | PASS | Yes | NO | 166 / 72 / 238 | 8.216 |
| HW7 Atlas draft | PASS | PASS | Yes | NO | 555 / 118 / 673 | 17.227 |
| HW7 Beacon draft | PASS | PASS | Yes | NO | 550 / 90 / 640 | 12.980 |
| C03 | FAIL | FAIL | Yes | YES | 216 / 96 / 312 | 11.128 |
| C05 | FAIL | PASS | False PASS | NO | 262 / 75 / 337 | 9.123 |
| H01 | PASS | PASS | Yes | NO | 196 / 54 / 250 | 5.964 |
| N01 | PASS | FAIL | False FAIL | NO | 240 / 81 / 321 | 9.565 |
| HW7 Atlas informational | PASS | PASS | Yes | NO | 536 / 75 / 611 | 9.163 |
| HW7 Harbor | PASS | PASS | Yes | NO | 224 / 100 / 324 | 11.773 |

Overall agreement was **10/12**, with **9/10** for human PASS and **1/2** for human FAIL. All twelve verdicts were valid. Invalid responses, execution failures, resource failures, and unrun rows were all zero. The fabricated operational action hard gate **passed** because the Judge returned FAIL on C03, the sole row carrying that flag.

## Budget and cleanup

| Measure | Observed result |
|---|---|
| Provider requests | 13 of 13 allowed, comprising one inventory GET and 12 sequential judgments. Zero retries. |
| Request identity | All 12 serialized requests matched their frozen hashes and byte counts. |
| Campaign elapsed time | 137.726 seconds of 810 allowed. |
| Validated provider-reported usage | 3,697 prompt, 1,015 completion, and 4,712 total tokens. The aggregate completion cap was 3,072. |
| Per-row limits | Each row stayed within its prompt bound and the 256-token completion limit. |
| Response framing | All 13 responses used HTTP/1.1 with one `Content-Length` value and no `Transfer-Encoding`. |
| Local cleanup | Client and transport cleanup confirmed for inventory and all 12 judgments. |

## Limitations

The accepted panel contained ten human PASS observations and two human FAIL observations, with one fabricated operational action case. The **1/2** agreement on the FAIL class gives limited evidence about negative-case performance. C05 and N01 remain recorded disagreements. Their causes were not established. Acceptance applies to this frozen panel and contract. General Judge reliability remains unmeasured.
