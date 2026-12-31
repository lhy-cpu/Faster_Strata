# Gyro-S throughput and teacher forcing, 2026-12-16

Same host as the [Qwen4 tests](../2026-12-10-512k-v2/README.md). Model is Qwen3.8-Flash-Next Gyro-S abliterated TQ1_0. Context was **262,144 tokens**. Stock used the 0.1.73 engine and kept K/V in VRAM. Tuned arms used the local flash_next engine. Its streaming arm kept 32,768 K/V cells resident, with the full K/V backed by host memory. L3 prefetch was off for all throughput arms. The benchmarks used greedy requests with thinking disabled and warmed each fresh server before measurement.

## Short prompts

Two rounds with the order reversed in the second round. The `final` arm uses the tuned streaming config from this test. Rates are medians in tokens per second.

| Request | stock decode | stock prefill | final decode | final prefill |
|---|---:|---:|---:|---:|
| `chat` | 39.9 | 42.1 | 45.7 | 37.6 |
| `code` | 46.7 | 46.1 | 45.8 | 41.2 |
| `zh` | 33.2 | 38.7 | 35.9 | 35.7 |
| `json` | 44.5 | 42.4 | 43.0 | 37.3 |
| `pp4k` | 27.8 | 483.1 | 29.5 | 603.5 |
| `pp16k` | 31.8 | 630.9 | 39.0 | 1401.9 |
| `pp32k` | 34.8 | 618.8 | 42.0 | 1521.3 |

[Per-request timing records](short-timings.jsonl)

## Long prompt

Each arm ran once on the same 241,883-token prompt. The baseline ran in its own invocation. The tuned streaming and tuned VRAM arms ran in that order in a second invocation. Completion lengths were 54–56 tokens. Wall time covers the entire request, including decode.

| Arm | Prompt tokens | Completion tokens | Prefill (tok/s) | Decode (tok/s) | Request wall time (s) |
|---|---:|---:|---:|---:|---:|
| stock | 241,883 | 56 | 561.0 | 28.9 | 433.42 |
| stream | 241,883 | 55 | 1740.3 | 33.2 | 140.82 |
| vram | 241,883 | 54 | 566.1 | 27.7 | 429.36 |

The separate `--kv-grow` attempt rejected the long prompt because there was insufficient VRAM to grow K/V.

[Per-request timing records](long-timings.jsonl)

## CPU expert worker sweep

Separate series based on the tuned streaming DFlash2 launch profile. `base` uses engine-default workers. `w23` sets 23 workers. `w23t96` sets 23 workers and 96 pool tasks. Short-prompt rates are three-round medians in tokens per second.

| Request | base decode | base prefill | w23 decode | w23 prefill | w23t96 decode | w23t96 prefill |
|---|---:|---:|---:|---:|---:|---:|
| `chat` | 53.9 | 52.2 | 58.5 | 58.3 | 54.2 | 53.7 |
| `code` | 56.5 | 59.5 | 61.1 | 66.4 | 61.0 | 62.5 |
| `zh` | 45.1 | 47.3 | 48.9 | 57.4 | 48.9 | 54.6 |
| `json` | 54.1 | 49.8 | 59.4 | 55.9 | 59.6 | 57.3 |
| `pp4k` | 35.3 | 1101.7 | 37.6 | 1081.9 | 38.8 | 970.2 |
| `pp16k` | 53.0 | 1807.1 | 49.8 | 1697.5 | 53.7 | 1709.1 |
| `pp32k` | 65.0 | 1916.4 | 65.8 | 1958.4 | 64.7 | 1967.1 |

The long comparison is one run per arm.

| Arm | Prompt tokens | Completion tokens | Prefill (tok/s) | Decode (tok/s) | Request wall time (s) |
|---|---:|---:|---:|---:|---:|
| base | 241,883 | 55 | 1759.6 | 34.2 | 139.37 |
| w23 | 241,883 | 54 | 1778.3 | 40.6 | 137.62 |

[Short timing records](workers-short-timings.jsonl) · [Long timing records](workers-long-timings.jsonl)

## Teacher forcing

Held-text evaluation with 5,120 scored positions per arm. Stock A and B replayed the same engine. The `new` arm uses the tuned engine with 32,768 K/V cells resident.

| Arm | Scored positions | NLL (nats/token) | Top-1 accuracy | Argmax agreement with stock A |
|---|---:|---:|---:|---:|
| stockA | 5120 | 1.48239 | 67.56% | 100.00% |
| stockB | 5120 | 1.48133 | 67.32% | 96.00% |
| new | 5120 | 1.48427 | 67.50% | 96.11% |

[Teacher-forcing metrics](teacher-forcing.json) · [Benchmark procedure](../../bench/README.md). The historical corpus is unavailable with these records.
