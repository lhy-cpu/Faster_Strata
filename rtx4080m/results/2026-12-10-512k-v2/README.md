# Qwen4 throughput and teacher forcing, 2026-12-10

RTX 4080 Laptop GPU (12 GB), i9-13900HX, 32 GB DDR5, Ubuntu 24.04, driver 595.112 and CUDA 12.8, with IOMMU enabled. Model is Qwen4-35B-A3B abliterated UD-IQ4_XS. Each arm had a **524,288-token configured context** and the longest measured prompts were **127,548–127,554 tokens**.

| Arm | Engine | Prefill chunk | Speculative depth | MTP head | CPU worker setting |
|---|---|---:|---:|---|---|
| stock | q4_lite 0.1.75.1 | 4096 | 2 | MTP off | engine default |
| v1 | tuned q4_lite with 2 MiB pinned-memory path | 8192 | 3 | original | engine default |
| v2 | tuned q4_lite with 2 MiB pinned-memory path | 8192 | 3 | Q4_0 | 19 |

All three used int8 K/V with 16,384 resident cells and a 512 MiB VRAM reserve. The MTP arms used the model's layer 40 and a draft minimum probability of 0.5.

## Throughput

Three rounds per arm with a fresh server and a decode warm-up before each arm. Arms ran stock, v1, v2 in rounds 0 and 2 and in reverse order in round 1. Greedy requests had thinking disabled. The four short requests asked for 256 output tokens. The 4K, 16K and 32K prompts asked for 32 tokens, and the 128K-class prompt asked for up to 128. The runner selected a fresh text offset per round. Rates below are medians in tokens per second.

| Request | stock decode | stock prefill | v1 decode | v1 prefill | v2 decode | v2 prefill |
|---|---:|---:|---:|---:|---:|---:|
| `chat` | 101.5 | 234.7 | 141.6 | 234.4 | 147.9 | 244.1 |
| `code` | 109.7 | 241.6 | 172.8 | 237.6 | 176.8 | 255.8 |
| `zh` | 99.7 | 247.9 | 134.7 | 219.6 | 148.8 | 231.8 |
| `json` | 115.5 | 286.9 | 158.4 | 232.8 | 158.2 | 243.4 |
| `pp4k` | 96.3 | 2772.8 | 137.3 | 2972.4 | 146.0 | 2978.5 |
| `pp16k` | 112.8 | 3499.5 | 151.2 | 4440.7 | 161.2 | 4481.7 |
| `pp32k` | 108.8 | 3448.9 | 148.8 | 4433.0 | 155.9 | 4428.7 |
| `pp128k` | 92.8 | 3188.6 | 121.7 | 4091.1 | 124.1 | 4093.7 |

[Per-request timing records](timings.jsonl) carry the engine's prompt and decode rates, input and output token counts, and elapsed HTTP request time in seconds. Each tuned arm produced a byte-identical greedy completion to stock on 5 of 24 requests.

## Teacher forcing

Held-text evaluation using 24 short spans (384 prompt plus 192 forced tokens each) and four long spans (12,288 prompt plus 128 forced tokens each). Stock A and B replayed the same stock engine to measure run-to-run variation.

| Arm | Scored positions | NLL (nats/token) | Top-1 accuracy | Argmax agreement with stock A |
|---|---:|---:|---:|---:|
| stockA | 5120 | 1.38795 | 68.09% | 100.00% |
| stockB | 5120 | 1.38689 | 67.99% | 96.33% |
| v2 | 5120 | 1.38814 | 68.07% | 95.53% |

[Teacher-forcing metrics](teacher-forcing.json) · [Benchmark procedure and config templates](../../bench/README.md). The historical corpus is unavailable with these records.
