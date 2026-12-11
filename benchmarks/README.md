# Benchmarks

## Setup

The runs in this repository used three NVIDIA CMP 170HX GPUs (SM80, 40 GiB each) and a host with 91.99 GiB of RAM. DP3 uses three independent TP1 replicas. Hybrid DP2 uses a TP2 replica and a TP1 replica. A replica's configured context limit and the number of retained histories are separate measurements.

The repeated DP3 coding run used Qwen4-35B-A3B, DFlash2 with tree verification enabled, BF16 activations, FP8 main KV, and the Seal2/HiSparse host tier. Vision was enabled in the serving profile and the test sent text inputs. All three workers reported the same local vLLM image ID, `sha256:c8a34503f3dd366c9994f46ca9d440e48b6bd2090c71660fec88410a7961f7ff`. The image, model weights, and external Seal2/HiSparse dependencies are required to reproduce this serving stack. The image ID identifies the measured build and the repository launchers show the expected overlay layout.

[Seppia](https://github.com/sfumato-ai/seppia#benchmarks) separates in-process measurements from HTTP SSE results and publishes workloads, setup, and raw results. We follow that reporting structure. The sweeps here use the repository's own prompts, hardware and weights. A direct comparison would require a shared prompt suite, transport, model weights, cache conditions and hardware.

## Metrics

| Metric | Definition |
|---|---|
| Wall output tok/s | API-reported completion tokens across a wave divided by wall time from launch to last stream close. Includes TTFT and the slowest requests. |
| Per-request decode tok/s | Completion tokens minus the first token, divided by time from the first visible content or reasoning event to stream close. |
| TTFT | Client request start to first visible content or reasoning event. |
| Prefix hit | Cached input tokens reported by the API. Host activity is a separate HiSparse counter. |
| Passkey retrieval | Fixture's exact string check. It measures retrieval on that prompt. |

Some historical receipts use the field `overlapped_decode_agg_tok_s` for the sum of individual request rates. Each request has its own time interval, so the sum does not measure throughput over a common clock.

## DP3 cold coding waves

Three runs at each concurrency, measured directly against the replicas using HTTP SSE. Requests were assigned round-robin with the starting replica rotated across repeats. At one client, each repeat used the first coding prompt on a different replica. Temperature was 0, prompts had 79–91 input tokens, all submitted requests returned 512 output tokens, and all reported zero cached input tokens. One untimed warmup request ran on each replica before measurement.

| Clients | Wall output tok/s, median | Range across 3 waves | Per-request decode tok/s¹ | TTFT¹ |
|---:|---:|---:|---:|---:|
| 1 | 215.8 | 187.1–286.6 | 222.1 | 70.7 ms |
| 12 | 1,685.5 | 1,567.3–1,693.3 | 159.9 | 217.7 ms |
| 24 | 2,366.2 | 2,308.0–2,385.6 | 113.3 | 256.7 ms |

¹ Median of the three per-wave medians.

```bash
python3 benchmarks/bench_dp3_repeat.py --out dp3-code-repeat.json
```

[Per-request results](results/dp3-code-repeat.json) · [Earlier scaling sweep](results/myqwen4serve-dp3-metrics.json)

## Single-client prompt suites

Historical DP3 run on one replica over HTTP SSE. Each suite used different prompts. These rows report the mean across prompts and the fastest individual request.

| Suite | Temperature | Prompts | Output cap | Mean decode tok/s | Fastest decode tok/s | Median TTFT |
|---|---:|---:|---:|---:|---:|---:|
| Short | 0.0 | 4 | 512 | 154.6 | 164.2 | 75.4 ms |
| Short | 0.6 | 4 | 512 | 171.4 | 184.6 | 74.1 ms |
| Code | 0.0 | 4 | 1,024 | 216.4 | 251.8 | 73.5 ms |
| Code | 0.6 | 4 | 1,024 | 198.7 | 209.3 | 77.5 ms |
| Math | 0.0 | 3 | 1,024 | 263.1 | 278.8 | 85.3 ms |
| Math | 0.6 | 3 | 1,024 | 310.6 | 329.5 | 76.4 ms |

[Single-client receipt](results/myqwen4serve-dp3-metrics.json)

## Cached contexts and retrieval

The 66K wave and the 1M waves came from different runs. The 1M receipt used eight agents on TP2 and four on TP1. Priming took 914.65 s and finished before the timed waves.

| Configuration | Cached workload | Output tokens / request | Wall output tok/s | Median TTFT | Prefix hits | Passkeys found |
|---|---|---:|---:|---:|---|---:|
| DP3 | 12 × ~66K | 384 | 1,068.4 | 1.355 s | 746,496 / 790,896 tokens | 12/12 |
| Hybrid DP2 | 12 × ~1M | 256 | 106.86 | 15.852 s | 999,936 tokens per request, 12/12 | 7/12 |
| Hybrid DP2 | 12 × ~1M | 512 | 245.63 | 3.893 s | 999,936 tokens per request, 12/12 | 1/12 |

These are individual waves. The 1M results show KV reuse under concurrent load. Retrieval at that depth remains unreliable on this fixture.

[DP3 66K receipt](results/myqwen4serve-dp3-metrics.json) · [Hybrid DP2 1M receipt](results/swarm-3gpu-full-12x1m.json)

## Tree-verifier ablation

Historical single-GPU linear DFlash2 versus tree verification, using the 98K draft vocabulary and a 384-token output cap. Each row comes from one wave per arm.

| Clients | Temperature | Linear wall output tok/s | Tree wall output tok/s | Change |
|---:|---:|---:|---:|---:|
| 1 | 0.0 | 278.6 | 287.2 | +3.1% |
| 1 | 0.6 | 228.0 | 319.3 | +40.0% |
| 4 | 0.0 | 284.7 | 367.0 | +28.9% |
| 4 | 0.6 | 497.4 | 538.3 | +8.2% |
| 8 | 0.0 | 725.3 | 767.0 | +5.7% |
| 8 | 0.6 | 654.0 | 760.0 | +16.2% |

[Linear receipt](results/tree-ab-A_base_98k.json) · [Tree receipt](results/tree-ab-B_tree_N7_cg_exact.json) · [Ablation harness](bench_tree_ab.py)

The topology snapshots in [DP2](results/dp2-3gpu-superopt-bench.json) and [DP3](results/dp3-3gpu-superopt-bench.json) are retained as diagnostics. They cover different workloads and concurrency levels. A topology speedup claim would need paired runs at the same client count, with the same prompt set, cache state, and background traffic.
