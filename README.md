# myQwen4Serve

Qwen4-35B-A3B serving on NVIDIA Ampere SM80 with vLLM, DFlash2 tree verification, FP8 KV, and a Seal2/HiSparse host cache. DP3 runs one replica per GPU. Hybrid DP2 runs one TP2 replica plus one TP1 replica.

## Benchmarks

Measured on three NVIDIA CMP 170HX GPUs (40 GiB each). Throughput is **output tokens per second over the full request or wave**, including time to first token.

### Peak throughput

| Clients | Input / output tokens per client | Temperature | Peak tok/s | Median tok/s |
|---:|---:|---:|---:|---:|
| 1 | 73 / 384 | 0.6 | **321.8** | 147.5 |
| 24 | 70 / 384 | 0.0 | **2,642.6** | 2,586.7 |

DP3, thinking on, cold cache, three repeats per row. [Settings and raw results](benchmarks/README.md#peak-repeats)

### Coding throughput by concurrency

DP3, cold cache, 512 output tokens per client. Each cell is the median of three waves.

| Concurrent clients | Temp 0.0 tok/s | Temp 0.6 tok/s |
|---:|---:|---:|
| 1 | 202.5 | 160.3 |
| 3 | 509.2 | 471.9 |
| 6 | 977.3 | 871.1 |
| 12 | 1,692.6 | 1,596.3 |
| 18 | 2,028.3 | 1,919.4 |
| 24 | **2,373.9** | **2,211.8** |

[Run ranges, settings, and raw results](benchmarks/README.md#concurrency-and-temperature)

### Cached-context throughput

| Configuration | Clients | Input / output tokens per client | Cache reuse | Aggregate tok/s | Passkeys found |
|---|---:|---:|---|---:|---:|
| DP3 | 24 | ~13.8K / 384 | 13,824 tokens per client | **1,890.9** | — |
| DP3 | 12 | ~66K / 384 | 94.4% of input tokens | **1,068.4** | 12/12 |
| Hybrid DP2 | 12 | ~1M / 256 | 999,936 tokens per client | **106.86** | 7/12 |
| Hybrid DP2 | 12 | ~1M / 512 | 999,936 tokens per client | **245.63** | 1/12 |

The 24-client result is a three-wave median. The other rows are individual waves. [Cache comparison](benchmarks/README.md#prefix-cache-reuse) · [Long-context results](benchmarks/README.md#concurrent-cached-histories)

## How it works

- **Speculative decoding** uses a DFlash2 tree selector and a verifier that tracks ancestor state for GDN, QSA and PLE. [Kernel and serving architecture](docs/ARCHITECTURE.md)
- **Tiered KV** keeps FP8 KV for active attention and stores older pages in a packed host pool. Each replica has its own KV pool and can reuse a history when the proxy sends its follow-up to the same replica.
- **Replica routing** supports DP3 and Hybrid DP2. The proxy can route requests using prefix affinity and current load.

## Run the stack

### 1. Build SM80 CUDA Kernels
The launchers require a Qwen4-capable vLLM image, the target and DFlash2 checkpoints, and the external Seal2 overlay and resolver. Reproducing the measured deployment also requires matching the runtime overlays. See [benchmark setup](benchmarks/README.md#setup).

Build the tree kernels inside the vLLM CUDA image. SM80 is the default.
```bash
docker run --rm --entrypoint bash --gpus all \
  -v "$PWD/kernels:/src" \
  "$VLLM_IMAGE" /src/build_kernels.sh
```

Run the tree kernel checks.
```bash
docker run --rm --entrypoint python3 --gpus '"device=0"' \
  -v "$PWD/kernels:/src" -e PYTHONPATH=/src/tree_pkg \
  "$VLLM_IMAGE" /src/test_tree_kernels.py
```

### 2. Launch the 3-GPU DP3 Swarm + Proxy
```bash
export VLLM_IMAGE="<your-qwen4-vllm-image>"
export MODEL_DIR="/path/to/Qwen4-35B-A3B"
export DRAFTER_DIR="/path/to/Qwen4-35B-A3B-DFlash2"
export SEAL2_OVERLAY="/path/to/seal2-hisparse-overlay"
export SEALKV_SRC="/path/to/seal2-sm80/src"
export RESOLVER_SO="/path/to/qwen4_seal2_resolver.so"

# Start 3x TP1 replicas on GPUs 0, 1, 2 (:18150, :18151, :18152)
./serve/launch_dp3.sh start

# Start the workload- & prefix-affinity proxy on :18042
SWARM_BACKENDS="http://127.0.0.1:18150@5,http://127.0.0.1:18151@5,http://127.0.0.1:18152@4" \
  python3 -u ./serve/swarm_proxy.py
```

### Reproduce the short coding waves

Run on the serving host after all three DP3 replicas are healthy.

```bash
python3 benchmarks/bench_dp3_repeat.py --out dp3-code-repeat.json
```

See the [benchmark guide](benchmarks/README.md) for the larger suites, metric definitions, and reproducibility limits.

## License

[Apache 2.0](LICENSE).
