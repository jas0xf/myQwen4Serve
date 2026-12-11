# myQwen4Serve

Qwen4-35B-A3B serving on NVIDIA Ampere SM80 with vLLM, DFlash2 tree verification, FP8 KV, and a Seal2/HiSparse host cache. DP3 runs one replica per GPU. Hybrid DP2 runs one TP2 replica plus one TP1 replica.

## Measured highlights

All rates below use **completion tokens ÷ elapsed wall time**, from request or wave launch to the last stream close. The input column shows actual tokens per request. The DP3 serving limit is **1,048,576 tokens per request**.

| DP3 workload | Clients | Input / output tokens per request | Sampling and cache | Wall output tok/s |
|---|---:|---:|---|---:|
| Tree-verifier systems prompt | 1 | 73 / 384 | Temp 0.6, thinking on, 0 cached tokens | **321.8 peak** · 147.5 median over 3 runs |
| Raw systems prompt burst | 24 | 70 / 384 | Temp 0, open `<think>` prompt, EOS ignored, 0 cached tokens | **2,642.6 peak** · 2,586.7 median over 3 waves |
| Short coding | 24 | 80–91 / 512 | Temp 0, thinking on, 0 cached tokens | **2,373.9 median** over 3 waves |
| Long-input coding | 24 | 13,830–13,841 / 384 | Temp 0, thinking on, 13,824 cached tokens per request | **1,890.9 median** over 3 waves · 447.4 cold |

The paired tree ablation recorded **319.3 tok/s** with tree verification and **228.0 tok/s** with linear DFlash2 at one client, temperature 0.6, thinking on, and 384 output tokens. The earlier raw systems burst recorded **3,096 tok/s** at 24 clients with the same request parameters as the burst row above. That archive lacks per-request token and cache counts. The three fresh waves ranged from **2,509.6 to 2,642.6 tok/s**.

Hybrid DP2 also served twelve cached histories of about one million input tokens each. Both waves reused 999,936 tokens per request. At temperature 0 with the thinking block closed in the raw prompt, the 256- and 512-output-token waves delivered **106.86** and **245.63 wall output tok/s**, with exact passkey retrieval of **7/12** and **1/12**. [Benchmark settings, reproduction commands, and receipts](benchmarks/README.md)

## How it works

- **Speculative decoding** uses a DFlash2 tree selector and a verifier that tracks ancestor state for GDN, QSA and PLE. [Kernel and serving architecture](docs/ARCHITECTURE.md)
- **Tiered KV** keeps FP8 KV for active attention and stores older pages in a packed host pool. Each replica has its own KV pool and can reuse a history when the proxy sends its follow-up to the same replica.
- **Replica routing** supports DP3 and Hybrid DP2. The proxy can route requests using prefix affinity and current load. The direct-replica throughput rows above used round-robin assignment.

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
