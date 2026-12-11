# myQwen4Serve

Qwen4-35B-A3B serving on NVIDIA Ampere SM80 with vLLM, DFlash2 tree verification, FP8 KV, and a Seal2/HiSparse host cache. DP3 runs one replica per GPU. Hybrid DP2 runs one TP2 replica plus one TP1 replica.

## Measured highlights

| Workload | Measured result | Setup |
|---|---:|---|
| Single-client tree verification | **321.8 output tok/s** peak | One CMP 170HX, temperature 0.6, 384 output tokens. Three fresh runs ranged from 132.4 to 321.8 tok/s. The archived paired run measured **319.3** with tree and **228.0** with linear DFlash2. [Fresh runs](benchmarks/results/dp3-tree-prompt-t06.json) · [Paired tree receipt](benchmarks/results/tree-ab-B_tree_N7_cg_exact.json) |
| Single-client math | **329.5 decode tok/s** peak | One CMP 170HX, temperature 0.6. Mean across three prompts was 310.6 tok/s. [Math receipt](benchmarks/results/myqwen4serve-dp3-metrics.json) |
| Single-client warm long context | **376.4 decode tok/s** peak | Two CMP 170HX GPUs in TP2, 122,960 input tokens with 117,504 cached. The two runs reached 364.9 and 376.4 tok/s. [TP2 receipt](benchmarks/results/tp2-warm-123k-summary.json) |
| 24 concurrent cold coding requests | **2,366 aggregate tok/s** median | Three CMP 170HX GPUs in DP3. Three waves ranged from 2,308 to 2,386 tok/s. [Repeat receipt](benchmarks/results/dp3-code-repeat.json) |
| 24 concurrent coding requests, cached 13.8K inputs | **1,891 aggregate tok/s** median | DP3, 384 output tokens per request. All 72 warm responses reused 13,824 tokens each across three waves. The matched cold median was 447 tok/s. [Paired cache benchmark](benchmarks/README.md#dp3-24-client-cache-comparison) |
| 24 concurrent requests, archived burst | **3,096 aggregate tok/s** observed | DP3, temperature 0, one 2.977 s wave. The archive has summary metrics and lacks per-request cache counts. [Burst receipt](benchmarks/results/dp3-3gpu-superopt-bench.json) |
| 12 cached histories of about 1M tokens each | **107 and 246 aggregate tok/s** | Hybrid DP2, 256 and 512 output tokens per request. All 12 reused 999,936 tokens in each wave. Exact passkeys were found in 7/12 and 1/12 replies. [1M receipt](benchmarks/results/swarm-3gpu-full-12x1m.json) |

Wall-clock output rates include prefill, queueing, and the slowest stream. Decode rates start at the first visible output event. The **222.1 tok/s** single-client coding median comes from a different, greedy workload and has its own row in the [benchmark guide](benchmarks/README.md).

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
