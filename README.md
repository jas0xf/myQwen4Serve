# myQwen4Serve

**2,366 output tok/s at 24 concurrent coding requests** on three NVIDIA CMP 170HX 40 GiB GPUs. That is the median of three cold HTTP streaming waves, with a range of 2,308–2,386 tok/s and 512 output tokens per request. [Raw runs](benchmarks/results/dp3-code-repeat.json)

myQwen4Serve runs Qwen4-35B-A3B on vLLM for Ampere SM80. The stack includes DFlash2 tree verification, FP8 main KV and QSA indexing, Seal2 host KV through HiSparse, and a shared host memory mapping for the PLE table. The DP3 launcher runs one replica per GPU. Hybrid DP2 runs one TP2 replica plus one TP1 replica.

| Workload | Configuration | Measured result |
|---|---|---|
| Short coding, 1 client | DP3, one prompt repeated across 3 replicas | 222 tok/s median per-request decode |
| Short coding, 12 clients | DP3, 3 waves | 1,686 tok/s median wall-clock aggregate |
| Short coding, 24 clients | DP3, 3 waves | 2,366 tok/s median wall-clock aggregate |
| 12 cached histories of about 1M tokens each | Hybrid DP2, 8 TP2 + 4 TP1 | 107 aggregate tok/s at 256 output tokens per request and 246 aggregate tok/s at 512. All 12 hit the 999,936-token prefix in both waves. Exact passkey retrieval was 7/12 and 1/12, respectively. |

Short coding used local prompts of 79–91 input tokens at temperature 0. Wall-clock aggregate counts all output tokens divided by the time from launching the wave until the final stream closes. The long-context row uses a separate setup and fixture. [Benchmarks, setup, and receipts](benchmarks/README.md)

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
