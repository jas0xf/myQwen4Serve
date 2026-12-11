# myQwen4Serve

Qwen4-35B-A3B serving on NVIDIA Ampere SM80 with vLLM, DFlash2 tree verification, FP8 KV, and a Seal2/HiSparse host cache. DP3 runs one replica per GPU. Hybrid DP2 runs one TP2 replica plus one TP1 replica.

## Performance

On three CMP 170HX GPUs in DP3, the highest verified end-to-end rates in our repeated tests were **322 output tok/s with one client** and **2,643 output tok/s with 24 clients**. The 24-client coding sweep reached a median of **2,374 output tok/s**.

Hybrid DP2 also completed two concurrent waves with **12 cached histories of about 1M tokens each**. All twelve reused their cached prefixes in both waves. Exact passkey retrieval was 7/12 and 1/12.

[Full benchmark tables, serving settings, commands, and raw results](benchmarks/README.md)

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
