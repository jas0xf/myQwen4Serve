# myQwen4Serve

**High-Throughput, Multi-1M-Context Serving Stack for Qwen4-35B-A3B on Ampere SM80 GPUs**

`myQwen4Serve` is a production-hardened serving stack, custom SM80 CUDA/Triton kernel suite, and workload-aware 3-GPU router built on top of vLLM V1 for **Qwen4-35B-A3B** (hybrid Gated DeltaNet + QSA Sparse Attention + PLE n-gram + MoE + DFlash2). It brings **FULL-CUDA-Graph Optimal Tree Speculative Verification**, **Seal2 2-bit Packed HiSparse KV**, **SM80 Software FP8 QSA Indexing**, and **Shared `/dev/shm` UVA Engram Offload** to budget Ampere SM80 hardware (**3× NVIDIA CMP 170HX 40 GiB**, 91 GiB host RAM, zero NVLink).

---

## Headline Highlights

| Strength | Measured Result | Hardware & Setup | Receipt |
|---|---|---|---|
| **Single-Client (`c=1`) Peak Decode** | **`329.5 tok/s`** HTTP SSE (`math`, `t=0.6`, `4.59 tok/r`) · **`335.2 tok/s`** controlled A/B (`t=0.6`) · **`376.4 tok/s`** at 128K (TP2) | 1× CMP 170HX (SM80), `THINK_ON`, FULL CUDA graphs | [`myqwen4serve-dp3-metrics.json`](benchmarks/results/myqwen4serve-dp3-metrics.json) · [`tree-ab-B_tree_N7_cg_exact.json`](benchmarks/results/tree-ab-B_tree_N7_cg_exact.json) |
| **3-GPU Aggregate Peak Throughput** | **`2,430.2 tok/s`** wall-clock / **`2,750.2 tok/s`** overlapped decode (`c=24` unique cold HTTP SSE, `112.7 tok/s` med/req) · **`3,384.8 tok/s`** decode (`3,096.0` E2E) warm-prefix `c=24` burst | 3× CMP 170HX **DP3** (`3× TP1`, zero PCIe AllReduce) | [`myqwen4serve-dp3-metrics.json`](benchmarks/results/myqwen4serve-dp3-metrics.json) · [`dp3-3gpu-superopt-bench.json`](benchmarks/results/dp3-3gpu-superopt-bench.json) |
| **Massive Multi-1M Agent Capacity** | **`12.45×` 1M-token sessions** (`13,065,807` usable KV tokens) with **`12.2 GiB` free host RAM**; **`12/12`** simultaneous `66K` needle resumes at **`1,933.6 tok/s`** (`159.4 tok/s` med/agent); **`12/12`** full `1M` (`999,936`-tok) agent resumes at **`799.5 tok/s`** sum (`16.3 GiB` min free RAM) | 3× CMP 170HX + 91 GiB host RAM (Seal2 2-bit HiSparse + shared UVA Engram) | [`myqwen4serve-dp3-metrics.json`](benchmarks/results/myqwen4serve-dp3-metrics.json) · [`swarm-3gpu-full-12x1m.json`](benchmarks/results/swarm-3gpu-full-12x1m.json) |
| **Optimal Tree Verification Gain** | **`+42.2%`** (`c=1, t=0.6`), **`+28.9%`** (`c=4, t=0.0`), **`+16.2%`** (`c=8, t=0.6`), `pos0` lifted **`60% → 89–95%`** | Zero CPU sync, 100% lossless (`temp=0` & `temp>0`), Mamba boundary safe | [`tree-ab-A_base_98k.json`](benchmarks/results/tree-ab-A_base_98k.json) · [`tree-ab-B_tree_N7_cg_exact.json`](benchmarks/results/tree-ab-B_tree_N7_cg_exact.json) |
| **Long-Context Accuracy & Speed** | **270K context (`270,304` tok)**: **`222.5 tok/s`** warm decode, **`296 ms`** warm TTFT (`99.64%` cache hit), **Needle = `100%`** · **260K forced host spill**: **`281.7 tok/s`**, **Needle = `100%`** | Seal2 2-bit packed host + SM80 FP8 QSA Indexer | [`myqwen4serve-dp3-metrics.json`](benchmarks/results/myqwen4serve-dp3-metrics.json) · [`seal2-sm80fp8idx-b2048-260k-needle-fullcg.json`](benchmarks/results/seal2-sm80fp8idx-b2048-260k-needle-fullcg.json) |

---

## Architecture Overview

```mermaid
flowchart LR
    Client["OpenAI / Anthropic Clients\n(Streaming Agents, Compactions, Stateless Jobs)"] --> Proxy["swarm_proxy.py (:18042)\nSticky 1M Prefix Hash · KV Guard · Workload Isolation"]

    Proxy -->|"Streaming Sessions &\nLarge Compactions (weight 5)"| G0["GPU 0 (:18150) — TP1\n4.15× 1M Seal2 · Tree Verify (N=7)\nSM80 FP8 Indexer · FULL CUDA Graph"]
    Proxy -->|"Streaming Sessions &\nLarge Compactions (weight 5)"| G1["GPU 1 (:18151) — TP1\n4.15× 1M Seal2 · Tree Verify (N=7)\nSM80 FP8 Indexer · FULL CUDA Graph"]
    Proxy -->|"Stateless ephemeral_buf\nIsolation (weight 4, cap < 6)"| G2["GPU 2 (:18152) — TP1\n4.15× 1M Seal2 · Tree Verify (N=7)\nSM80 FP8 Indexer · FULL CUDA Graph"]

    G0 <--> SHM["Shared /dev/shm UVA Engram\n(19.4 GiB mapped ONCE — saves 38.8 GiB RAM)"]
    G1 <--> SHM
    G2 <--> SHM

    G0 <--> H0["Seal2 2-Bit Host Pool\n12.4 GiB (4.36M tok)"]
    G1 <--> H1["Seal2 2-Bit Host Pool\n12.4 GiB (4.36M tok)"]
    G2 <--> H2["Seal2 2-Bit Host Pool\n12.4 GiB (4.36M tok)"]
```

### Core Innovations
1. **FULL-CUDA-Graph Optimal `N`-Node Tree Verification** ([`kernels/tree_selector.cu`](kernels/tree_selector.cu), [`kernels/tree_gdn_mtp.cu`](kernels/tree_gdn_mtp.cu), [`kernels/tree_verify_state.py`](kernels/tree_verify_state.py)): Runs an exact best-first tree selector over DFlash2's `7×16×16` conditional transition lattice in `~4 µs` (1 warp/req), verifies arbitrary topologies across GDN, PLE, RoPE, and HiSparse QSA inside FULL CUDA graphs with zero CPU sync, and compacts winning KV/hidden states in-place. Includes automatic Mamba block-boundary safety (`2304`/`6912`).
2. **Seal2 2-Bit Packed HiSparse KV + Per-Frame Mean Dedup**: Compresses host-tiered KV `6.78×` vs BF16 (`12.4 GiB` host -> `4.15×` 1M tokens per GPU) and cuts 2,048-row PCIe gather payload `2.62×` (`0.268 ms`, `2.59×` faster than native BF16).
3. **SM80 Software FP8 QSA Indexer** ([`kernels/qsa_prepare.py`](kernels/qsa_prepare.py), [`kernels/qsa_indexer.py`](kernels/qsa_indexer.py)): Bit-exact `fp32 -> e4m3fn` encoder + 6-instruction inline-PTX `e4m3fn -> fp16` unpack on Ampere SM80, cutting 1M indexer VRAM `2.0×` (`672 MB -> 336 MB`) and latency `1.33×`.
4. **Shared `/dev/shm` UVA Engram Table** ([`overlays/common_ngram_embedding.py`](overlays/common_ngram_embedding.py)): Maps Qwen4's `19.4 GiB` n-gram table once across all 3 DP3 containers, saving `38.8 GiB` host RAM.
5. **Zero-AllReduce Symmetric DP3 (`3× TP1`) + Proxy Isolation** ([`serve/launch_dp3.sh`](serve/launch_dp3.sh), [`serve/swarm_proxy.py`](serve/swarm_proxy.py)): Eliminates PCIe AllReduce overhead (`+65–107%` aggregate vs DP2 under load) while isolating stateless `~3K` cold prefills onto GPU 2 so interactive streaming agents on GPUs 0 & 1 never stall.

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for deep technical details.

---

## Benchmark Methodology

Our benchmark harness ([`benchmarks/bench_myqwen4serve.py`](benchmarks/bench_myqwen4serve.py)) follows the measurement conventions of **Seppia / `llm-serving-bench` v3.3**, **Strata**, and **Basalt**:
- **Transport**: Live OpenAI-compatible HTTP SSE (`stream=True`, `stream_options={"include_usage": True}`) with full server, tokenizer, HTTP, and reasoning-parser overhead included.
- **Metrics**:
  - **TTFT (ms)**: `t_first_content_or_reasoning_token - t_request_start`
  - **Decode tok/s**: `(completion_tokens - 1) / (t_end - t_first_token)` (exact reciprocal of ITL/TPOT)
  - **Wall-Clock Aggregate tok/s**: `sum(completion_tokens) / wall_time` (includes all cold prefill + straggler tail)
  - **Overlapped Decode Aggregate tok/s**: `sum(per_req_decode_tok_s)` (steady-state active decode bandwidth across concurrent streams)
  - **Max SSE Gap (ms)**: Worst inter-chunk stall seen by any client
  - **Speculative Acceptance**: Exact Prometheus counter deltas (`pos0` hit rate and `tok/round`)
- **Hardware**: `3× NVIDIA CMP 170HX` (SM80 GA100, 40 GiB HBM2e @ 1.49 TB/s, 250W TDP, PCIe Gen3/Gen4, no NVLink), `91.99 GiB` DDR4 host RAM, `Qwen4-35B-A3B` (mixed W4/W8/BF16, `THINK_ON`, multimodal enabled) + `Qwen4-35B-A3B-DFlash2` (`N=7` tree).

---

## Benchmark Results

### 1. Single-Client (`c=1`) Standard Suites (`short`, `code`, `math`, `agent`)

Measured on an idle single CMP 170HX (`:18150`) over HTTP SSE (`myqwen4serve-dp3-metrics.json`):

| Suite | Temp | `max_tokens` | Decode Mean | **Decode Peak** | E2E Mean | Median TTFT | Median TPOT | Max Gap | `tok/round` | `pos0` | Clean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `short` | `0.0` | 512 | `154.6 tok/s` | `164.2 tok/s` | `151.0 tok/s` | `75.4 ms` | `6.45 ms` | `29.1 ms` | `2.55` | `77%` | 4/4 |
| `short` | `0.6` | 512 | `171.4 tok/s` | `184.6 tok/s` | `167.0 tok/s` | `74.1 ms` | `5.84 ms` | `29.0 ms` | `2.55` | `76%` | 4/4 |
| `code` | `0.0` | 1024 | `216.4 tok/s` | **`251.8 tok/s`** | `213.0 tok/s` | `73.5 ms` | `4.64 ms` | `32.4 ms` | `3.21` | `88%` | 4/4 |
| `code` | `0.6` | 1024 | `198.7 tok/s` | `209.3 tok/s` | `195.8 tok/s` | `77.5 ms` | `5.04 ms` | `30.7 ms` | `2.98` | `86%` | 4/4 |
| `math` | `0.0` | 1024 | `263.1 tok/s` | **`278.8 tok/s`** | `257.6 tok/s` | `85.3 ms` | `3.82 ms` | `32.0 ms` | `4.42` | **`95%`** | 3/3 |
| **`math`** | **`0.6`** | **1024** | **`310.6 tok/s`** | **`329.5 tok/s`** | **`303.7 tok/s`** | **`76.4 ms`** | **`3.21 ms`** | **`31.9 ms`** | **`4.59`** | **`95%`** | **3/3** |
| `agent` (3-turn) | `0.0` | 384×3 | `205.0 tok/s` | `227.0 tok/s` | `186.4 tok/s` | `165.4 ms` | `4.88 ms` | `33.2 ms` | — | — | 3/3 |

> **Note on `c=1` ceiling**: In controlled single-GPU A/B testing (`tree-ab-B_tree_N7_cg_exact.json`, `384` tokens, `t=0.6`), `c=1` reached **`335.2 tok/s`** on one CMP 170HX (`+42.2%` over linear DFlash2's `235.7 tok/s`). In TP2 mode (`2× CMP 170HX`, `tp2-seal2-uva-hcfuse96-44gib-fullcg-128k.json`), `c=1` at 128K context reached **`376.4 tok/s`**.

---

### 2. Multi-Client Concurrency Scaling (`c = 1 → 24`, 3-GPU DP3)

![DP3 Concurrency Scaling](docs/scaling_chart.svg)

Measured across all 3 GPUs simultaneously (`max_tokens=512`, unique per-request cold prompt salts, HTTP SSE):

| Workload | Concurrency (`c`) | Wall-Clock Agg | **Overlapped Decode Agg** | Per-Agent Median | Median TTFT | Max SSE Gap | `tok/round` | `pos0` | Clean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `code` (`t=0.0`) | 1 | `181.8 tok/s` | `186.2 tok/s` | `186.2 tok/s` | `70.6 ms` | `30.2 ms` | `2.75` | `85%` | 1/1 |
| `code` (`t=0.0`) | 3 | `538.0 tok/s` | `670.1 tok/s` | `189.8 tok/s` | `85.2 ms` | `36.2 ms` | `3.15` | `87%` | 3/3 |
| `code` (`t=0.0`) | 6 | `983.7 tok/s` | `1,275.0 tok/s` | `203.1 tok/s` | `127.1 ms` | `84.3 ms` | `3.25` | `88%` | 6/6 |
| `code` (`t=0.0`) | 12 | `1,750.5 tok/s` | `2,038.0 tok/s` | `175.2 tok/s` | `256.4 ms` | `157.7 ms` | `3.18` | `88%` | 12/12 |
| `code` (`t=0.0`) | 18 | `2,050.1 tok/s` | `2,347.1 tok/s` | `130.7 tok/s` | `275.7 ms` | `165.5 ms` | `3.24` | `89%` | 18/18 |
| **`code` (`t=0.0`)** | **24** | **`2,430.2 tok/s`** | **`2,750.2 tok/s`** | **`112.7 tok/s`** | **`279.4 ms`** | **`154.1 ms`** | **`3.20`** | **`87%`** | **24/24** |
| `code` (`t=0.6`) | 12 | `1,606.3 tok/s` | `1,895.5 tok/s` | `157.1 tok/s` | `248.8 ms` | `157.3 ms` | `3.05` | `85%` | 12/12 |
| **`code` (`t=0.6`)** | **24** | **`2,231.5 tok/s`** | **`2,531.1 tok/s`** | **`103.9 tok/s`** | **`259.6 ms`** | **`160.6 ms`** | **`3.04`** | **`85%`** | **24/24** |
| `mixed` (`t=0.6`) | 12 | `1,410.8 tok/s` | `2,024.8 tok/s` | `153.8 tok/s` | `258.4 ms` | `163.8 ms` | `3.05` | `82%` | 12/12 |
| **`mixed` (`t=0.6`)** | **24** | **`2,019.6 tok/s`** | **`2,614.2 tok/s`** | **`99.5 tok/s`** | **`271.5 ms`** | **`158.0 ms`** | **`2.98`** | **`83%`** | **24/24** |
| *Warm-prefix `c=24` burst (`t=0.0`)* | *24* | ***`3,096.0 tok/s`*** | ***`3,384.8 tok/s`*** | *`152.5 tok/s`* | — | — | *`2.81`* | — | *[receipt](benchmarks/results/dp3-3gpu-superopt-bench.json)* |

---

### 3. Long-Context Scaling, Needle Retrieval & Multi-1M Agent Swarms (Strata / Seppia Standard)

| Scenario | Context Size | Cold Prefill Speed | Warm Cache Hit | Warm TTFT | Decode Speed | Needle Passkey | Receipt |
|---|---:|---:|---:|---:|---:|:---:|---|
| **66K Single Session (DP3)** | `65,833 tok` | `5,952 tok/s` (`11.06 s`) | `62,208 / 66,058` (`94.2%`) | `665 ms` | **`286.8 tok/s`** | **`PASS`** | [`myqwen4serve-dp3-metrics.json`](benchmarks/results/myqwen4serve-dp3-metrics.json) |
| **270K Single Session (DP3)** | `270,304 tok` | `5,675 tok/s` (`47.63 s`) | `269,568 / 270,549` (`99.64%`) | **`296 ms`** | **`222.5 tok/s`** | **`PASS`** | [`myqwen4serve-dp3-metrics.json`](benchmarks/results/myqwen4serve-dp3-metrics.json) |
| **260K Forced Seal2 Host Spill** | `260,025 tok` | `5,403 tok/s` (`48.12 s`) | `248,832 / 260,025` (`95.7%`) | `2.91 s` | **`281.7 tok/s`** | **`PASS`** | [`seal2-sm80fp8idx-b2048-260k-needle-fullcg.json`](benchmarks/results/seal2-sm80fp8idx-b2048-260k-needle-fullcg.json) |
| **12× 66K Cached Swarm Resume (DP3)** | **`790,896 tok`** (`12× 66K`) | — | **`746,496 / 790,896` (`94.4%`)** | `1.36 s` med | **`1,933.6 tok/s`** overlapped (`1,068.4` wall, **`159.4 tok/s`** med/agent, `301 ms` max gap) | **`12 / 12 PASS`** | [`myqwen4serve-dp3-metrics.json`](benchmarks/results/myqwen4serve-dp3-metrics.json) |
| **12× 1M Cached Swarm Resume (3 GPUs)** | **`12,000,000 tok`** (`12× 999,936`) | — | **`12/12` full `999,936`-tok hits** (`96.2–96.6%` HiSparse hot hit) | `15.9 s` med | **`799.5 tok/s`** sum (`76.5` med / `161.1` peak per 1M agent, **`16.3 GiB`** min free RAM) | Verified | [`swarm-3gpu-full-12x1m.json`](benchmarks/results/swarm-3gpu-full-12x1m.json) |

#### Memory Footprint & 1M Capacity Breakdown (91.99 GiB Host, 3× 40 GiB CMP 170HX)
- **GPU KV + Model**: `34.5 GiB` used / `~6.0 GiB` free VRAM per GPU at idle (`7.0 GiB` GPU KV + FP8 indexer + `22.2 GiB` W4/W8 weights + CUDA graphs).
- **Seal2 2-Bit Host Pool**: `3 × 12.4 GiB = 37.2 GiB` -> **`13,065,807` usable KV tokens (`12.45×` 1M-token sessions)** vs `< 1.8×` with naive BF16 KV (**6.78× capacity multiplier**).
- **Shared `/dev/shm` UVA Engram**: `19.4 GiB` mapped once across all 3 workers (saves `38.8 GiB`).
- **Steady-State Host RAM**: **`12.16–12.19 GiB` available** before and after the entire 4-suite benchmark (`0.00 GiB` new swap).

---

### 4. Controlled Ablation: Linear DFlash2 vs FULL-CUDA-Graph Optimal Tree (`N=7`)

![Tree Verification A/B](docs/tree_ab_chart.svg)

Identical CMP 170HX GPU, W8A16 + 98K draft vocab + FULL CUDA graphs ([`tree-ab-A_base_98k.json`](benchmarks/results/tree-ab-A_base_98k.json) vs [`tree-ab-B_tree_N7_cg_exact.json`](benchmarks/results/tree-ab-B_tree_N7_cg_exact.json)):

| Case | Linear (`TREE=0`) | **Optimal Tree (`TREE=1`, `N=7`)** | Speedup | `pos0` | `tok/round` |
|---|---:|---:|---:|---:|---:|
| `c=1, t=0.0` | `290.3 tok/s` | **`299.8 tok/s`** | `+3.3%` | `0.68 → 0.91` | `2.92 → 3.07` |
| `c=1, t=0.6` | `235.7 tok/s` | **`335.2 tok/s`** | **`+42.2%`** | `0.60 → 0.89` | `2.42 → 3.56` |
| `c=4, t=0.0` | `292.3 tok/s` | **`376.7 tok/s`** | **`+28.9%`** | `0.59 → 0.88` | `2.50 → 3.21` |
| `c=4, t=0.6` | `518.2 tok/s` | **`559.1 tok/s`** | `+7.9%` | `0.68 → 0.83` | `2.83 → 3.08` |
| `c=8, t=0.0` | `748.1 tok/s` | **`789.9 tok/s`** | `+5.6%` | `0.67 → 0.86` | `2.85 → 3.02` |
| `c=8, t=0.6` | `673.3 tok/s` | **`782.7 tok/s`** | **`+16.2%`** | `0.64 → 0.84` | `2.57 → 3.04` |

---

### 5. Topology Comparison: DP3 (`3× TP1`) vs DP2 (`TP2 + TP1`) & Proxy Isolation

- **Under active live cluster traffic**, switching from DP2 (`TP2+TP1`) to **DP3 (`3× TP1`)** delivered:
  - **`+65%` sum aggregate** (`1,774.2` vs `1,078.5 tok/s`) and **`+107%` wall-clock aggregate** (`1,328.3` vs `642.5 tok/s`) at `c=24` vs `c=20` (`t=0.6`).
  - **`+73% to +123%` interactive `c=1`** (`258.7` / `250.6 tok/s` on GPU 1 while GPU 0 simultaneously absorbed a live ~400K compaction).
- **Proxy Workload Isolation (`Suite 4`, `:18042`)**: While `4` concurrent clients hammered `:18042` with continuous `~3K` stateless cold non-streaming `ephemeral_buf` jobs (`16/16` HTTP 200 isolated to GPU 2), `2` simultaneous interactive streaming sessions through `:18042` received **`90.9 ms` max TTFT** and **`120.4 tok/s` mean decode**.

---

## Quick Start

### 1. Build SM80 CUDA Kernels
Run inside your vLLM CUDA container (targeting SM80 by default; override `CUDA_ARCH`/`SM_CODE` for SM86/SM89):
```bash
docker run --rm --entrypoint bash --gpus all \
  -v "$PWD/kernels:/src" \
  "$VLLM_IMAGE" /src/build_kernels.sh
```

Verify all 6 tree kernels pass numerical parity (`0.000000` max error):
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

### 3. Reproduce the Full Benchmark Suite
```bash
python3 -u ./benchmarks/bench_myqwen4serve.py \
  --suites single,scaling,longctx,isolate \
  --out ./benchmarks/results/myqwen4serve-dp3-metrics.json

# Regenerate SVG charts from JSON receipts
python3 ./benchmarks/plot_benchmarks.py
```

---

## Repository Layout

```text
myQwen4Serve/
├── kernels/            # Custom SM80 CUDA/Triton kernels + NVCC build script + 6-kernel parity test
├── overlays/           # Minimal read-only vLLM V1 bind-mount overlays
├── serve/              # Parameterized DP3 & DP2 launchers, workload-aware proxy, stall monitor, systemd units
├── benchmarks/         # Reproducible HTTP SSE benchmark suite, chart generator, & raw JSON receipts
└── docs/               # Technical architecture deep-dive & generated SVG charts
```

---

## License

Apache License 2.0 — see [`LICENSE`](LICENSE). Overlays extend upstream vLLM V1 modules under Apache-2.0.
