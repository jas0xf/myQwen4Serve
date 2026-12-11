# myQwen4Serve Technical Architecture

This document details the six core systems optimizations that allow **myQwen4Serve** to run **Qwen4-35B-A3B** (hybrid Gated DeltaNet + QSA Sparse Attention + PLE n-gram + MoE + DFlash2) at high single-client and multi-client throughput while holding **12.45× 1M-token agent histories** on three 40 GiB Ampere SM80 cards (`CMP 170HX`) and a 91 GiB host.

---

## 1. FULL-CUDA-Graph Optimal N-Node Tree Verification (`QWEN4_DFLASH2_TREE_MODE=1`)

Standard DFlash2 generates a `7 × 16 × 16` conditional transition score lattice in a single parallel draft pass, then walks a single linear chain of 7 tokens. Whenever token 0 diverges from the target model (especially at `temperature > 0` or on harder reasoning prompts), all remaining 6 draft slots are wasted.

**myQwen4Serve** replaces the linear chain with a globally optimal `N`-node draft tree (`N=7`, extensible up to `N=31`) verified in a **single FULL CUDA graph replay** with **zero CPU synchronization**:

1. **Single-Warp Optimal Tree Selector** (`kernels/tree_selector.cu`, `~4 µs`):
   - Runs 1 block (32 threads) per request directly on the `[B, 7, 16, 16]` DFlash2 lattice.
   - Computes row-wise softmax in shared memory (`7.1 KB`), then runs exact best-first expansion maximizing $E[\text{accepted}] = \sum_{u \in T} P(\text{path}(0 \to u))$.
   - Emits topologically ordered `tree_tokens`, `tree_parents` (`parent[0]=-1`, `0 <= parent[u] < u`), `tree_depths`, and `tree_ancmask`.
2. **Tree-Aware Recurrent & Attention Operators**:
   - **GDN + Causal Conv1D (`kernels/tree_gdn_mtp.cu`, `overlays/gdn_tree.py`)**: Reads each node's parent SSM state `state_indices[b, parent[u] + 1]` and ancestor conv taps from fixed-address `TreeVerifyState` buffers (`FP32` and `BF16` templated).
   - **PLE N-gram & Dilated Conv (`overlays/ple_tree.py`)**: Uses precomputed `anc_dist[b, u, d]` tables to hash exact tree-ancestor n-grams and gather dilated (`d=3, K=4`) convolution history across both pure decode and mixed prefill+decode batches.
   - **QSA HiSparse Attention (`overlays/qsa_hisparse_tree.py`)**: Masks open-block duplicates (`block_indices >= expand_pos // R`) and remaps active logical indices (`>= L`) to exact tree-ancestor physical slots in-place (`_remap_qsa_logical_kernel`).
   - **RoPE Depth Override (`kernels/tree_verify_state.py`)**: Overrides `positions[bos + u] = base_len + depth[u]` before model forward and restores linear positions immediately after.
3. **Lossless Verification & Race-Free Compaction (`overlays/rejection_sampler_tree.py`, `overlays/model_runner_tree.py`)**:
   - Samples exact target tokens via `self.sampler.sample()` (supporting greedy `temp=0` and arbitrary `temp > 0, top_k, top_p` without distorting the target distribution).
   - Walks the winning tree branch on-GPU (`_tree_verify_kernel`), records next-step GDN/conv/PLE taps, and performs **in-place race-free ascending compaction** (`win_nodes[k] >= k` by topological order) on QSA main KV (`uint8`-viewed FP8 for SM80 Triton safety), indexer `raw_key_cache`, and DFlash2 `aux_hidden_states`.
4. **Mamba Block-Boundary Safety**:
   - vLLM's Mamba prefix-cache alignment kernels (`preprocess_mamba_align_fused_kernel` and `postprocess_mamba_fused_kernel`) migrate GDN + PLE state across `block_size` (`2304` / `6912`) boundaries assuming linear slot offsets.
   - `tree_selector.cu` automatically drops to a greedy linear chain within `[block_size - 2*(N+1) - 4, block_size + (N+1) + 4]` (~1.4% of steps), and `_sync_tree_from_mamba_reset_kernel` resyncs GDN/PLE taps whenever `num_accepted_tokens_gpu <= 1`.
   - Verified 100% spotless across `2304`, `4608`, and `6912` decode crossings (`t=0.0` & `t=0.6`), multi-turn cache hits, and `9.9K–128K` needle retrieval.

---

## 2. Seal2 2-Bit Packed HiSparse KV + Per-Frame Mean Deduplication

At 1M context, native BF16 KV exhausts host RAM at `< 2` sessions on a 91 GiB machine. **myQwen4Serve** pairs vLLM's HiSparse hierarchical paging with SM80 Seal2 2-bit trellis-coded KV compression:
- **6.78× Host Capacity Gain**: `12.4 GiB` of packed Seal2 host RAM holds **4,355,269 tokens (`4.15×` 1M)** per GPU -> **`12.45×` 1M (`13.07M` tokens)** across 3 GPUs while keeping **`12–13 GiB` host RAM free**.
- **Zero-Extra-Kernel Mean Deduplication**: Deduplicates contiguous 16-token Seal2 frame means inside `_compact_misses`, shrinking 2,048-row PCIe H2D gather payload **2.62×** (`1,638 KB -> 625 KB`) and gather latency **2.59× faster than native BF16** (`0.268 ms` vs `0.694 ms`).

---

## 3. SM80 Software FP8 QSA Indexer (`kernels/qsa_prepare.py`, `kernels/qsa_indexer.py`)

Ampere SM80 lacks native hardware FP8 Tensor Core instructions. We implemented:
- Bit-exact SM80 software `fp32 -> e4m3fn` encoder (`0` mismatches across `196,616` test values).
- 6-instruction inline PTX `e4m3fn -> fp16` unpack operating on `uint8`-viewed FP8 tensors in Triton.
- Cuts QSA indexer VRAM **2.0×** (`672 MB -> 336 MB` per 1M context) and indexer latency **1.33×** (`3.29 ms -> 2.47 ms/round`) with `94.97%` Top-512 recall.

---

## 4. Shared `/dev/shm` UVA Engram Table (`overlays/common_ngram_embedding.py`)

Qwen4's PLE / Engram n-gram embedding table consumes `19.4 GiB` of host RAM per process by default (`58.2 GiB` across 3 DP3 replicas — immediately exhausting a 91 GiB host). `common_ngram_embedding.py` maps a single shared `/dev/shm/qwen4_engram_uva_v1.bin` backing file across all 3 containers via `MAP_SHARED` + CUDA UVA registration, saving **`38.8 GiB` of host RAM** and keeping `0` swap pressure.

---

## 5. Symmetric DP3 (`3× TP1`) vs Asymmetric DP2 (`TP2 + TP1`)

Because Qwen4-35B-A3B activates only ~3B parameters per token (`~1.8 GB` W4/W8 weights per step), a single CMP 170HX (`1.49 TB/s` HBM2e) is already fast enough that TP2's 40-layer PCIe AllReduce erodes almost all `c=1` bandwidth gain and incurs a **-35% to -45% aggregate throughput tax** at high concurrency. Switching to **DP3 (`3× TP1`)**:
- Eliminates 100% of inter-GPU PCIe AllReduce traffic.
- Increases aggregate throughput by **+65% to +107%** under real multi-client workloads.
- Expands 1M capacity from `12.21×` to **`12.45×`**.

---

## 6. Workload- & Prefix-Affinity Proxy Isolation (`serve/swarm_proxy.py`)

Real agentic clusters mix three conflicting traffic classes:
1. Long-lived interactive streaming sessions (`sticky` prefix affinity to preserve 1M Seal2 caches).
2. Massive cold compactions (`>= 96 KB` prompts).
3. High-frequency stateless `~3K` non-streaming background jobs (`ephemeral_buf`, `0%` cache hit).

Assigning weights `:18150@5, :18151@5, :18152@4` isolates stateless `ephemeral_buf` calls onto **GPU 2** (`inflight < 6`), while **GPUs 0 & 1** stay in pure FULL-CUDA-graph tree decode for interactive streaming agents (`<200 ms` max SSE gap) and absorb compactions on whichever primary GPU is coolest.
