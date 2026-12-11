#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cfloat>

namespace {

// Single-block-per-request (32 threads = 1 warp) exact globally-optimal N-node tree selector
// over DFlash2's [B, K=7, T=16, T=16] conditional edge-score lattice!
// Maximizes E[accepted] = sum_{u in Tree} P(path to u) by best-first expansion.
// Outputs (100% CUDA-graph safe, zero dynamic allocation, ~4 us):
//   tree_tokens  [B, N]      int64  (draft token IDs for nodes u = 1..N)
//   tree_parents [B, N + 1]  int32  (parent[0] = -1, 0 <= parent[u] < u)
//   tree_depths  [B, N + 1]  int32  (depth[0] = 0, depth[u] = depth[parent[u]] + 1)
//   tree_ancmask [B, N + 1]  int32  (bitmask: bit j set iff node j is an ancestor of u)
template <int K, int T, int MAX_N>
__global__ void dflash2_optimal_tree_select_kernel(
    const float* __restrict__ scores,    // [B, K, T, T]
    const int64_t* __restrict__ cand_ids, // [B, K, T]
    const int64_t* __restrict__ sample_pos, // optional [B * K] int64
    int64_t* __restrict__ out_tokens,    // [B, N]
    int32_t* __restrict__ out_parents,   // [B, N + 1]
    int32_t* __restrict__ out_depths,    // [B, N + 1]
    int32_t* __restrict__ out_ancmask,   // [B, N + 1]
    int32_t N,
    float inv_temp,
    int64_t mamba_block_size
) {
    const int b = blockIdx.x;
    const int lane = threadIdx.x;  // 0..31

    // Shared normalized probabilities for all [K, T, T] edges (7*16*16*4 = 7168 bytes!)
    __shared__ float s_probs[K][T][T];
    // Frontier slots: up to (MAX_N + 1) * T entries (for MAX_N=31: 32*16 = 512 entries, 6 KB)
    constexpr int MAX_FRONT = (MAX_N + 1) * T;
    __shared__ float f_prob[MAX_FRONT];
    __shared__ int16_t f_parent[MAX_FRONT];
    __shared__ int8_t f_step[MAX_FRONT];
    __shared__ int8_t f_cand[MAX_FRONT];
    __shared__ int s_front_len;
    __shared__ int s_best_idx;
    __shared__ int32_t s_depths[MAX_N + 1];
    __shared__ int32_t s_anc[MAX_N + 1];

    // Step 1: Compute row-wise softmax over all K*T rows (112 rows) in parallel across 32 lanes
    const float* sc_b = scores + static_cast<int64_t>(b) * K * T * T;
    for (int row = lane; row < K * T; row += 32) {
        int s = row / T;
        int p = row % T;
        const float* rptr = sc_b + static_cast<int64_t>(row) * T;
        float mx = -FLT_MAX;
        #pragma unroll
        for (int c = 0; c < T; ++c) {
            float v = rptr[c] * inv_temp;
            if (v > mx) mx = v;
        }
        float sum = 0.0f;
        float ex[T];
        #pragma unroll
        for (int c = 0; c < T; ++c) {
            ex[c] = expf(rptr[c] * inv_temp - mx);
            sum += ex[c];
        }
        float inv_s = 1.0f / fmaxf(sum, 1e-12f);
        #pragma unroll
        for (int c = 0; c < T; ++c) {
            s_probs[s][p][c] = ex[c] * inv_s;
        }
    }
    __syncwarp();

    const int64_t* cid_b = cand_ids + static_cast<int64_t>(b) * K * T;

    // Near any Mamba prefix-cache block boundary, force an exact greedy linear chain so
    // vLLM's postprocess_mamba_fused_kernel and precopy_mamba_align_fused_kernel migrate
    // 100% bit-exact linear GDN + PLE state across block boundaries.
    bool force_linear = false;
    if (mamba_block_size > 0 && sample_pos != nullptr) {
        int64_t pos = sample_pos[static_cast<int64_t>(b) * K];
        if (pos > 0) {
            int64_t rem = pos % mamba_block_size;
            int64_t pre_margin = static_cast<int64_t>(2 * (N + 1) + 4);
            int64_t post_margin = static_cast<int64_t>((N + 1) + 4);
            if (rem >= mamba_block_size - pre_margin || rem <= post_margin) {
                force_linear = true;
            }
        }
    }
    if (force_linear) {
        if (lane == 0) {
            out_parents[b * (N + 1) + 0] = -1;
            out_depths[b * (N + 1) + 0] = 0;
            out_ancmask[b * (N + 1) + 0] = 1;
            int prev_c = 0;
            int64_t tok1 = cid_b[0];
            for (int u = 1; u <= N; ++u) {
                if (u <= K) {
                    int best_c = 0;
                    float best_v = -1.0f;
                    for (int c = 0; c < T; ++c) {
                        float v = s_probs[u - 1][prev_c][c];
                        if (v > best_v) {
                            best_v = v;
                            best_c = c;
                        }
                    }
                    int64_t tk = cid_b[(u - 1) * T + best_c];
                    if (u == 1) tok1 = tk;
                    out_tokens[b * N + (u - 1)] = tk;
                    out_parents[b * (N + 1) + u] = u - 1;
                    out_depths[b * (N + 1) + u] = u;
                    out_ancmask[b * (N + 1) + u] = (1 << (u + 1)) - 1;
                    prev_c = best_c;
                } else {
                    // Duplicate of node 1 under root 0: never matched before node 1,
                    // keeping any winning path strictly inside linear prefix [0..K].
                    out_tokens[b * N + (u - 1)] = tok1;
                    out_parents[b * (N + 1) + u] = 0;
                    out_depths[b * (N + 1) + u] = 1;
                    out_ancmask[b * (N + 1) + u] = 1 | (1 << u);
                }
            }
        }
        return;
    }

    // Initialize root node 0 and seed frontier with step=0 children of anchor (p=0)
    if (lane == 0) {
        out_parents[b * (N + 1) + 0] = -1;
        out_depths[b * (N + 1) + 0] = 0;
        out_ancmask[b * (N + 1) + 0] = 1;
        s_depths[0] = 0;
        s_anc[0] = 1;
        s_front_len = T;
    }
    if (lane < T) {
        f_prob[lane] = s_probs[0][0][lane];
        f_parent[lane] = 0;
        f_step[lane] = 0;
        f_cand[lane] = static_cast<int8_t>(lane);
    }
    __syncwarp();

    // Step 2: Best-first expansion for u = 1 .. N
    for (int u = 1; u <= N; ++u) {
        const int flen = s_front_len;
        float best_p = -1.0f;
        int best_i = 0;
        for (int i = lane; i < flen; i += 32) {
            float p = f_prob[i];
            if (p > best_p) {
                best_p = p;
                best_i = i;
            }
        }
        // Warp argmax reduction
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float op = __shfl_xor_sync(0xffffffff, best_p, offset);
            int oi = __shfl_xor_sync(0xffffffff, best_i, offset);
            if (op > best_p || (op == best_p && oi < best_i)) {
                best_p = op;
                best_i = oi;
            }
        }
        if (lane == 0) {
            s_best_idx = best_i;
            f_prob[best_i] = -2.0f;  // mark popped
            int par = f_parent[best_i];
            int st = f_step[best_i];
            int cd = f_cand[best_i];
            out_tokens[b * N + (u - 1)] = cid_b[st * T + cd];
            out_parents[b * (N + 1) + u] = par;
            int dep = s_depths[par] + 1;
            s_depths[u] = dep;
            out_depths[b * (N + 1) + u] = dep;
            int mask = s_anc[par] | (1 << u);
            s_anc[u] = mask;
            out_ancmask[b * (N + 1) + u] = mask;
        }
        __syncwarp();

        // Push children of node u if step + 1 < K
        const int bi = s_best_idx;
        const int st = f_step[bi];
        if (st + 1 < K && u < N) {
            const int cd = f_cand[bi];
            const int base = flen;
            if (lane < T) {
                f_prob[base + lane] = best_p * s_probs[st + 1][cd][lane];
                f_parent[base + lane] = static_cast<int16_t>(u);
                f_step[base + lane] = static_cast<int8_t>(st + 1);
                f_cand[base + lane] = static_cast<int8_t>(lane);
            }
            if (lane == 0) {
                s_front_len = base + T;
            }
        }
        __syncwarp();
    }
}

}  // namespace

std::vector<torch::Tensor> dflash2_optimal_tree_select(
    torch::Tensor scores,    // [B, 7, 16, 16] float32
    torch::Tensor cand_ids,  // [B, 7, 16] int64
    int64_t num_nodes,       // e.g. 7, 15, or 31
    double temp,
    c10::optional<torch::Tensor> sample_pos = c10::nullopt,
    int64_t mamba_block_size = 0
) {
    TORCH_CHECK(scores.dim() == 4 && scores.size(1) == 7 && scores.size(2) == 16 && scores.size(3) == 16);
    TORCH_CHECK(num_nodes >= 1 && num_nodes <= 31);
    const int64_t B = scores.size(0);
    auto opts_i64 = cand_ids.options().dtype(torch::kInt64);
    auto opts_i32 = cand_ids.options().dtype(torch::kInt32);
    auto out_tokens = torch::empty({B, num_nodes}, opts_i64);
    auto out_parents = torch::empty({B, num_nodes + 1}, opts_i32);
    auto out_depths = torch::empty({B, num_nodes + 1}, opts_i32);
    auto out_ancmask = torch::empty({B, num_nodes + 1}, opts_i32);

    torch::Tensor sp_contig;
    const int64_t* sp_ptr = nullptr;
    if (sample_pos.has_value() && sample_pos->defined() && sample_pos->numel() >= B * 7) {
        sp_contig = sample_pos->to(torch::kInt64).contiguous();
        sp_ptr = sp_contig.data_ptr<int64_t>();
    }

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    float inv_temp = static_cast<float>(1.0 / std::max(temp, 1e-4));
    dflash2_optimal_tree_select_kernel<7, 16, 31><<<B, 32, 0, stream>>>(
        scores.contiguous().data_ptr<float>(),
        cand_ids.contiguous().data_ptr<int64_t>(),
        sp_ptr,
        out_tokens.data_ptr<int64_t>(),
        out_parents.data_ptr<int32_t>(),
        out_depths.data_ptr<int32_t>(),
        out_ancmask.data_ptr<int32_t>(),
        static_cast<int32_t>(num_nodes),
        inv_temp,
        mamba_block_size
    );
    return {out_tokens, out_parents, out_depths, out_ancmask};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("dflash2_optimal_tree_select", &dflash2_optimal_tree_select,
          py::arg("scores"),
          py::arg("cand_ids"),
          py::arg("num_nodes"),
          py::arg("temp"),
          py::arg("sample_pos") = c10::nullopt,
          py::arg("mamba_block_size") = 0,
          "Exact optimal N-node tree selector over DFlash2 7x16x16 lattice");
}
