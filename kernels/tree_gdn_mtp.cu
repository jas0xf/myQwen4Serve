#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>

namespace {

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ void load_bf16x4(const __nv_bfloat16* ptr, float out[4]) {
    uint2 v = *reinterpret_cast<const uint2*>(ptr);
    __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(&v.x);
    __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(&v.y);
    float2 f0 = __bfloat1622float2(lo);
    float2 f1 = __bfloat1622float2(hi);
    out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
}

__device__ __forceinline__ void store_bf16x4(__nv_bfloat16* ptr, const float in[4]) {
    __nv_bfloat162 lo = __floats2bfloat162_rn(in[0], in[1]);
    __nv_bfloat162 hi = __floats2bfloat162_rn(in[2], in[3]);
    uint2 v;
    v.x = *reinterpret_cast<const unsigned int*>(&lo);
    v.y = *reinterpret_cast<const unsigned int*>(&hi);
    *reinterpret_cast<uint2*>(ptr) = v;
}

template <typename StateT>
__device__ __forceinline__ void load_state_x4(const StateT* ptr, float out[4]);

template <>
__device__ __forceinline__ void load_state_x4<__nv_bfloat16>(const __nv_bfloat16* ptr, float out[4]) {
    load_bf16x4(ptr, out);
}

template <>
__device__ __forceinline__ void load_state_x4<float>(const float* ptr, float out[4]) {
    float4 v = *reinterpret_cast<const float4*>(ptr);
    out[0] = v.x; out[1] = v.y; out[2] = v.z; out[3] = v.w;
}

template <typename StateT>
__device__ __forceinline__ void store_state_x4(StateT* ptr, const float in[4]);

template <>
__device__ __forceinline__ void store_state_x4<__nv_bfloat16>(__nv_bfloat16* ptr, const float in[4]) {
    store_bf16x4(ptr, in);
}

template <>
__device__ __forceinline__ void store_state_x4<float>(float* ptr, const float in[4]) {
    float4 v = make_float4(in[0], in[1], in[2], in[3]);
    *reinterpret_cast<float4*>(ptr) = v;
}

// K = 128, V = 128, BV_PER_WARP = 4, 4 warps/block => BV = 16 rows per block, 8 blocks along V.
// Each lane owns 4 contiguous K elements (lane*4 .. lane*4+3) across 4 V rows => 16 float regs for h!
// Supports arbitrary topological tree via parent_indices[i_n, t] (-1 for root; 0 <= p < t for nodes).
// Supports both BF16 and FP32 SSM state tensors via StateT.
template <typename StateT>
__global__ void tree_gdn_mtp_update_kernel(
    const __nv_bfloat16* __restrict__ mixed_qkv,
    const __nv_bfloat16* __restrict__ b_ptr,
    const __nv_bfloat16* __restrict__ a_ptr,
    const float* __restrict__ A_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    StateT* __restrict__ state,
    const int32_t* __restrict__ state_indices,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ num_accepted_tokens,
    const int32_t* __restrict__ parent_indices,  // optional [num_reqs, max_t]
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ sum_sq,
    int64_t stride_qkv_row,
    int64_t stride_b_row,
    int64_t stride_a_row,
    int64_t stride_state_slot,
    int64_t stride_indices_row,
    int32_t num_indices_per_row,
    int64_t stride_parent_row,
    float scale,
    int32_t H,
    int32_t HV
) {
    constexpr int K = 128;
    constexpr int V = 128;
    constexpr int BV = 16;
    constexpr int NV = V / BV;  // 8

    const int i_v = blockIdx.x;   // 0..7
    const int i_n = blockIdx.y;   // request idx
    const int i_hv = blockIdx.z;  // value head idx
    const int i_h = i_hv / (HV / H);

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;  // 0..3
    const int v_base = i_v * BV + warp * 4;
    const int k_base = lane * 4;

    const int64_t bos = cu_seqlens[i_n];
    const int64_t eos = cu_seqlens[i_n + 1];
    const int num_tokens = static_cast<int>(eos - bos);
    if (num_tokens <= 0) return;

    const int accepted = num_accepted_tokens[i_n];
    int64_t src = 0;
    if (accepted > 0 && accepted <= num_indices_per_row) {
        src = state_indices[i_n * stride_indices_row + (accepted - 1)];
    }

    __shared__ float smem_sq[4];

    if (src <= 0) {
        for (int t = 0; t < num_tokens; ++t) {
            int64_t row = bos + t;
            if (lane < 4) {
                out[(row * HV + i_hv) * V + v_base + lane] = __float2bfloat16(0.0f);
            }
            if (threadIdx.x == 0) {
                sum_sq[(row * HV + i_hv) * NV + i_v] = 0.0f;
            }
        }
        return;
    }

    const int64_t head_state_off = static_cast<int64_t>(i_hv) * V * K;
    float h[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const StateT* p_src =
            state + src * stride_state_slot + head_state_off + static_cast<int64_t>(v_base + r) * K + k_base;
        load_state_x4(p_src, h[r]);
    }

    const float neg_A = -expf(A_log[i_hv]);
    const float bias = __bfloat162float(dt_bias[i_hv]);
    int prev_slot_t = -1;

    for (int t = 0; t < num_tokens; ++t) {
        if (t > 0 && parent_indices != nullptr) {
            int p = parent_indices[i_n * stride_parent_row + t];
            if (p != prev_slot_t) {
                int64_t reload_slot = (p < 0)
                    ? src
                    : static_cast<int64_t>(state_indices[i_n * stride_indices_row + p]);
                if (reload_slot > 0) {
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const StateT* p_re =
                            state + reload_slot * stride_state_slot + head_state_off +
                            static_cast<int64_t>(v_base + r) * K + k_base;
                        load_state_x4(p_re, h[r]);
                    }
                }
            }
        }

        const int64_t row = bos + t;
        const __nv_bfloat16* p_qkv = mixed_qkv + row * stride_qkv_row;

        float q[4], k[4];
        load_bf16x4(p_qkv + static_cast<int64_t>(i_h) * K + k_base, q);
        load_bf16x4(p_qkv + static_cast<int64_t>(H + i_h) * K + k_base, k);

        float q_sq = q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3];
        float k_sq = k[0]*k[0] + k[1]*k[1] + k[2]*k[2] + k[3]*k[3];
        float q_inv = rsqrtf(warp_reduce_sum(q_sq) + 1e-6f) * scale;
        float k_inv = rsqrtf(warp_reduce_sum(k_sq) + 1e-6f);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            q[j] *= q_inv;
            k[j] *= k_inv;
        }

        float x = __bfloat162float(a_ptr[row * stride_a_row + i_hv]) + bias;
        float sp = (x <= 20.0f) ? log1pf(expf(x)) : x;
        float decay = expf(neg_A * sp);
        float bval = __bfloat162float(b_ptr[row * stride_b_row + i_hv]);
        float beta = 1.0f / (1.0f + expf(-bval));

        const __nv_bfloat16* p_v = p_qkv + static_cast<int64_t>(2 * H) * K + static_cast<int64_t>(i_hv) * V + v_base;
        const int64_t dst = state_indices[i_n * stride_indices_row + t];

        float warp_sq = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float dot_hk = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                h[r][j] *= decay;
                dot_hk += h[r][j] * k[j];
            }
            dot_hk = warp_reduce_sum(dot_hk);
            float v_val = __bfloat162float(p_v[r]);
            float delta = (v_val - dot_hk) * beta;

            float dot_hq = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                h[r][j] += delta * k[j];
                dot_hq += h[r][j] * q[j];
            }
            dot_hq = warp_reduce_sum(dot_hq);
            if (lane == 0) {
                __nv_bfloat16 o_bf = __float2bfloat16(dot_hq);
                out[(row * HV + i_hv) * V + v_base + r] = o_bf;
                float o_f = __bfloat162float(o_bf);
                warp_sq += o_f * o_f;
            }
            if (dst > 0) {
                StateT* p_dst =
                    state + dst * stride_state_slot + head_state_off +
                    static_cast<int64_t>(v_base + r) * K + k_base;
                store_state_x4(p_dst, h[r]);
            }
        }
        if (lane == 0) {
            smem_sq[warp] = warp_sq;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            sum_sq[(row * HV + i_hv) * NV + i_v] = smem_sq[0] + smem_sq[1] + smem_sq[2] + smem_sq[3];
        }
        __syncthreads();
        prev_slot_t = t;
    }
}

__global__ void tree_gdn_mtp_gated_rmsnorm_kernel(
    __nv_bfloat16* __restrict__ out,
    const float* __restrict__ sum_sq,
    const __nv_bfloat16* __restrict__ z,
    const __nv_bfloat16* __restrict__ norm_weight,
    const int32_t* __restrict__ cu_seqlens,
    int64_t stride_z_row,
    float eps,
    int32_t HV,
    bool sigmoid_gate
) {
    constexpr int V = 128;
    constexpr int NV = 8;
    const int i_n = blockIdx.x;
    const int i_hv = blockIdx.y;
    const int t = blockIdx.z;
    const int64_t bos = cu_seqlens[i_n];
    if (t >= cu_seqlens[i_n + 1] - bos) return;

    const int64_t row = bos + t;
    const int v = threadIdx.x;  // 0..127

    float sq = 0.0f;
    const float* p_sq = sum_sq + (row * HV + i_hv) * NV;
    #pragma unroll
    for (int i = 0; i < NV; ++i) sq += p_sq[i];
    float rstd = rsqrtf(sq / static_cast<float>(V) + eps);

    __nv_bfloat16* p_o = out + (row * HV + i_hv) * V + v;
    float o = __bfloat162float(*p_o);
    float zv = __bfloat162float(z[row * stride_z_row + i_hv * V + v]);
    float sig = 1.0f / (1.0f + expf(-zv));
    float gate = sigmoid_gate ? sig : (zv * sig);
    float w = __bfloat162float(norm_weight[v]);
    *p_o = __float2bfloat16(o * rstd * w * gate);
}

// Tree-aware causal_conv1d_update (W=4, SiLU) for SM80 GDN MTP verification.
// Supports arbitrary topological tree via parent_indices[i_n, t] (-1 for root, 0 <= p < t).
// Reads the 3 historical taps from conv_state[slot, d, prev_conv_taps[i_n, 0..2]] (or
// falls back to linear num_accepted_tokens when prev_conv_taps == nullptr), writes the
// preserved tail taps + current M inputs back into conv_state, and outputs silu(conv1d(x)).
__global__ void tree_causal_conv1d_update_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias,
    const int32_t* __restrict__ conv_state_indices,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ num_accepted_tokens,
    const int32_t* __restrict__ parent_indices,   // optional [B, max_t]
    const int32_t* __restrict__ prev_conv_taps,   // optional [B, 3]
    __nv_bfloat16* __restrict__ out,
    int64_t stride_x_row,
    int64_t stride_out_row,
    int64_t stride_s_slot,
    int64_t stride_s_d,
    int64_t stride_s_w,
    int64_t stride_w_d,
    int64_t stride_cs_idx,
    int64_t stride_parent_row,
    int32_t D,
    int32_t W_buf,
    int32_t max_t,
    bool silu_activation
) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int i_n = blockIdx.y;

    __shared__ int32_t s_parent[32];
    __shared__ int32_t s_taps[3];
    __shared__ int32_t s_bos;
    __shared__ int32_t s_num_tokens;
    __shared__ int64_t s_slot;

    if (threadIdx.x == 0) {
        int32_t bos = cu_seqlens[i_n];
        int32_t eos = cu_seqlens[i_n + 1];
        s_bos = bos;
        s_num_tokens = eos - bos;
        s_slot = static_cast<int64_t>(conv_state_indices[i_n * stride_cs_idx]);
        if (prev_conv_taps != nullptr) {
            s_taps[0] = prev_conv_taps[i_n * 3 + 0];
            s_taps[1] = prev_conv_taps[i_n * 3 + 1];
            s_taps[2] = prev_conv_taps[i_n * 3 + 2];
        } else {
            // Stock linear layout: conv_state has W_buf >= 3 + (max_t - 1),
            // with cols [0..2] = old state and cols [3..] shifted by (accepted - 1).
            int acc = (num_accepted_tokens != nullptr) ? num_accepted_tokens[i_n] : 1;
            int base_shift = max(0, acc - 1);
            s_taps[0] = min(base_shift + 0, W_buf - 1);
            s_taps[1] = min(base_shift + 1, W_buf - 1);
            s_taps[2] = min(base_shift + 2, W_buf - 1);
        }
    }
    if (threadIdx.x < 32) {
        if (parent_indices != nullptr && threadIdx.x < max_t) {
            s_parent[threadIdx.x] = parent_indices[i_n * stride_parent_row + threadIdx.x];
        } else {
            s_parent[threadIdx.x] = static_cast<int32_t>(threadIdx.x) - 1;
        }
    }
    __syncthreads();

    const int num_tokens = s_num_tokens;
    if (d >= D || num_tokens <= 0) return;

    const int64_t slot = s_slot;
    const int64_t bos = static_cast<int64_t>(s_bos);
    if (slot <= 0) {
        for (int t = 0; t < num_tokens; ++t) {
            out[(bos + t) * stride_out_row + d] = __float2bfloat16(0.0f);
        }
        return;
    }

    __nv_bfloat16* p_state = conv_state + slot * stride_s_slot + static_cast<int64_t>(d) * stride_s_d;
    const float h0 = __bfloat162float(p_state[static_cast<int64_t>(s_taps[0]) * stride_s_w]);
    const float h1 = __bfloat162float(p_state[static_cast<int64_t>(s_taps[1]) * stride_s_w]);
    const float h2 = __bfloat162float(p_state[static_cast<int64_t>(s_taps[2]) * stride_s_w]);

    const __nv_bfloat16* p_w = weight + static_cast<int64_t>(d) * stride_w_d;
    const float w0 = __bfloat162float(p_w[0]);
    const float w1 = __bfloat162float(p_w[1]);
    const float w2 = __bfloat162float(p_w[2]);
    const float w3 = __bfloat162float(p_w[3]);
    const float b_val = (bias != nullptr) ? __bfloat162float(bias[d]) : 0.0f;

    // Preserve historical taps in the leading slots of conv_state, then append x[0..num_tokens-1].
    // base_col = W_buf - max_t (typically 2 when W_buf = 3 + num_spec = 10 and max_t = 8,
    // because token 0 is always accepted so h0 is never needed on the next step).
    const int base_col = W_buf - max_t;
    if (base_col >= 3) {
        p_state[0 * stride_s_w] = __float2bfloat16(h0);
        p_state[1 * stride_s_w] = __float2bfloat16(h1);
        p_state[2 * stride_s_w] = __float2bfloat16(h2);
    } else if (base_col == 2) {
        p_state[0 * stride_s_w] = __float2bfloat16(h1);
        p_state[1 * stride_s_w] = __float2bfloat16(h2);
    }

    float xv[32];
    for (int t = 0; t < num_tokens; ++t) {
        const __nv_bfloat16 x_bf = x[(bos + t) * stride_x_row + d];
        const float xt = __bfloat162float(x_bf);
        xv[t] = xt;
        if (base_col + t >= 0 && base_col + t < W_buf) {
            p_state[static_cast<int64_t>(base_col + t) * stride_s_w] = x_bf;
        }
        int p1 = s_parent[t];
        int p2 = (p1 >= 0) ? s_parent[p1] : (p1 - 1);
        int p3 = (p2 >= 0) ? s_parent[p2] : (p2 - 1);

        auto fetch = [&](int idx) -> float {
            if (idx >= 0) return xv[idx];
            if (idx == -1) return h2;
            if (idx == -2) return h1;
            return h0;
        };

        float acc = b_val + w0 * fetch(p3) + w1 * fetch(p2) + w2 * fetch(p1) + w3 * xt;
        if (silu_activation) {
            acc = acc / (1.0f + expf(-acc));
        }
        out[(bos + t) * stride_out_row + d] = __float2bfloat16(acc);
    }
}

}  // namespace

torch::Tensor tree_gdn_decode_post_conv_mtp(
    torch::Tensor mixed_qkv,
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    torch::Tensor state_indices,
    torch::Tensor cu_seqlens,
    torch::Tensor num_accepted_tokens,
    c10::optional<torch::Tensor> parent_indices,
    torch::Tensor state,
    torch::Tensor output_gate,
    torch::Tensor norm_weight,
    torch::Tensor out,
    double scale,
    double norm_eps,
    bool sigmoid_gate,
    bool apply_norm = true
) {
    const int HV = static_cast<int>(out.size(1));
    const int V = static_cast<int>(out.size(2));
    const int K = static_cast<int>(state.size(3));
    const int H = static_cast<int>((mixed_qkv.size(1) - HV * V) / (2 * K));
    const int num_requests = static_cast<int>(cu_seqlens.numel() - 1);
    const int max_t = static_cast<int>(state_indices.size(1));
    TORCH_CHECK(K == 128 && V == 128, "tree_gdn_decode_post_conv_mtp expects K=128, V=128");

    auto sum_sq = torch::empty({out.size(0), HV, 8}, out.options().dtype(torch::kFloat32));
    const int32_t* p_ptr = parent_indices.has_value() ? parent_indices->data_ptr<int32_t>() : nullptr;
    int64_t p_stride = parent_indices.has_value() ? parent_indices->stride(0) : 0;

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    dim3 grid1(8, num_requests, HV);
    if (state.scalar_type() == at::kFloat) {
        tree_gdn_mtp_update_kernel<float><<<grid1, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(mixed_qkv.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(b.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(a.data_ptr<at::BFloat16>()),
            A_log.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(dt_bias.data_ptr<at::BFloat16>()),
            state.data_ptr<float>(),
            state_indices.data_ptr<int32_t>(),
            cu_seqlens.data_ptr<int32_t>(),
            num_accepted_tokens.data_ptr<int32_t>(),
            p_ptr,
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            sum_sq.data_ptr<float>(),
            mixed_qkv.stride(0),
            b.stride(0),
            a.stride(0),
            state.stride(0),
            state_indices.stride(0),
            max_t,
            p_stride,
            static_cast<float>(scale),
            H,
            HV
        );
    } else {
        tree_gdn_mtp_update_kernel<__nv_bfloat16><<<grid1, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(mixed_qkv.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(b.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(a.data_ptr<at::BFloat16>()),
            A_log.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(dt_bias.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(state.data_ptr<at::BFloat16>()),
            state_indices.data_ptr<int32_t>(),
            cu_seqlens.data_ptr<int32_t>(),
            num_accepted_tokens.data_ptr<int32_t>(),
            p_ptr,
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            sum_sq.data_ptr<float>(),
            mixed_qkv.stride(0),
            b.stride(0),
            a.stride(0),
            state.stride(0),
            state_indices.stride(0),
            max_t,
            p_stride,
            static_cast<float>(scale),
            H,
            HV
        );
    }

    if (apply_norm) {
        dim3 grid2(num_requests, HV, max_t);
        tree_gdn_mtp_gated_rmsnorm_kernel<<<grid2, 128, 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            sum_sq.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(output_gate.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(norm_weight.data_ptr<at::BFloat16>()),
            cu_seqlens.data_ptr<int32_t>(),
            output_gate.stride(0),
            static_cast<float>(norm_eps),
            HV,
            sigmoid_gate
        );
    }
    return out;
}

torch::Tensor tree_causal_conv1d_update(
    torch::Tensor x,
    torch::Tensor conv_state,
    torch::Tensor weight,
    c10::optional<torch::Tensor> bias,
    torch::Tensor conv_state_indices,
    torch::Tensor cu_seqlens,
    c10::optional<torch::Tensor> num_accepted_tokens,
    c10::optional<torch::Tensor> parent_indices,
    c10::optional<torch::Tensor> prev_conv_taps,
    int64_t max_t,
    bool silu_activation
) {
    const int64_t D = x.size(1);
    const int64_t W_buf = conv_state.size(2);
    const int64_t num_requests = cu_seqlens.numel() - 1;
    TORCH_CHECK(weight.size(1) == 4, "tree_causal_conv1d_update expects kernel width 4");
    TORCH_CHECK(max_t >= 1 && max_t <= 32, "tree_causal_conv1d_update supports max_t <= 32");

    auto out = torch::empty_like(x);
    const __nv_bfloat16* b_ptr = bias.has_value()
        ? reinterpret_cast<const __nv_bfloat16*>(bias->data_ptr<at::BFloat16>())
        : nullptr;
    const int32_t* acc_ptr = num_accepted_tokens.has_value()
        ? num_accepted_tokens->data_ptr<int32_t>()
        : nullptr;
    const int32_t* par_ptr = parent_indices.has_value()
        ? parent_indices->data_ptr<int32_t>()
        : nullptr;
    const int64_t par_stride = parent_indices.has_value() ? parent_indices->stride(0) : 0;
    const int32_t* taps_ptr = prev_conv_taps.has_value()
        ? prev_conv_taps->data_ptr<int32_t>()
        : nullptr;

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    dim3 grid(static_cast<unsigned int>((D + 127) / 128), static_cast<unsigned int>(num_requests));
    tree_causal_conv1d_update_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(conv_state.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>()),
        b_ptr,
        conv_state_indices.data_ptr<int32_t>(),
        cu_seqlens.data_ptr<int32_t>(),
        acc_ptr,
        par_ptr,
        taps_ptr,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        x.stride(0),
        out.stride(0),
        conv_state.stride(0),
        conv_state.stride(1),
        conv_state.stride(2),
        weight.stride(0),
        conv_state_indices.stride(0),
        par_stride,
        static_cast<int32_t>(D),
        static_cast<int32_t>(W_buf),
        static_cast<int32_t>(max_t),
        silu_activation
    );
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("tree_gdn_decode_post_conv_mtp", &tree_gdn_decode_post_conv_mtp,
          "SM80 Tree-Aware Fused GDN MTP Decode + Gated RMSNorm",
          py::arg("mixed_qkv"), py::arg("a"), py::arg("b"), py::arg("A_log"),
          py::arg("dt_bias"), py::arg("state_indices"), py::arg("cu_seqlens"),
          py::arg("num_accepted_tokens"), py::arg("parent_indices"), py::arg("state"),
          py::arg("output_gate"), py::arg("norm_weight"), py::arg("out"),
          py::arg("scale"), py::arg("norm_eps"), py::arg("sigmoid_gate"),
          py::arg("apply_norm") = true);
    m.def("tree_causal_conv1d_update", &tree_causal_conv1d_update,
          "SM80 Tree-Aware Causal Conv1D Update (W=4) for GDN MTP");
}
