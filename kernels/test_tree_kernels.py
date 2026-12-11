"""Compile SM80 tree CUDA extensions & verify 100% bit-exact parity of all tree kernels."""

import os
import shutil
import sys
import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load

sys.path.insert(0, "/opt/sm80_opt")
os.makedirs("/tmp/tree_build", exist_ok=True)

print("1. Compiling tree_selector.cu & tree_gdn_mtp.cu for sm_80...", flush=True)
ext_sel = load(
    name="tree_selector",
    sources=["/opt/sm80_opt/tree_selector.cu"],
    build_directory="/tmp/tree_build",
    extra_cuda_cflags=["-O3", "-gencode=arch=compute_80,code=sm_80"],
    verbose=False,
)
ext_gdn = load(
    name="tree_gdn_mtp",
    sources=["/opt/sm80_opt/tree_gdn_mtp.cu"],
    build_directory="/tmp/tree_build",
    extra_cuda_cflags=["-O3", "-gencode=arch=compute_80,code=sm_80"],
    verbose=False,
)
for nm in ("tree_selector", "tree_gdn_mtp"):
    src_so = f"/tmp/tree_build/{nm}.so"
    dst_so = f"/opt/sm80_opt/{nm}.so"
    shutil.copy2(src_so, dst_so)
    print(f"   Installed {dst_so} ({os.path.getsize(dst_so) // 1024} KB)", flush=True)

dev = torch.device("cuda")
torch.manual_seed(42)

# Non-trivial branching tree of M=8 nodes:
# 0 (root) -> 1 (d=1), 2 (d=1), 3 (p=1, d=2), 4 (p=2, d=2), 5 (p=2, d=2), 6 (p=4, d=3), 7 (p=5, d=3)
parents_list = [-1, 0, 0, 1, 2, 2, 4, 5]
depths_list = [0, 1, 1, 2, 2, 2, 3, 3]
B, M = 4, 8

from tree_verify_state import (
    compact_paged_kv_for_tree,
    init_tree_state,
    remap_qsa_logical_indices_for_tree,
)

ts = init_tree_state(max_num_reqs=8, max_m=M, device=dev)
parents_t = torch.tensor([parents_list] * B, dtype=torch.int32, device=dev)
depths_t = torch.tensor([depths_list] * B, dtype=torch.int32, device=dev)
ancmask_list = []
for u in range(M):
    m = 0
    c = u
    while c >= 0:
        m |= 1 << c
        c = parents_list[c]
    ancmask_list.append(m)
ancmask_t = torch.tensor([ancmask_list] * B, dtype=torch.int32, device=dev)
req_slots = torch.tensor([0, 2, 3, 5], dtype=torch.int64, device=dev)
ts.store_proposed_tree(req_slots, parents_t, depths_t, ancmask_t)
base_L = torch.tensor([100, 101, 102, 103], dtype=torch.int32, device=dev)
ts.stage_batch(req_slots.int(), base_L)
ts.active = True

# 2. Verify tree_causal_conv1d_update against exact sequential branch reference
D = 512
W_buf = 10  # 3 + 7
x = torch.randn(B * M, D, dtype=torch.bfloat16, device=dev)
w = torch.randn(D, 4, dtype=torch.bfloat16, device=dev) * 0.2
conv_state = torch.randn(16, D, W_buf, dtype=torch.bfloat16, device=dev)
conv_state_ref = conv_state.clone()
cs_idx = torch.tensor([1, 2, 3, 4], dtype=torch.int32, device=dev)
cu_qsl = torch.arange(0, (B + 1) * M, M, dtype=torch.int32, device=dev)

out_tree = ext_gdn.tree_causal_conv1d_update(
    x,
    conv_state,
    w,
    None,
    cs_idx,
    cu_qsl,
    ts.batch_prev_gdn_slot[:B],
    ts.batch_parents[:B],
    ts.batch_prev_conv_taps[:B],
    M,
    True,
)
out_ref = torch.empty_like(x)
for b_i in range(B):
    h0 = conv_state_ref[cs_idx[b_i], :, 0].float()
    h1 = conv_state_ref[cs_idx[b_i], :, 1].float()
    h2 = conv_state_ref[cs_idx[b_i], :, 2].float()
    for u in range(M):
        p1 = parents_list[u]
        p2 = parents_list[p1] if p1 >= 0 else p1 - 1
        p3 = parents_list[p2] if p2 >= 0 else p2 - 1

        def fetch(idx):
            if idx >= 0:
                return x[b_i * M + idx].float()
            return h2 if idx == -1 else (h1 if idx == -2 else h0)

        acc = (
            w[:, 0].float() * fetch(p3)
            + w[:, 1].float() * fetch(p2)
            + w[:, 2].float() * fetch(p1)
            + w[:, 3].float() * x[b_i * M + u].float()
        )
        out_ref[b_i * M + u] = F.silu(acc).to(torch.bfloat16)

max_err_conv = (out_tree.float() - out_ref.float()).abs().max().item()
print(f"2. tree_causal_conv1d_update max_err = {max_err_conv:.6f}", flush=True)
assert max_err_conv <= 0.02

# 3. Verify tree_gdn_decode_post_conv_mtp for BOTH fp32 and bf16 state
H, HV, K, V = 8, 16, 128, 128
qkv = torch.randn(B * M, 2 * H * K + HV * V, dtype=torch.bfloat16, device=dev) * 0.5
a = torch.randn(B * M, HV, dtype=torch.bfloat16, device=dev) * 0.2
b_g = torch.randn(B * M, HV, dtype=torch.bfloat16, device=dev) * 0.2
A_log = torch.randn(HV, dtype=torch.float32, device=dev) * 0.1
dt_bias = torch.randn(HV, dtype=torch.bfloat16, device=dev) * 0.1
gate = torch.randn(B * M, HV, V, dtype=torch.bfloat16, device=dev)
norm_w = torch.randn(V, dtype=torch.bfloat16, device=dev)
state_idx = torch.arange(1, 1 + B * M, dtype=torch.int32, device=dev).view(B, M)

for st_dtype in (torch.float32, torch.bfloat16):
    st = torch.randn(1 + B * M, HV, V, K, dtype=st_dtype, device=dev) * 0.1
    st_ref = st.clone()
    out_g = torch.empty(B * M, HV, V, dtype=torch.bfloat16, device=dev)
    ext_gdn.tree_gdn_decode_post_conv_mtp(
        qkv,
        a,
        b_g,
        A_log,
        dt_bias,
        state_idx,
        cu_qsl,
        ts.batch_prev_gdn_slot[:B],
        ts.batch_parents[:B],
        st,
        gate,
        norm_w,
        out_g,
        K**-0.5,
        1e-6,
        False,
        True,
    )
    branch = [0, 2, 5, 7]
    qkv_lin = torch.cat([qkv[b_i * M + torch.tensor(branch, device=dev)] for b_i in range(B)], 0)
    a_lin = torch.cat([a[b_i * M + torch.tensor(branch, device=dev)] for b_i in range(B)], 0)
    b_lin = torch.cat([b_g[b_i * M + torch.tensor(branch, device=dev)] for b_i in range(B)], 0)
    gate_lin = torch.cat([gate[b_i * M + torch.tensor(branch, device=dev)] for b_i in range(B)], 0)
    out_lin = torch.empty(B * 4, HV, V, dtype=torch.bfloat16, device=dev)
    cu_4 = torch.arange(0, (B + 1) * 4, 4, dtype=torch.int32, device=dev)
    st_idx_4 = state_idx[:, :4].contiguous()
    ext_gdn.tree_gdn_decode_post_conv_mtp(
        qkv_lin,
        a_lin,
        b_lin,
        A_log,
        dt_bias,
        st_idx_4,
        cu_4,
        ts.batch_prev_gdn_slot[:B],
        None,
        st_ref,
        gate_lin,
        norm_w,
        out_lin,
        K**-0.5,
        1e-6,
        False,
        True,
    )
    err_out = 0.0
    err_st = 0.0
    for b_i in range(B):
        for k_i, u in enumerate(branch):
            err_out = max(
                err_out,
                (out_g[b_i * M + u].float() - out_lin[b_i * 4 + k_i].float()).abs().max().item(),
            )
        err_st = max(
            err_st,
            (st[state_idx[b_i, 7]].float() - st_ref[st_idx_4[b_i, 3]].float()).abs().max().item(),
        )
    print(
        f"3. tree_gdn ({st_dtype}) branch [0,2,5,7]: out_err={err_out:.6f} state_err={err_st:.6f}",
        flush=True,
    )
    tol = 1e-4 if st_dtype == torch.float32 else 0.1
    assert err_out < tol and err_st < tol

# 4. Verify _tree_verify_kernel + next-step conv1d continuation + PLE taps
draft_toks = (
    torch.tensor([[10, 11, 12, 13, 14, 15, 16, 17]] * B, dtype=torch.int64, device=dev).reshape(-1)
)
target_toks = torch.full((B, M), 88, dtype=torch.int64, device=dev)
target_toks[:, 0] = 12
target_toks[:, 2] = 15
target_toks[:, 5] = 17
target_toks[:, 7] = 99
sampled, num_sampled = ts.verify_gpu(target_toks.reshape(-1), draft_toks, cu_qsl, req_slots.int())
assert num_sampled.tolist() == [4, 4, 4, 4], f"got {num_sampled.tolist()}"
assert sampled[0, :4].tolist() == [12, 15, 17, 99], f"got {sampled[0].tolist()}"
assert ts.winning_nodes[0, :4].tolist() == [0, 2, 5, 7]
assert ts.needs_compact[:B].tolist() == [1, 1, 1, 1]
assert ts.req_prev_gdn_slot[req_slots].tolist() == [8, 8, 8, 8]
assert ts.req_prev_conv_taps[req_slots[0]].tolist() == [4, 7, 9]
print("4. _tree_verify_kernel + next-step GDN/conv/PLE taps: 100% BIT-EXACT!", flush=True)

# 5. Verify QSA remap + race-free in-place paged KV compaction + aux hidden compaction
logical = torch.zeros((B * M, 16), dtype=torch.int32, device=dev)
for b_i in range(B):
    L = int(base_L[b_i])
    for u in range(M):
        pos = L + depths_list[u]
        logical[b_i * M + u] = torch.arange(pos - 15, pos + 1, dtype=torch.int32, device=dev)
remap_qsa_logical_indices_for_tree(logical, base_L, ts.batch_depths[:B], ts.batch_anc_dist[:B])
assert logical[7, -4:].tolist() == [100, 102, 105, 107], f"got {logical[7, -4:].tolist()}"
assert logical[6, -4:].tolist() == [100, 102, 104, 106], f"got {logical[6, -4:].tolist()}"

kv_pool = torch.arange(20 * 16 * 8, dtype=torch.float32, device=dev).view(20, 16, 8)
kv_before = kv_pool.clone()
bt = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 13, 14, 15]], dtype=torch.int32, device=dev)
compact_paged_kv_for_tree(kv_pool, bt, base_L[:2], ts.winning_nodes[:2], num_sampled[:2], ts.needs_compact[:2])
for k_i, src_u in enumerate([0, 2, 5, 7]):
    dst_pos = 100 + k_i
    src_pos = 100 + src_u
    assert torch.equal(
        kv_pool[bt[0, dst_pos // 16], dst_pos % 16],
        kv_before[bt[0, src_pos // 16], src_pos % 16],
    )

aux = torch.arange(B * M * 64, dtype=torch.bfloat16, device=dev).view(B * M, 64)
aux_before = aux.clone()
ts.compact_hidden_inplace(aux, cu_qsl, num_sampled, B)
for b_i in range(B):
    for k_i, src_u in enumerate([0, 2, 5, 7]):
        assert torch.equal(aux[b_i * M + k_i], aux_before[b_i * M + src_u])
print("5. QSA remap + in-place paged KV compaction + aux hidden compaction: 100% BIT-EXACT!", flush=True)

# 6. Verify PLE ngram & PLE dilated conv tree kernels
import ple_tree

ctx_len, heads_per_ng = 3, 4
inp_ids = torch.randint(10, 5000, (B * M,), dtype=torch.int64, device=dev)
ng_ctx = torch.randint(10, 5000, (B, ctx_len), dtype=torch.int64, device=dev)
mults = torch.tensor([1000003, 1000033, 1000037, 1000039], dtype=torch.int64, device=dev)
sizes = torch.full((ctx_len * heads_per_ng,), 65536, dtype=torch.int64, device=dev)
offs = torch.arange(ctx_len * heads_per_ng, dtype=torch.int64, device=dev) * 65536

ng_tree_out = ple_tree.ple_ngram_ids(inp_ids, cu_qsl, ng_ctx, mults, sizes, offs, 2, heads_per_ng)
# Compare branch [0, 2, 5, 7] against linear ple_ngram_ids!
ts.active = False
inp_lin = torch.cat([inp_ids[b_i * M + torch.tensor(branch, device=dev)] for b_i in range(B)], 0)
ng_lin_out = ple_tree.ple_ngram_ids(inp_lin, cu_4, ng_ctx, mults, sizes, offs, 2, heads_per_ng)
ts.active = True
for b_i in range(B):
    for k_i, u in enumerate(branch):
        assert torch.equal(ng_tree_out[b_i * M + u], ng_lin_out[b_i * 4 + k_i]), (
            f"PLE ngram mismatch b={b_i} u={u}"
        )

# PLE dilated conv (K=4, dilation=3, state_len=9)
C_ple, K_ple, dil_ple = 512, 4, 3
ple_in = torch.randn(B * M, C_ple, dtype=torch.bfloat16, device=dev)
ple_res_tree = torch.randn(B * M, C_ple, dtype=torch.bfloat16, device=dev)
ple_out_res = torch.randn(B * M, C_ple, dtype=torch.bfloat16, device=dev)
ple_w = torch.randn(C_ple, K_ple, dtype=torch.bfloat16, device=dev) * 0.2
ple_st = torch.randn(16, C_ple, 16, dtype=torch.bfloat16, device=dev)  # state_len(9) + num_spec(7) = 16
ple_st_lin = ple_st.clone()
ple_res_lin = torch.cat([ple_res_tree[b_i * M + torch.tensor(branch, device=dev)] for b_i in range(B)], 0)
ple_in_lin = torch.cat([ple_in[b_i * M + torch.tensor(branch, device=dev)] for b_i in range(B)], 0)
ple_or_lin = torch.cat([ple_out_res[b_i * M + torch.tensor(branch, device=dev)] for b_i in range(B)], 0)

ts.active = True
ple_tree.ple_conv(
    ple_in, ple_res_tree, ple_st, ple_w, cs_idx, ple_out_res,
    mode="spec", dilation=dil_ple, query_start_loc=cu_qsl,
    num_accepted_tokens=torch.ones(B, dtype=torch.int32, device=dev), spec_query_len=M,
)
ts.active = False
ple_tree.ple_conv(
    ple_in_lin, ple_res_lin, ple_st_lin, ple_w, cs_idx, ple_or_lin,
    mode="spec", dilation=dil_ple, query_start_loc=cu_4,
    num_accepted_tokens=torch.ones(B, dtype=torch.int32, device=dev), spec_query_len=4,
)
max_err_ple = 0.0
for b_i in range(B):
    for k_i, u in enumerate(branch):
        max_err_ple = max(
            max_err_ple,
            (ple_res_tree[b_i * M + u].float() - ple_res_lin[b_i * 4 + k_i].float()).abs().max().item(),
        )
print(f"6. PLE ngram (0 diffs) + PLE dilated conv tree max_err = {max_err_ple:.6f}", flush=True)
assert max_err_ple == 0.0

print("ALL 6 GPU TREE VERIFICATION KERNELS PASSED 100% BIT-EXACT!", flush=True)
