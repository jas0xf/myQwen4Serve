"""CUDA-graph-safe Optimal N-Node Tree Verification state & GPU Triton kernels.

Supports arbitrary topologically ordered draft trees (parent[0] = -1, 0 <= parent[u] < u)
for Qwen4-35B-A3B + DFlash2 with ZERO CPU sync and 100% lossless verification for BOTH
temperature == 0 (greedy) and temperature > 0 (direct target sampling matched against
deterministic tree children — mathematically exact for any temperature/top_p/top_k!).

Provides:
  - Fixed-address per-request & per-batch GPU buffers (FULL CUDA graph compatible)
  - GPU Triton kernel: tree_verify_gpu (walks winning path, outputs sampled tokens,
    num_sampled, winning_nodes, last_gdn_slot, next_conv_taps, next_ple_taps, needs_compact)
  - GPU Triton kernel: compute_tree_anc_dist (precomputes ancestor-at-distance table for PLE/GDN)
  - GPU Triton kernel: override_tree_positions (sets RoPE positions = base_pos + tree_depths)
  - GPU Triton kernel: mask_qsa_logical_indices_for_tree (masks non-ancestor active tokens to -1)
  - GPU Triton kernel: compact_aux_hidden_for_tree (gathers winning branch hidden states for DFlash2)
"""

from __future__ import annotations

import os
import torch

try:
    from vllm.triton_utils import tl, triton
    _HAS_TRITON = True
except Exception:
    try:
        import triton
        import triton.language as tl
        _HAS_TRITON = True
    except Exception:
        _HAS_TRITON = False

TREE_MODE_ENABLED = os.environ.get("QWEN4_DFLASH2_TREE_MODE", "0") == "1"
TREE_TEMP = float(os.environ.get("QWEN4_DFLASH2_TREE_TEMP", "1.5"))

_GLOBAL_TREE_STATE: TreeVerifyState | None = None


def get_tree_state() -> TreeVerifyState | None:
    return _GLOBAL_TREE_STATE


def init_tree_state(
    max_num_reqs: int,
    max_m: int,
    device: torch.device,
    conv_base_col: int = 2,
    ple_state_len: int = 9,
) -> TreeVerifyState:
    global _GLOBAL_TREE_STATE
    _GLOBAL_TREE_STATE = TreeVerifyState(
        max_num_reqs=max_num_reqs,
        max_m=max_m,
        device=device,
        conv_base_col=conv_base_col,
        ple_state_len=ple_state_len,
    )
    return _GLOBAL_TREE_STATE


if _HAS_TRITON:

    @triton.jit
    def _compute_anc_dist_kernel(
        parents_ptr,   # [B, M] int32
        anc_dist_ptr,  # [B, M, MAX_D] int32
        stride_p_b,
        stride_a_b,
        stride_a_u,
        M: tl.constexpr,
        MAX_D: tl.constexpr,
    ):
        b = tl.program_id(0)
        u = tl.program_id(1)
        if u >= M:
            return
        cur = u
        neg = 0
        for d in tl.static_range(0, MAX_D):
            if d == 0:
                val = u
            elif cur >= 0:
                cur = tl.load(parents_ptr + b * stride_p_b + cur)
                if cur >= 0:
                    val = cur
                else:
                    neg = -1
                    val = neg
            else:
                neg -= 1
                val = neg
            tl.store(anc_dist_ptr + b * stride_a_b + u * stride_a_u + d, val)

    @triton.jit
    def _tree_verify_kernel(
        target_tok_ptr,      # [total_logits] int64 (sampled from target distribution at each node)
        draft_tok_ptr,       # [total_logits] int64 (input token ID at each node)
        cu_logits_ptr,       # [B + 1] int32
        parents_ptr,         # [B, MAX_M] int32
        idx_map_ptr,         # [B] int32 (req_state_idx)
        out_sampled_ptr,     # [B, MAX_M] int64
        out_num_sampled_ptr, # [B] int32
        out_win_nodes_ptr,   # [B, MAX_M] int32
        out_compact_ptr,     # [B] int32
        req_gdn_slot_ptr,    # [max_num_reqs] int32
        req_conv_taps_ptr,   # [max_num_reqs, 3] int32
        req_ple_taps_ptr,    # [max_num_reqs, PLE_LEN] int32
        stride_p_b,
        stride_s_b,
        stride_w_b,
        CONV_BASE_COL: tl.constexpr,
        PLE_LEN: tl.constexpr,
        MAX_M: tl.constexpr,
    ):
        b = tl.program_id(0)
        bos = tl.load(cu_logits_ptr + b)
        eos = tl.load(cu_logits_ptr + b + 1)
        m = eos - bos
        req_slot = tl.load(idx_map_ptr + b)

        # Initialize output rows to -1
        offs = tl.arange(0, MAX_M)
        tl.store(out_sampled_ptr + b * stride_s_b + offs, -1)
        tl.store(out_win_nodes_ptr + b * stride_w_b + offs, -1)

        cur = 0
        path_len = 0
        needs_compact = 0
        # Track last 3 winning nodes for GDN conv_state taps
        w_m3 = -3
        w_m2 = -2
        w_m1 = -1

        # Unrolled walk down the tree (at most MAX_M steps)
        done = False
        for step in tl.static_range(0, MAX_M):
            if not done and cur < m:
                y = tl.load(target_tok_ptr + bos + cur)
                tl.store(out_sampled_ptr + b * stride_s_b + step, y)
                tl.store(out_win_nodes_ptr + b * stride_w_b + step, cur)
                if cur != step:
                    needs_compact = 1
                w_m3 = w_m2
                w_m2 = w_m1
                w_m1 = cur
                path_len = step + 1

                # Find child v of cur with draft_tok[bos + v] == y
                matched = -1
                for v in tl.static_range(1, MAX_M):
                    if v > cur and v < m and matched < 0:
                        pv = tl.load(parents_ptr + b * stride_p_b + v)
                        dv = tl.load(draft_tok_ptr + bos + v)
                        if pv == cur and dv == y:
                            matched = v
                if matched >= 0 and step + 1 < MAX_M:
                    cur = matched
                else:
                    done = True

        tl.store(out_num_sampled_ptr + b, path_len)
        tl.store(out_compact_ptr + b, needs_compact)

        if req_slot >= 0:
            # GDN state slot for next step: last winning node index + 1
            tl.store(req_gdn_slot_ptr + req_slot, w_m1 + 1)
            # GDN W=4 conv_state taps for next step (3 columns in conv_state[slot, d, :])
            t0 = CONV_BASE_COL + w_m3
            t1 = CONV_BASE_COL + w_m2
            t2 = CONV_BASE_COL + w_m1
            tl.store(req_conv_taps_ptr + req_slot * 3 + 0, tl.maximum(t0, 0))
            tl.store(req_conv_taps_ptr + req_slot * 3 + 1, tl.maximum(t1, 0))
            tl.store(req_conv_taps_ptr + req_slot * 3 + 2, tl.maximum(t2, 0))

            # PLE dilated conv_state taps (PLE_LEN columns ending at winning path tail)
            # conv_state stores [0..PLE_LEN-2] historical tail, [PLE_LEN-1..] current step nodes
            ple_base = PLE_LEN - 1
            for k in tl.static_range(0, PLE_LEN):
                # Position relative to end of winning path: dist_from_end = PLE_LEN - 1 - k
                idx_in_path = path_len - (PLE_LEN - k)
                if idx_in_path >= 0:
                    wnode = tl.load(out_win_nodes_ptr + b * stride_w_b + idx_in_path)
                    col = ple_base + wnode
                else:
                    col = ple_base + idx_in_path  # negative offset into historical prefix
                tl.store(req_ple_taps_ptr + req_slot * PLE_LEN + k, tl.maximum(col, 0))

    @triton.jit
    def _scatter_proposed_tree_kernel(
        req_state_ptr,     # [B] int64 or int32 (may be strided! < 0 means inert padding row)
        parents_ptr,       # [B, M] int32
        depths_ptr,        # [B, M] int32
        ancmask_ptr,       # [B, M] int32
        req_parents_ptr,   # [max_num_reqs, MAX_M] int32
        req_depths_ptr,    # [max_num_reqs, MAX_M] int32
        req_ancmask_ptr,   # [max_num_reqs, MAX_M] int32
        req_anc_dist_ptr,  # [max_num_reqs, MAX_M, MAX_D] int32
        stride_req,
        stride_in_b,
        stride_out_b,
        stride_ad_b,
        stride_ad_u,
        max_num_reqs,
        M: tl.constexpr,
        MAX_D: tl.constexpr,
    ):
        b = tl.program_id(0)
        u = tl.program_id(1)
        if u >= M:
            return
        req_slot = tl.load(req_state_ptr + b * stride_req).to(tl.int64)
        if req_slot < 0 or req_slot >= max_num_reqs:
            return
        p = tl.load(parents_ptr + b * stride_in_b + u)
        dep = tl.load(depths_ptr + b * stride_in_b + u)
        am = tl.load(ancmask_ptr + b * stride_in_b + u)
        tl.store(req_parents_ptr + req_slot * stride_out_b + u, p)
        tl.store(req_depths_ptr + req_slot * stride_out_b + u, dep)
        tl.store(req_ancmask_ptr + req_slot * stride_out_b + u, am)
        cur = u
        neg = 0
        for d in tl.static_range(0, MAX_D):
            if d == 0:
                val = u
            elif cur >= 0:
                cur = tl.load(parents_ptr + b * stride_in_b + cur)
                if cur >= 0:
                    val = cur
                else:
                    neg = -1
                    val = neg
            else:
                neg -= 1
                val = neg
            tl.store(req_anc_dist_ptr + req_slot * stride_ad_b + u * stride_ad_u + d, val)

    @triton.jit
    def _override_tree_positions_kernel(
        positions_ptr,     # [total_tokens] int64 (in-place override for RoPE)
        cu_qsl_ptr,        # [B + 1] int32
        base_pos_ptr,      # [B] int32 (num_computed_tokens per req)
        depths_ptr,        # [B, MAX_M] int32
        stride_d_b,
        MAX_M: tl.constexpr,
    ):
        b = tl.program_id(0)
        bos = tl.load(cu_qsl_ptr + b)
        eos = tl.load(cu_qsl_ptr + b + 1)
        m = eos - bos
        if m <= 0 or m > MAX_M:
            return
        base = tl.load(base_pos_ptr + b).to(tl.int64)
        offs = tl.arange(0, MAX_M)
        mask = offs < m
        dep = tl.load(depths_ptr + b * stride_d_b + offs, mask=mask, other=0).to(tl.int64)
        tl.store(positions_ptr + bos + offs, base + dep, mask=mask)

    @triton.jit
    def _restore_linear_positions_kernel(
        positions_ptr,     # [total_tokens] int64 (in-place restore to base + u)
        cu_qsl_ptr,        # [B + 1] int32
        base_pos_ptr,      # [B] int32
        MAX_M: tl.constexpr,
    ):
        b = tl.program_id(0)
        bos = tl.load(cu_qsl_ptr + b)
        eos = tl.load(cu_qsl_ptr + b + 1)
        m = eos - bos
        if m <= 0 or m > MAX_M:
            return
        base = tl.load(base_pos_ptr + b).to(tl.int64)
        offs = tl.arange(0, MAX_M)
        mask = offs < m
        tl.store(positions_ptr + bos + offs, base + offs.to(tl.int64), mask=mask)

    @triton.jit
    def _sync_tree_from_mamba_reset_kernel(
        idx_map_ptr,           # [B] int32
        mamba_num_acc_ptr,     # [max_num_reqs] int32
        req_gdn_slot_ptr,      # [max_num_reqs] int32
        req_conv_taps_ptr,     # [max_num_reqs, 3] int32
        req_ple_taps_ptr,      # [max_num_reqs, PLE_LEN] int32
        CONV_BASE_COL: tl.constexpr,
        PLE_LEN: tl.constexpr,
    ):
        b = tl.program_id(0)
        req_slot = tl.load(idx_map_ptr + b)
        if req_slot < 0:
            return
        n_acc = tl.load(mamba_num_acc_ptr + req_slot)
        if n_acc <= 1:
            tl.store(req_gdn_slot_ptr + req_slot, 1)
            tl.store(req_conv_taps_ptr + req_slot * 3 + 0, tl.maximum(CONV_BASE_COL - 2, 0))
            tl.store(req_conv_taps_ptr + req_slot * 3 + 1, tl.maximum(CONV_BASE_COL - 1, 0))
            tl.store(req_conv_taps_ptr + req_slot * 3 + 2, tl.maximum(CONV_BASE_COL, 0))
            for k in tl.static_range(0, PLE_LEN):
                tl.store(req_ple_taps_ptr + req_slot * PLE_LEN + k, k)

    @triton.jit
    def _compact_aux_hidden_kernel(
        aux_ptr,           # [total_tokens, H] bf16 (mutated in-place race-free!)
        cu_qsl_ptr,        # [B + 1] int32
        win_nodes_ptr,     # [B, MAX_M] int32
        num_sampled_ptr,   # [B] int32
        compact_flag_ptr,  # [B] int32
        stride_aux_row,
        stride_w_b,
        MAX_M: tl.constexpr,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        b = tl.program_id(0)
        pid_h = tl.program_id(1)
        if tl.load(compact_flag_ptr + b) == 0:
            return
        n_s = tl.load(num_sampled_ptr + b)
        bos = tl.load(cu_qsl_ptr + b)
        h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        # Ascending k = 1 .. n_s - 1 is race-free in-place because win_nodes[k] >= k always!
        for k in tl.static_range(1, MAX_M):
            if k < n_s:
                src_u = tl.load(win_nodes_ptr + b * stride_w_b + k)
                if src_u != k and src_u >= 0:
                    vals = tl.load(aux_ptr + (bos + src_u) * stride_aux_row + h_offs, mask=h_mask)
                    tl.store(aux_ptr + (bos + k) * stride_aux_row + h_offs, vals, mask=h_mask)


class TreeVerifyState:
    """Fixed-address GPU buffers holding active draft tree topology per request."""

    def __init__(
        self,
        max_num_reqs: int,
        max_m: int,
        device: torch.device,
        conv_base_col: int = 2,
        ple_state_len: int = 9,
        max_anc_dist: int = 16,
    ) -> None:
        self.max_num_reqs = int(max_num_reqs)
        self.max_m = int(max_m)
        self.device = device
        self.conv_base_col = int(conv_base_col)
        self.ple_state_len = int(ple_state_len)
        self.max_anc_dist = int(max_anc_dist)

        lin_parents = torch.arange(-1, max_m - 1, dtype=torch.int32, device=device)
        lin_depths = torch.arange(0, max_m, dtype=torch.int32, device=device)
        lin_anc = torch.tensor(
            [(1 << (u + 1)) - 1 for u in range(max_m)], dtype=torch.int32, device=device
        )
        lin_anc_dist = torch.tensor(
            [[u - d for d in range(max_anc_dist)] for u in range(max_m)],
            dtype=torch.int32,
            device=device,
        )

        # Persistent per-req_state buffers (indexed by req_state_idx)
        self.req_parents = lin_parents.unsqueeze(0).repeat(max_num_reqs, 1).contiguous()
        self.req_depths = lin_depths.unsqueeze(0).repeat(max_num_reqs, 1).contiguous()
        self.req_ancmask = lin_anc.unsqueeze(0).repeat(max_num_reqs, 1).contiguous()
        self.req_anc_dist = lin_anc_dist.unsqueeze(0).repeat(max_num_reqs, 1, 1).contiguous()
        self.req_prev_gdn_slot = torch.ones((max_num_reqs,), dtype=torch.int32, device=device)
        self.req_prev_conv_taps = torch.tensor(
            [max(0, conv_base_col - 2), max(0, conv_base_col - 1), conv_base_col],
            dtype=torch.int32,
            device=device,
        ).unsqueeze(0).repeat(max_num_reqs, 1).contiguous()
        self.req_prev_ple_taps = torch.arange(
            0, ple_state_len, dtype=torch.int32, device=device
        ).unsqueeze(0).repeat(max_num_reqs, 1).contiguous()

        # Batch-aligned fixed-address staging buffers for FULL CUDA graph replay
        self.batch_parents = self.req_parents.clone()
        self.batch_depths = self.req_depths.clone()
        self.batch_ancmask = self.req_ancmask.clone()
        self.batch_anc_dist = self.req_anc_dist.clone()
        self.batch_prev_gdn_slot = self.req_prev_gdn_slot.clone()
        self.batch_prev_conv_taps = self.req_prev_conv_taps.clone()
        self.batch_prev_ple_taps = self.req_prev_ple_taps.clone()
        self.batch_base_prefix_lens = torch.zeros((max_num_reqs,), dtype=torch.int32, device=device)
        self.batch_tree_positions = torch.zeros((max_num_reqs * max_m,), dtype=torch.int32, device=device)

        # Scratch outputs of tree verification
        self.winning_nodes = torch.full((max_num_reqs, max_m), -1, dtype=torch.int32, device=device)
        self.needs_compact = torch.zeros((max_num_reqs,), dtype=torch.int32, device=device)
        self.num_reqs_active = 0
        self.active = False
        self._debug = os.environ.get("QWEN4_TREE_DEBUG", "0") == "1"
        self._debug_steps = 0

    def reset_req_linear(self, req_state_indices: torch.Tensor) -> None:
        """Reset given request slots to standard linear chain (e.g., on prefill)."""
        if req_state_indices.numel() == 0:
            return
        m = self.max_m
        dev = self.device
        lin_p = torch.arange(-1, m - 1, dtype=torch.int32, device=dev)
        lin_d = torch.arange(0, m, dtype=torch.int32, device=dev)
        lin_a = torch.tensor([(1 << (u + 1)) - 1 for u in range(m)], dtype=torch.int32, device=dev)
        lin_ad = torch.tensor(
            [[u - d for d in range(self.max_anc_dist)] for u in range(m)],
            dtype=torch.int32,
            device=dev,
        )
        self.req_parents[req_state_indices] = lin_p
        self.req_depths[req_state_indices] = lin_d
        self.req_ancmask[req_state_indices] = lin_a
        self.req_anc_dist[req_state_indices] = lin_ad
        self.req_prev_gdn_slot[req_state_indices] = 1
        bc = self.conv_base_col
        self.req_prev_conv_taps[req_state_indices] = torch.tensor(
            [max(0, bc - 2), max(0, bc - 1), bc], dtype=torch.int32, device=dev
        )
        self.req_prev_ple_taps[req_state_indices] = torch.arange(
            0, self.ple_state_len, dtype=torch.int32, device=dev
        )

    def store_proposed_tree(
        self,
        req_state_indices: torch.Tensor,
        parents: torch.Tensor,
        depths: torch.Tensor,
        ancmask: torch.Tensor,
    ) -> None:
        """CUDA-graph-safe scatter of newly proposed tree topology into per-req state buffers."""
        b, m = parents.shape
        if _HAS_TRITON and parents.is_cuda:
            _scatter_proposed_tree_kernel[(b, m)](
                req_state_indices,
                parents,
                depths,
                ancmask,
                self.req_parents,
                self.req_depths,
                self.req_ancmask,
                self.req_anc_dist,
                req_state_indices.stride(0),
                parents.stride(0),
                self.req_parents.stride(0),
                self.req_anc_dist.stride(0),
                self.req_anc_dist.stride(1),
                self.max_num_reqs,
                M=m,
                MAX_D=self.max_anc_dist,
                num_warps=1,
            )
            return
        valid = req_state_indices >= 0
        idx = req_state_indices[valid]
        self.req_parents[idx, :m] = parents[valid]
        self.req_depths[idx, :m] = depths[valid]
        self.req_ancmask[idx, :m] = ancmask[valid]

    def sync_from_mamba_num_accepted(
        self,
        idx_mapping: torch.Tensor,
        mamba_num_accepted: torch.Tensor | None,
        num_reqs: int,
    ) -> None:
        """Zero-sync reset of GDN/PLE taps whenever Mamba preprocess/postprocess reset num_accepted to 1."""
        if (
            mamba_num_accepted is None
            or num_reqs <= 0
            or not (_HAS_TRITON and idx_mapping.is_cuda)
        ):
            return
        _sync_tree_from_mamba_reset_kernel[(num_reqs,)](
            idx_mapping,
            mamba_num_accepted,
            self.req_prev_gdn_slot,
            self.req_prev_conv_taps,
            self.req_prev_ple_taps,
            CONV_BASE_COL=self.conv_base_col,
            PLE_LEN=self.ple_state_len,
            num_warps=1,
        )

    def stage_batch(
        self,
        idx_mapping: torch.Tensor,
        base_prefix_lens: torch.Tensor,
    ) -> None:
        """Gather per-request tree metadata into fixed-address batch buffers before graph replay."""
        b = idx_mapping.shape[0]
        self.num_reqs_active = b
        self.batch_parents[:b].copy_(self.req_parents[idx_mapping])
        self.batch_depths[:b].copy_(self.req_depths[idx_mapping])
        self.batch_ancmask[:b].copy_(self.req_ancmask[idx_mapping])
        self.batch_anc_dist[:b].copy_(self.req_anc_dist[idx_mapping])
        self.batch_prev_gdn_slot[:b].copy_(self.req_prev_gdn_slot[idx_mapping])
        self.batch_prev_conv_taps[:b].copy_(self.req_prev_conv_taps[idx_mapping])
        self.batch_prev_ple_taps[:b].copy_(self.req_prev_ple_taps[idx_mapping])
        self.batch_base_prefix_lens[:b].copy_(base_prefix_lens[:b])
        m = self.max_m
        self.batch_tree_positions[: b * m].copy_(
            (self.batch_base_prefix_lens[:b].unsqueeze(1) + self.batch_depths[:b, :m]).reshape(-1)
        )

    def apply_rope_positions(
        self,
        positions: torch.Tensor,
        cu_qsl: torch.Tensor,
        num_reqs: int,
    ) -> None:
        """Override RoPE positions[bos + u] = base_prefix_len + tree_depths[b, u] in-place."""
        if not (_HAS_TRITON and positions.is_cuda):
            return
        max_m_pow2 = 1 << (self.max_m - 1).bit_length()
        _override_tree_positions_kernel[(num_reqs,)](
            positions,
            cu_qsl,
            self.batch_base_prefix_lens,
            self.batch_depths,
            self.batch_depths.stride(0),
            MAX_M=max_m_pow2,
            num_warps=1,
        )

    def restore_linear_positions(
        self,
        positions: torch.Tensor,
        cu_qsl: torch.Tensor,
        num_reqs: int,
    ) -> None:
        """Restore positions[bos + u] = base_prefix_len + u in-place after target forward."""
        if not (_HAS_TRITON and positions.is_cuda):
            return
        max_m_pow2 = 1 << (self.max_m - 1).bit_length()
        _restore_linear_positions_kernel[(num_reqs,)](
            positions,
            cu_qsl,
            self.batch_base_prefix_lens,
            MAX_M=max_m_pow2,
            num_warps=1,
        )

    def compact_hidden_inplace(
        self,
        tensor: torch.Tensor,
        cu_qsl: torch.Tensor,
        num_sampled: torch.Tensor,
        num_reqs: int,
    ) -> None:
        """In-place race-free compaction of winning branch hidden states [total_tokens, H]."""
        if not (_HAS_TRITON and tensor.is_cuda) or tensor.ndim != 2:
            return
        H = tensor.shape[1]
        BLOCK_H = 256
        _compact_aux_hidden_kernel[(num_reqs, triton.cdiv(H, BLOCK_H))](
            tensor,
            cu_qsl,
            self.winning_nodes,
            num_sampled,
            self.needs_compact,
            tensor.stride(0),
            self.winning_nodes.stride(0),
            MAX_M=self.max_m,
            H=H,
            BLOCK_H=BLOCK_H,
            num_warps=4,
        )

    def compact_qsa_caches_after_verify(
        self,
        static_forward_context: dict,
        attn_metadata: dict | None,
        cu_qsl: torch.Tensor,
        num_sampled: torch.Tensor,
        num_reqs: int,
    ) -> None:
        """Compact QSA main KV cache & indexer raw_key_cache rows using exact slot_mapping."""
        if not (_HAS_TRITON and isinstance(attn_metadata, dict)):
            return
        for layer_name, layer in static_forward_context.items():
            indexer = getattr(layer, "indexer", None)
            if indexer is None:
                continue
            main_md = attn_metadata.get(layer_name)
            if main_md is None:
                continue
            index_group = getattr(layer, "index_group", None)
            # 1. Compact main QSA KV cache using exact slot_mapping (100% bounds-checked)
            if index_group is not None:
                cache = index_group.cache(0)
                if cache.view is not None and cache.slot_mapping is not None:
                    c_tensor = cache.view.cache  # [num_blocks, block_size, row_width]
                    if self._debug and self._debug_steps == 1:
                        print(
                            f"[TREE_DBG_CACHE {layer_name}] resident shape={tuple(c_tensor.shape)} "
                            f"stride={tuple(c_tensor.stride())} dtype={c_tensor.dtype} "
                            f"sm[:8]={cache.slot_mapping[:8].tolist()}",
                            flush=True,
                        )
                    if c_tensor.ndim == 3 and c_tensor.stride(-1) == 1:
                        compact_by_slot_mapping_for_tree(
                            c_tensor,
                            cache.slot_mapping,
                            cu_qsl,
                            self.winning_nodes[:num_reqs],
                            num_sampled[:num_reqs],
                            self.needs_compact[:num_reqs],
                            num_reqs,
                        )
            else:
                kv = getattr(layer, "kv_cache", None)
                sm = getattr(main_md, "slot_mapping", None)
                if isinstance(kv, torch.Tensor) and sm is not None and kv.numel() > 0:
                    if kv.ndim >= 3 and kv.shape[1] == main_md.block_size and kv.is_contiguous():
                        c3 = kv.reshape(kv.shape[0], kv.shape[1], -1)
                        compact_by_slot_mapping_for_tree(
                            c3,
                            sm,
                            cu_qsl,
                            self.winning_nodes[:num_reqs],
                            num_sampled[:num_reqs],
                            self.needs_compact[:num_reqs],
                            num_reqs,
                        )
            # 2. Compact indexer raw_key_cache [num_blocks, page_size, 1, head_dim]
            raw_cache_obj = getattr(indexer, "raw_key_cache", None)
            if raw_cache_obj is not None:
                raw_md = attn_metadata.get(raw_cache_obj.prefix)
                raw_kv = getattr(raw_cache_obj, "kv_cache", None)
                raw_sm = getattr(raw_md, "slot_mapping", None) if raw_md is not None else None
                if (
                    raw_sm is not None
                    and isinstance(raw_kv, torch.Tensor)
                    and raw_kv.numel() > 0
                    and raw_kv.is_contiguous()
                ):
                    if self._debug and self._debug_steps == 1:
                        print(
                            f"[TREE_DBG_RAW {layer_name}] raw_kv shape={tuple(raw_kv.shape)} "
                            f"stride={tuple(raw_kv.stride())} dtype={raw_kv.dtype} "
                            f"raw_sm[:8]={raw_sm[:8].tolist()}",
                            flush=True,
                        )
                    c3 = raw_kv.reshape(raw_kv.shape[0], raw_kv.shape[1], -1)
                    compact_by_slot_mapping_for_tree(
                        c3,
                        raw_sm,
                        cu_qsl,
                        self.winning_nodes[:num_reqs],
                        num_sampled[:num_reqs],
                        self.needs_compact[:num_reqs],
                        num_reqs,
                    )

    def verify_gpu(
        self,
        target_tokens: torch.Tensor,  # [total_logits] int64 (exact target sample at each node)
        draft_tokens: torch.Tensor,   # [total_logits] int64 (input token ID at each node)
        cu_num_logits: torch.Tensor,  # [B + 1] int32
        idx_mapping: torch.Tensor,    # [B] int32
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run zero-sync GPU tree verification; returns (sampled [B, max_m], num_sampled [B])."""
        b = cu_num_logits.shape[0] - 1
        max_m_pow2 = 1 << (self.max_m - 1).bit_length()
        sampled = torch.full((b, self.max_m), -1, dtype=torch.int64, device=self.device)
        num_sampled = torch.empty((b,), dtype=torch.int32, device=self.device)
        _tree_verify_kernel[(b,)](
            target_tokens,
            draft_tokens,
            cu_num_logits,
            self.batch_parents,
            idx_mapping,
            sampled,
            num_sampled,
            self.winning_nodes,
            self.needs_compact,
            self.req_prev_gdn_slot,
            self.req_prev_conv_taps,
            self.req_prev_ple_taps,
            self.batch_parents.stride(0),
            sampled.stride(0),
            self.winning_nodes.stride(0),
            CONV_BASE_COL=self.conv_base_col,
            PLE_LEN=self.ple_state_len,
            MAX_M=max_m_pow2,
            num_warps=1,
        )
        if self._debug and self._debug_steps < 12:
            self._debug_steps += 1
            print(
                f"[TREE_DBG step={self._debug_steps}] L={self.batch_base_prefix_lens[:b].tolist()} "
                f"par={self.batch_parents[0, :self.max_m].tolist()} "
                f"dep={self.batch_depths[0, :self.max_m].tolist()} "
                f"dft={draft_tokens[:self.max_m].tolist()} "
                f"tgt={target_tokens[:self.max_m].tolist()} "
                f"win={self.winning_nodes[0, :self.max_m].tolist()} "
                f"ns={num_sampled[:b].tolist()} cmp={self.needs_compact[:b].tolist()} "
                f"gdn_slot={self.req_prev_gdn_slot[idx_mapping[:b]].tolist()} "
                f"conv_taps={self.req_prev_conv_taps[idx_mapping[0]].tolist()}",
                flush=True,
            )
        return sampled, num_sampled


if _HAS_TRITON:
    @triton.jit
    def _remap_qsa_logical_kernel(
        logical_ptr,       # [B*M, W] int32 (mutated in-place)
        base_pos_ptr,      # [B] int32
        depths_ptr,        # [B, MAX_M] int32
        anc_dist_ptr,      # [B, MAX_M, MAX_D] int32
        stride_log_row,
        stride_d_b,
        stride_a_b,
        stride_a_u,
        M: tl.constexpr,
        W: tl.constexpr,
        MAX_D: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        row = tl.program_id(0)
        b = row // M
        u = row % M
        col = tl.program_id(1) * BLOCK_W + tl.arange(0, BLOCK_W)
        mask = col < W
        tok = tl.load(logical_ptr + row * stride_log_row + col, mask=mask, other=-1)
        L = tl.load(base_pos_ptr + b)
        dep = tl.load(depths_ptr + b * stride_d_b + u)
        pos = L + dep
        is_active = mask & (tok >= L) & (tok <= pos)
        dist = tl.where(is_active, pos - tok, 0)
        dist_clamped = tl.minimum(tl.maximum(dist, 0), MAX_D - 1)
        anc = tl.load(
            anc_dist_ptr + b * stride_a_b + u * stride_a_u + dist_clamped,
            mask=is_active,
            other=0,
        )
        new_tok = tl.where(is_active, L + anc, tl.where(tok > pos, -1, tok))
        tl.store(logical_ptr + row * stride_log_row + col, new_tok, mask=mask)

    @triton.jit
    def _compact_paged_rows_kernel(
        cache_ptr,         # flattened [num_blocks * page_stride_rows, ROW_ELEMS]
        block_table_ptr,   # [B, table_width] int32
        base_pos_ptr,      # [B] int32
        win_nodes_ptr,     # [B, MAX_M] int32
        num_sampled_ptr,   # [B] int32
        compact_flag_ptr,  # [B] int32
        stride_bt_b,
        stride_w_b,
        stride_block_elems,
        stride_token_elems,
        PAGE_SIZE: tl.constexpr,
        ROW_ELEMS: tl.constexpr,
        MAX_M: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        b = tl.program_id(0)
        pid_e = tl.program_id(1)
        if tl.load(compact_flag_ptr + b) == 0:
            return
        n_s = tl.load(num_sampled_ptr + b)
        L = tl.load(base_pos_ptr + b)
        e_offs = pid_e * BLOCK_E + tl.arange(0, BLOCK_E)
        e_mask = e_offs < ROW_ELEMS
        # Ascending k = 1 .. n_s - 1 is race-free in-place because topological order
        # guarantees winning_nodes[k] >= k for every step k!
        for k in tl.static_range(1, MAX_M):
            if k < n_s:
                src_u = tl.load(win_nodes_ptr + b * stride_w_b + k)
                if src_u != k and src_u >= 0:
                    src_pos = L + src_u
                    dst_pos = L + k
                    src_blk = tl.load(block_table_ptr + b * stride_bt_b + src_pos // PAGE_SIZE).to(tl.int64)
                    dst_blk = tl.load(block_table_ptr + b * stride_bt_b + dst_pos // PAGE_SIZE).to(tl.int64)
                    src_off = (src_pos % PAGE_SIZE).to(tl.int64)
                    dst_off = (dst_pos % PAGE_SIZE).to(tl.int64)
                    if src_blk >= 0 and dst_blk >= 0:
                        vals = tl.load(
                            cache_ptr + src_blk * stride_block_elems + src_off * stride_token_elems + e_offs,
                            mask=e_mask,
                        )
                        tl.store(
                            cache_ptr + dst_blk * stride_block_elems + dst_off * stride_token_elems + e_offs,
                            vals,
                            mask=e_mask,
                        )

    @triton.jit
    def _compact_by_slot_mapping_kernel(
        cache_ptr,          # [num_blocks, page_size, row_elems]
        slot_mapping_ptr,   # [num_sm] int64 or int32
        cu_qsl_ptr,         # [B + 1] int32
        win_nodes_ptr,      # [B, MAX_M] int32
        num_sampled_ptr,    # [B] int32
        compact_flag_ptr,   # [B] int32
        stride_w_b,
        stride_block_elems,
        stride_token_elems,
        num_sm,
        total_slots,
        PAGE_SIZE: tl.constexpr,
        ROW_ELEMS: tl.constexpr,
        MAX_M: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        b = tl.program_id(0)
        pid_e = tl.program_id(1)
        if tl.load(compact_flag_ptr + b) == 0:
            return
        n_s = tl.load(num_sampled_ptr + b)
        bos = tl.load(cu_qsl_ptr + b).to(tl.int64)
        e_offs = pid_e * BLOCK_E + tl.arange(0, BLOCK_E)
        e_mask = e_offs < ROW_ELEMS
        for k in tl.static_range(1, MAX_M):
            if k < n_s:
                src_u = tl.load(win_nodes_ptr + b * stride_w_b + k).to(tl.int64)
                if src_u != k and src_u >= 0:
                    s_idx = bos + src_u
                    d_idx = bos + k
                    if s_idx >= 0 and s_idx < num_sm and d_idx >= 0 and d_idx < num_sm:
                        src_slot = tl.load(slot_mapping_ptr + s_idx).to(tl.int64)
                        dst_slot = tl.load(slot_mapping_ptr + d_idx).to(tl.int64)
                        if (
                            src_slot >= 0
                            and dst_slot >= 0
                            and src_slot < total_slots
                            and dst_slot < total_slots
                            and src_slot != dst_slot
                        ):
                            src_blk = src_slot // PAGE_SIZE
                            src_off = src_slot % PAGE_SIZE
                            dst_blk = dst_slot // PAGE_SIZE
                            dst_off = dst_slot % PAGE_SIZE
                            vals = tl.load(
                                cache_ptr + src_blk * stride_block_elems + src_off * stride_token_elems + e_offs,
                                mask=e_mask,
                            )
                            tl.store(
                                cache_ptr + dst_blk * stride_block_elems + dst_off * stride_token_elems + e_offs,
                                vals,
                                mask=e_mask,
                            )


def compact_by_slot_mapping_for_tree(
    kv_cache_3d: torch.Tensor,      # [num_blocks, page_size, row_elems]
    slot_mapping: torch.Tensor,     # [num_tokens] int64/int32
    cu_qsl: torch.Tensor,           # [B + 1] int32
    winning_nodes: torch.Tensor,    # [B, MAX_M] int32
    num_sampled: torch.Tensor,      # [B] int32
    needs_compact: torch.Tensor,    # [B] int32
    num_reqs: int,
) -> None:
    """Bounds-safe in-place compaction of winning branch KV rows using exact slot_mapping."""
    if kv_cache_3d.dtype == torch.float8_e4m3fn:
        kv_cache_3d = kv_cache_3d.view(torch.uint8)
    page_size = kv_cache_3d.shape[1]
    row_elems = kv_cache_3d.shape[2]
    total_slots = kv_cache_3d.shape[0] * page_size
    max_m = winning_nodes.shape[1]
    BLOCK_E = 256
    _compact_by_slot_mapping_kernel[(num_reqs, triton.cdiv(row_elems, BLOCK_E))](
        kv_cache_3d,
        slot_mapping,
        cu_qsl,
        winning_nodes,
        num_sampled,
        needs_compact,
        winning_nodes.stride(0),
        kv_cache_3d.stride(0),
        kv_cache_3d.stride(1),
        slot_mapping.numel(),
        total_slots,
        PAGE_SIZE=page_size,
        ROW_ELEMS=row_elems,
        MAX_M=max_m,
        BLOCK_E=BLOCK_E,
        num_warps=4,
    )


def remap_qsa_logical_indices_for_tree(
    logical_indices: torch.Tensor,  # [B*M, W] int32, mutated in-place
    base_prefix_lens: torch.Tensor, # [B] int32 (committed prefix length L per request)
    depths: torch.Tensor,           # [B, M] int32
    anc_dist: torch.Tensor,         # [B, M, MAX_D] int32
) -> torch.Tensor:
    """Remap active-step logical tokens (>= L) to their exact tree ancestor KV slots."""
    B, M = depths.shape
    W = logical_indices.shape[1]
    MAX_D = anc_dist.shape[2]
    if _HAS_TRITON and logical_indices.is_cuda:
        BLOCK_W = 256
        _remap_qsa_logical_kernel[(B * M, triton.cdiv(W, BLOCK_W))](
            logical_indices,
            base_prefix_lens,
            depths,
            anc_dist,
            logical_indices.stride(0),
            depths.stride(0),
            anc_dist.stride(0),
            anc_dist.stride(1),
            M=M,
            W=W,
            MAX_D=MAX_D,
            BLOCK_W=BLOCK_W,
            num_warps=4,
        )
        return logical_indices
    # Fallback eager path
    view = logical_indices.view(B, M, W)
    L = base_prefix_lens.view(B, 1, 1)
    pos = L + depths.view(B, M, 1)
    is_active = (view >= L) & (view <= pos)
    dist = (pos - view).clamp(min=0, max=MAX_D - 1)
    anc = torch.gather(anc_dist, 2, dist.long())
    view.copy_(torch.where(is_active, L + anc, torch.where(view > pos, -1, view)))
    return logical_indices


def mask_qsa_logical_indices_for_tree(
    logical_indices: torch.Tensor,  # [B*M, W] int32, mutated in-place
    base_prefix_lens: torch.Tensor, # [B] int32 (committed prefix length L per request)
    ancmask: torch.Tensor,          # [B, M] int32 (bit j set iff j is ancestor of node u)
) -> torch.Tensor:
    """Legacy mask helper (kept for backwards compatibility; prefer remap_qsa_logical_indices_for_tree)."""
    B, M = ancmask.shape
    W = logical_indices.shape[1]
    view = logical_indices.view(B, M, W)
    L = base_prefix_lens.view(B, 1, 1)
    is_active = view >= L
    j = (view - L).clamp(min=0, max=30)
    anc = ancmask.view(B, M, 1)
    allowed = ((anc >> j) & 1) != 0
    view.masked_fill_(is_active & (~allowed), -1)
    return logical_indices


def compact_paged_kv_for_tree(
    kv_cache_3d: torch.Tensor,      # [num_blocks, page_size, row_elems] (contiguous in last dim)
    block_table: torch.Tensor,      # [B, table_width] int32
    base_prefix_lens: torch.Tensor, # [B] int32
    winning_nodes: torch.Tensor,    # [B, MAX_M] int32
    num_sampled: torch.Tensor,      # [B] int32
    needs_compact: torch.Tensor,    # [B] int32
) -> None:
    """In-place race-free compaction of winning tree branch rows into slots L..L+path_len-1."""
    B = block_table.shape[0]
    page_size = kv_cache_3d.shape[1]
    row_elems = kv_cache_3d.shape[2]
    max_m = winning_nodes.shape[1]
    BLOCK_E = 256
    _compact_paged_rows_kernel[(B, triton.cdiv(row_elems, BLOCK_E))](
        kv_cache_3d,
        block_table,
        base_prefix_lens,
        winning_nodes,
        num_sampled,
        needs_compact,
        block_table.stride(0),
        winning_nodes.stride(0),
        kv_cache_3d.stride(0),
        kv_cache_3d.stride(1),
        PAGE_SIZE=page_size,
        ROW_ELEMS=row_elems,
        MAX_M=max_m,
        BLOCK_E=BLOCK_E,
        num_warps=4,
    )
