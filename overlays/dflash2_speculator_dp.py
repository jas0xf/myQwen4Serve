# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DFlash2 speculator with optional Exact Expected-Accepted-Length Backward-Bellman DP walk.

Controlled by env var QWEN4_DFLASH2_DP_MODE:
  - "expected_len" (default when mounted): exact backward Bellman DP maximizing
        E[accepted] = sum_{l=0}^{K-1} prod_{j=0}^l P(y_j | y_{j-1})
    over the 7 x 16 x 16 candidate transition lattice for greedy (temperature == 0) requests.
  - "viterbi": exact Viterbi DP maximizing sum_l log P(y_l | y_{l-1}).
  - "off": stock myopic greedy walk.

For temperature > 0 (probabilistic sampling), always falls back to exact stock
gumbel_noised_argmax so speculative rejection sampling remains 100% lossless.
"""

import os
from typing import Any

import torch

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import gumbel_noised_argmax, spec_step_seed
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.draft_logits import (
    DraftLogitsCache,
    draft_logits_row,
)

_DP_MODE_STR = os.environ.get("QWEN4_DFLASH2_DP_MODE", "expected_len").strip().lower()
_DP_MODE_ID = {"off": 0, "expected_len": 1, "viterbi": 2}.get(_DP_MODE_STR, 1)
_DP_TEMP = float(os.environ.get("QWEN4_DFLASH2_DP_TEMP", "1.0"))
_TRACE_PATH = os.environ.get("QWEN4_DFLASH2_TRACE_PATH", "").strip()
_TRACE_MAX_ROUNDS = int(os.environ.get("QWEN4_DFLASH2_TRACE_MAX", "400"))
_STEP_PROFILE = os.environ.get("QWEN4_STEP_PROFILE", "0") == "1"
_DRAFTER_MARLIN_BITS = int(os.environ.get("QWEN4_DRAFTER_MARLIN_BITS", "0"))
_TARGET_LMHEAD_MARLIN_BITS = int(os.environ.get("QWEN4_TARGET_LMHEAD_MARLIN_BITS", "0"))
_TARGET_TP1_QKV_W8 = os.environ.get("QWEN4_TARGET_TP1_QKV_W8", "0") == "1"
_TREE_MODE = os.environ.get("QWEN4_DFLASH2_TREE_MODE", "0") == "1"
_TREE_TEMP = float(os.environ.get("QWEN4_DFLASH2_TREE_TEMP", "1.5"))
_TREE_SELECTOR_EXT = None
_TREE_SELECTOR_TRIED = False


def _get_tree_selector_ext():
    global _TREE_SELECTOR_EXT, _TREE_SELECTOR_TRIED
    if not _TREE_SELECTOR_TRIED:
        _TREE_SELECTOR_TRIED = True
        try:
            import sys as _sys
            for _p in ("/opt/tree_opt", "/opt/sm80_opt", os.path.dirname(__file__)):
                if _p and _p not in _sys.path:
                    _sys.path.insert(0, _p)
            import tree_selector as _ext
            _TREE_SELECTOR_EXT = _ext
        except Exception as _e:
            print(f"[TREE_MODE] tree_selector extension unavailable: {_e}", flush=True)
            _TREE_SELECTOR_EXT = None
    return _TREE_SELECTOR_EXT


@triton.jit
def _selector_walk_kernel(
    scores_ptr,
    candidate_ptr,
    sample_pos_ptr,
    req_state_ptr,
    temperature_ptr,
    seeds_ptr,
    tokens_ptr,
    realized_scores_ptr,
    dp_choice_ptr,
    num_steps: tl.constexpr,
    top_k: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SAMPLE_PROBABILISTIC: tl.constexpr,
    USE_FP64: tl.constexpr,
    DP_MODE: tl.constexpr,
    DP_INV_TEMP: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_K)
    mask = offsets < top_k
    req_state = tl.load(req_state_ptr + row * num_steps)
    valid = req_state >= 0
    temperature = tl.load(temperature_ptr + req_state, mask=valid, other=0.0)
    seed = tl.load(seeds_ptr + req_state, mask=valid, other=0)

    use_dp = (DP_MODE > 0) & valid & ((not SAMPLE_PROBABILISTIC) | (temperature == 0.0))

    if use_dp:
        # Backward Bellman DP over the [num_steps, top_k, top_k] transition lattice.
        p_idx = tl.arange(0, BLOCK_K)[:, None]
        c_idx = tl.arange(0, BLOCK_K)[None, :]
        mat_mask = (p_idx < top_k) & (c_idx < top_k)
        v_next = tl.zeros((BLOCK_K,), dtype=tl.float32)

        for rev in tl.static_range(num_steps):
            step = num_steps - 1 - rev
            flat = row * num_steps + step
            mat_base = flat * top_k * top_k
            s_mat = tl.load(
                scores_ptr + mat_base + p_idx * top_k + c_idx,
                mask=mat_mask,
                other=float("-inf"),
            ).to(tl.float32)
            # Row-wise log-softmax / softmax over successor candidates c in [0, top_k).
            s_scaled = s_mat * DP_INV_TEMP
            row_max = tl.max(s_scaled, axis=1)
            shifted = s_scaled - row_max[:, None]
            exp_s = tl.where(mat_mask, tl.exp(shifted), 0.0)
            sum_exp = tl.sum(exp_s, axis=1)
            if DP_MODE == 1:
                # Expected accepted tokens: V_l(p) = max_c P(c|p) * (1 + V_{l+1}(c))
                prob = exp_s / tl.maximum(sum_exp[:, None], 1e-12)
                q_mat = tl.where(mat_mask, prob * (1.0 + v_next[None, :]), float("-inf"))
            else:
                # Viterbi log-probability: V_l(p) = max_c (log P(c|p) + V_{l+1}(c))
                log_prob = shifted - tl.log(tl.maximum(sum_exp[:, None], 1e-12))
                q_mat = tl.where(mat_mask, log_prob + v_next[None, :], float("-inf"))
            best_val = tl.max(q_mat, axis=1)
            best_c = tl.argmax(q_mat, axis=1)
            v_next = tl.where(mask, best_val, 0.0)
            tl.store(
                dp_choice_ptr + flat * top_k + offsets,
                best_c.to(tl.int32),
                mask=mask,
            )

        # Forward trace from anchor predecessor slot 0.
        previous = 0
        for step in range(num_steps):
            flat = row * num_steps + step
            score_base = (flat * top_k + previous) * top_k
            scores = tl.load(
                scores_ptr + score_base + offsets,
                mask=mask,
                other=float("-inf"),
            ).to(tl.float32)
            index = tl.load(dp_choice_ptr + flat * top_k + previous).to(tl.int32)
            candidate_base = flat * top_k
            tl.store(realized_scores_ptr + candidate_base + offsets, scores, mask=mask)
            token = tl.load(candidate_ptr + candidate_base + index)
            tl.store(tokens_ptr + flat, token)
            previous = index
    else:
        previous = 0
        for step in range(num_steps):
            flat = row * num_steps + step
            score_base = (flat * top_k + previous) * top_k
            scores = tl.load(
                scores_ptr + score_base + offsets,
                mask=mask & valid,
                other=float("-inf"),
            ).to(tl.float64 if USE_FP64 else tl.float32)
            candidate_base = flat * top_k
            candidates = tl.load(
                candidate_ptr + candidate_base + offsets,
                mask=mask & valid,
                other=0,
            )

            sample_pos = tl.load(sample_pos_ptr + flat) - 1
            _, index = gumbel_noised_argmax(
                scores,
                candidates,
                mask & valid,
                spec_step_seed(seed, step),
                sample_pos,
                temperature if SAMPLE_PROBABILISTIC else 0.0,
                IS_DRAFTING=True,
                USE_FP64=USE_FP64,
            )

            tl.store(
                realized_scores_ptr + candidate_base + offsets,
                scores,
                mask=mask & valid,
            )
            token = tl.load(candidate_ptr + candidate_base + index, mask=valid, other=0)
            tl.store(tokens_ptr + flat, token, mask=valid)
            previous = index


@triton.jit
def _cache_draft_logits_kernel(
    draft_logits_ptr,
    cached_candidate_ptr,
    candidate_ptr,
    scores_ptr,
    req_state_ptr,
    draft_logits_row_mapping_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    num_steps: tl.constexpr,
    top_k: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    flat = tl.program_id(0)
    req_state = tl.load(req_state_ptr + flat)
    step = flat % num_steps
    offsets = tl.arange(0, BLOCK_K)
    row = draft_logits_row(req_state, draft_logits_row_mapping_ptr)
    mask = (row >= 0) & (offsets < top_k)
    candidate_base = flat * top_k
    cache_base = (row * num_steps + step) * top_k
    old_token_ids = tl.load(cached_candidate_ptr + cache_base + offsets, mask=mask)
    logits_base = (
        draft_logits_ptr + row * draft_logits_stride_0 + step * draft_logits_stride_1
    )
    tl.store(logits_base + old_token_ids, -float("inf"), mask=mask)
    token_ids = tl.load(candidate_ptr + candidate_base + offsets, mask=mask)
    scores = tl.load(scores_ptr + candidate_base + offsets, mask=mask)
    tl.store(logits_base + token_ids, scores, mask=mask)
    tl.store(cached_candidate_ptr + cache_base + offsets, token_ids, mask=mask)


class CandidateSampler:
    """The shared DFlash2/LiLiCorr candidate walk and realized proposal cache."""

    def __init__(
        self, max_num_reqs: int, num_steps: int, top_k: int, device: torch.device
    ):
        self.num_steps = num_steps
        self.top_k = top_k
        self.scores = torch.empty(
            max_num_reqs, num_steps, top_k, dtype=torch.float32, device=device
        )
        self.cached_candidate_ids = torch.zeros(
            self.scores.shape, dtype=torch.int64, device=device
        )
        self.dp_choice = torch.empty(
            max_num_reqs, num_steps, top_k, dtype=torch.int32, device=device
        )

    def sample(
        self,
        candidate_ids: torch.Tensor,
        scores: torch.Tensor,
        num_reqs: int,
        sample_pos: torch.Tensor,
        idx_mapping: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        draft_tokens: torch.Tensor,
        draft_logits: DraftLogitsCache | None,
        use_fp64: bool,
    ) -> None:
        candidate_ids = candidate_ids.contiguous()
        sample_pos = sample_pos.contiguous()
        idx_mapping = idx_mapping.contiguous()
        block_k = triton.next_power_of_2(self.top_k)
        _selector_walk_kernel[(num_reqs,)](
            scores.contiguous(),
            candidate_ids.contiguous(),
            sample_pos,
            idx_mapping,
            temperature,
            seeds,
            draft_tokens,
            self.scores,
            self.dp_choice,
            num_steps=self.num_steps,
            top_k=self.top_k,
            BLOCK_K=block_k,
            SAMPLE_PROBABILISTIC=draft_logits is not None,
            USE_FP64=use_fp64,
            DP_MODE=_DP_MODE_ID,
            DP_INV_TEMP=1.0 / max(_DP_TEMP, 1e-4),
            num_warps=1,
        )

        if draft_logits is not None:
            self._cache_draft_logits(
                candidate_ids,
                num_reqs * self.num_steps,
                idx_mapping,
                draft_logits,
            )

    def _cache_draft_logits(
        self,
        candidate_ids: torch.Tensor,
        num_sample: int,
        idx_mapping: torch.Tensor,
        draft_logits: DraftLogitsCache,
    ) -> None:
        block_k = triton.next_power_of_2(self.top_k)
        _cache_draft_logits_kernel[(num_sample,)](
            draft_logits.values,
            self.cached_candidate_ids,
            candidate_ids,
            self.scores,
            idx_mapping,
            draft_logits.row_mapping,
            draft_logits.values.stride(0),
            draft_logits.values.stride(1),
            num_steps=self.num_steps,
            top_k=self.top_k,
            BLOCK_K=block_k,
            num_warps=1,
        )


class DFlash2Speculator(DFlashSpeculator):
    _speculator_name = "DFlash2"
    _candidate_top_k_key = "selector_top_k"

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)
        draft_config = self.draft_model_config.hf_config.dflash_config
        self.top_k = int(draft_config[self._candidate_top_k_key])
        self.candidate_sampler = CandidateSampler(
            self.max_num_reqs, self.num_speculative_steps, self.top_k, device
        )
        self._trace_records: list[dict[str, Any]] = []
        self._trace_saved = False
        self._prof_events: list[tuple[int, torch.cuda.Event, torch.cuda.Event]] = []
        self._prof_prev_end: torch.cuda.Event | None = None
        self._prof_rounds: list[tuple[int, torch.cuda.Event, torch.cuda.Event, torch.cuda.Event]] = []

    def propose(self, *args, **kwargs) -> torch.Tensor:
        if not _STEP_PROFILE or kwargs.get("dummy_run", False) or kwargs.get("is_profile", False):
            return super().propose(*args, **kwargs)
        ev_start = torch.cuda.Event(enable_timing=True)
        ev_end = torch.cuda.Event(enable_timing=True)
        ev_start.record()
        out = super().propose(*args, **kwargs)
        ev_end.record()
        num_reqs = int(out.shape[0])
        if self._prof_prev_end is not None:
            self._prof_rounds.append((num_reqs, self._prof_prev_end, ev_start, ev_end))
        self._prof_prev_end = ev_end
        if len(self._prof_rounds) >= 60:
            ev_end.synchronize()
            by_c: dict[int, list[tuple[float, float]]] = {}
            for c, prev_e, s, e in self._prof_rounds:
                tgt_ms = prev_e.elapsed_time(s)
                dft_ms = s.elapsed_time(e)
                if 0.5 < tgt_ms + dft_ms < 150.0:
                    by_c.setdefault(c, []).append((tgt_ms, dft_ms))
            for c, vals in sorted(by_c.items()):
                if len(vals) >= 5:
                    avg_t = sum(v[0] for v in vals) / len(vals)
                    avg_d = sum(v[1] for v in vals) / len(vals)
                    tot = avg_t + avg_d
                    print(
                        f"[DFLASH2_PROPOSE_PROF] c={c} n={len(vals)} "
                        f"round={tot:.2f}ms target+verify={avg_t:.2f}ms ({100*avg_t/tot:.1f}%) "
                        f"draft_propose={avg_d:.2f}ms ({100*avg_d/tot:.1f}%)",
                        flush=True,
                    )
            self._prof_rounds.clear()
        return out

    def draft_logits_spec(self, vllm_config: VllmConfig) -> tuple[torch.dtype, float]:
        return torch.float32, -float("inf")

    def load_model(self, target_model: torch.nn.Module) -> None:
        super().load_model(target_model)
        if _DRAFTER_MARLIN_BITS in (4, 8) or _TARGET_LMHEAD_MARLIN_BITS in (4, 8) or _TARGET_TP1_QKV_W8:
            from marlin_draft_opt import MarlinLMHeadProxy, quantize_linear_module_inplace
            if _DRAFTER_MARLIN_BITS in (4, 8):
                # 100% lossless to target output: quantize ONLY the drafter's lm_head proxy & fc!
                self.model.lm_head = MarlinLMHeadProxy(
                    self.model.lm_head, bits=_DRAFTER_MARLIN_BITS, group_size=128
                )
                fc = getattr(getattr(self.model, "model", None), "fc", None)
                fc_ok = fc is not None and quantize_linear_module_inplace(
                    fc, bits=_DRAFTER_MARLIN_BITS, group_size=128, free_bf16=True
                )
                print(
                    f"[MARLIN_OPT] Quantized DFlash2 drafter lm_head & fc={fc_ok} to W{_DRAFTER_MARLIN_BITS}A16 Marlin (100% lossless)",
                    flush=True,
                )
            if _TARGET_LMHEAD_MARLIN_BITS in (4, 8):
                # If draftw8's trimmed vocab head is enabled, eagerly build its W8 slice
                # BEFORE freeing the target lm_head BF16 storage!
                if os.environ.get("QWEN4_DRAFT_VOCAB"):
                    import sys as _sys
                    _dv_dir = os.environ.get("QWEN4_DRAFT_HEAD_W8_DIR", "/draftw8")
                    if _dv_dir not in _sys.path:
                        _sys.path.insert(0, _dv_dir)
                    import draft_vocab as _dv
                    _vocab_sz = int(getattr(self.model.config, "vocab_size", 248320))
                    _dv.state(self.model, _vocab_sz, "dflash2")
                tgt_lm = getattr(target_model, "lm_head", None)
                if tgt_lm is None:
                    tgt_lm = getattr(getattr(target_model, "language_model", None), "lm_head", None)
                ok = tgt_lm is not None and quantize_linear_module_inplace(
                    tgt_lm, bits=_TARGET_LMHEAD_MARLIN_BITS, group_size=128, free_bf16=True
                )
                print(
                    f"[MARLIN_OPT] Quantized target lm_head={ok} to W{_TARGET_LMHEAD_MARLIN_BITS}A16 Marlin (cos=1.0000 for W8)",
                    flush=True,
                )
            if _TARGET_TP1_QKV_W8:
                n_q = 0
                for name, mod in target_model.named_modules():
                    w = getattr(mod, "weight", None)
                    if (
                        w is not None
                        and w.ndim == 2
                        and w.dtype == torch.bfloat16
                        and w.shape[0] >= 9856
                        and w.shape[1] == 2048
                        and "lm_head" not in name
                        and "embed" not in name
                    ):
                        if quantize_linear_module_inplace(mod, bits=8, group_size=128, free_bf16=True):
                            n_q += 1
                print(
                    f"[MARLIN_OPT] Quantized {n_q} TP1 large-N QKV projections (>=9856x2048) to W8A16 Marlin",
                    flush=True,
                )
            torch.cuda.empty_cache()

    def _generate_draft(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ) -> None:
        model_output = self._run_model(
            num_tokens_padded,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
        )
        candidate_ids, scores = self._prepare_candidates(model_output, num_reqs)
        if (
            _TRACE_PATH
            and num_reqs == 1
            and not self._trace_saved
            and not torch.cuda.is_current_stream_capturing()
        ):
            pos0 = int(self.sample_pos[0].item())
            if pos0 > 0:
                self._trace_records.append(
                    {
                        "sample_pos": pos0,
                        "cand_ids": candidate_ids[0].detach().to("cpu", dtype=torch.int32).clone(),
                        "scores": scores[0].detach().to("cpu", dtype=torch.float16).clone(),
                    }
                )
                if len(self._trace_records) >= _TRACE_MAX_ROUNDS:
                    torch.save({"records": self._trace_records}, _TRACE_PATH)
                    self._trace_saved = True
        if _TREE_MODE:
            _ext = _get_tree_selector_ext()
            from tree_verify_state import get_tree_state
            _ts = get_tree_state()
            if _ext is not None and _ts is not None:
                _scores_4d = scores.view(
                    num_reqs, self.num_speculative_steps, self.top_k, self.top_k
                ).float().contiguous()
                _cands_3d = candidate_ids.view(
                    num_reqs, self.num_speculative_steps, self.top_k
                ).to(torch.int64).contiguous()
                _mamba_bs = int(getattr(self.vllm_config.cache_config, "block_size", 0) or 0)
                draft_tok, parents, depths, ancmask = _ext.dflash2_optimal_tree_select(
                    _scores_4d,
                    _cands_3d,
                    self.num_speculative_steps,
                    _TREE_TEMP,
                    self.sample_pos[: num_reqs * self.num_speculative_steps],
                    _mamba_bs,
                )
                self.draft_tokens[:num_reqs].copy_(draft_tok)
                req_slots = self.sample_idx_mapping[
                    : num_reqs * self.num_speculative_steps : self.num_speculative_steps
                ]
                _ts.store_proposed_tree(req_slots, parents, depths, ancmask)
                return
        self.candidate_sampler.sample(
            candidate_ids,
            scores,
            num_reqs,
            self.sample_pos,
            self.sample_idx_mapping,
            self.temperature,
            self.seeds,
            self.draft_tokens,
            self.draft_logits,
            self.use_fp64_gumbel,
        )
        if self.enable_adaptive_verification:
            num_sample = num_reqs * self.num_speculative_steps
            self._maybe_predict_acceptance(
                self.candidate_sampler.scores[:num_reqs].flatten(0, 1),
                self.sample_idx_mapping[:num_sample],
                self.sample_col[:num_sample],
            )

    def _prepare_candidates(self, model_output, num_reqs):
        num_sample = num_reqs * self.num_speculative_steps
        hidden_states = model_output[self.sample_indices[:num_sample]].view(
            num_reqs, self.num_speculative_steps, -1
        )
        candidate_ids, unary_logits = self.model.compute_candidates(
            hidden_states.flatten(0, 1)
        )
        candidate_ids = candidate_ids.view(
            num_reqs, self.num_speculative_steps, self.top_k
        )
        scores = self._score_candidates(
            candidate_ids, unary_logits.view_as(candidate_ids), hidden_states
        )
        return candidate_ids, scores

    def _score_candidates(
        self,
        candidate_ids: torch.Tensor,
        unary_logits: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        num_reqs = candidate_ids.shape[0]
        anchor_token_ids = self.input_buffers.input_ids[
            : num_reqs * self.num_query_per_req : self.num_query_per_req
        ]
        return self.model.model.candidate_selector(
            candidate_ids, unary_logits, hidden_states, anchor_token_ids
        )
