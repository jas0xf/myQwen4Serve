"""Online W4A16 / W8A16 Marlin weight-only quantization for Qwen4 DFlash2 drafter & large BF16 heads.

Measured on CMP 170HX (SM80):
  - TP1 lm_head (248320x2048): BF16 783us -> W4A16 208us (3.77x!), W8A16 361us (2.17x, cos=1.0000)
  - TP2 lm_head (124160x2048): BF16 310us -> W4A16 109us (2.84x!), W8A16 165us (1.88x, cos=1.0000)
  - DFlash2 fc  (  2048x10240): BF16  38us -> W4A16  24us (1.58x!), W8A16  26us (1.45x, cos=1.0000)

Quantizing DFlash2's lm_head & fc is 100% lossless to target model output because the target
verifier always validates every proposed token against its own logits.
"""

from __future__ import annotations

import logging
import torch
from torch import nn

from vllm import _custom_ops as ops
from vllm.model_executor.layers.quantization.utils import marlin_utils as mu
from vllm.scalar_type import scalar_types

logger = logging.getLogger(__name__)


def pack_bf16_to_marlin(
    w_bf16: torch.Tensor,
    *,
    bits: int = 4,
    group_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, object, int, int]:
    """Quantize a [N, K] BF16 weight matrix online into SM80 Marlin W{bits}A16 format."""
    assert bits in (4, 8), f"Unsupported Marlin bits: {bits}"
    assert w_bf16.ndim == 2, f"Expected 2D weight, got {w_bf16.shape}"
    N, K = int(w_bf16.shape[0]), int(w_bf16.shape[1])
    assert N % 64 == 0 and K % max(128, group_size) == 0, (
        f"Marlin requires N%64==0 and K%128==0, got ({N}, {K})"
    )
    device = w_bf16.device
    w = w_bf16.detach().float()
    wg = w.view(N, K // group_size, group_size)
    maxq = (1 << (bits - 1)) - 1
    zp = 1 << (bits - 1)
    scales = (wg.abs().amax(dim=-1) / maxq).clamp(min=1e-6)
    q = torch.round(wg / scales.unsqueeze(-1)).clamp(-zp, maxq).to(torch.int32) + zp
    q = q.view(N, K).t().contiguous()  # [K, N]
    pf = 32 // bits
    shifts = (torch.arange(pf, device=device, dtype=torch.int32) * bits).view(1, pf, 1)
    q_packed = (q.view(K // pf, pf, N) << shifts).sum(dim=1, dtype=torch.int32).contiguous()
    q_marlin = ops.gptq_marlin_repack(q_packed, K, N, bits)
    s_t = scales.t().contiguous().to(torch.bfloat16)
    s_marlin = mu.marlin_permute_scales(s_t, K, N, group_size)
    workspace = mu.marlin_make_workspace_new(device)
    qtype = scalar_types.uint4b8 if bits == 4 else scalar_types.uint8b128
    del w, wg, scales, q, q_packed, s_t
    return q_marlin, s_marlin, workspace, qtype, N, K


class _MarlinApplyMethod:
    """Drop-in quant_method exposing .apply(layer, x, bias=None) for Marlin W{4,8}A16."""

    def __init__(
        self,
        q_marlin: torch.Tensor,
        s_marlin: torch.Tensor,
        workspace: torch.Tensor,
        qtype: object,
        N: int,
        K: int,
    ) -> None:
        self.q_marlin = q_marlin
        self.s_marlin = s_marlin
        self.workspace = workspace
        self.qtype = qtype
        self.N = N
        self.K = K

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, self.K)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        M = int(x2d.shape[0])
        out = ops.marlin_gemm(
            x2d,
            None,
            self.q_marlin,
            bias,
            self.s_marlin,
            None,
            None,
            self.workspace,
            self.qtype,
            M,
            self.N,
            self.K,
        )
        return out.reshape(*orig_shape, self.N)


class MarlinLMHeadProxy(nn.Module):
    """Lightweight VocabParallelEmbedding proxy backed by a Marlin W4/W8 weight."""

    def __init__(self, orig_lm_head: nn.Module, *, bits: int = 4, group_size: int = 128) -> None:
        super().__init__()
        self.tp_size = orig_lm_head.tp_size
        self.shard_indices = orig_lm_head.shard_indices
        self.org_vocab_size = getattr(orig_lm_head, "org_vocab_size", orig_lm_head.weight.shape[0])
        self.padding_size = getattr(orig_lm_head, "padding_size", 0)
        q_m, s_m, ws, qt, N, K = pack_bf16_to_marlin(
            orig_lm_head.weight, bits=bits, group_size=group_size
        )
        self.register_buffer("qweight", q_m, persistent=False)
        self.register_buffer("scales", s_m, persistent=False)
        self.register_buffer("workspace", ws, persistent=False)
        self.quant_method = _MarlinApplyMethod(self.qweight, self.scales, self.workspace, qt, N, K)


def quantize_linear_module_inplace(
    linear_mod: nn.Module,
    *,
    bits: int = 4,
    group_size: int = 128,
    free_bf16: bool = True,
) -> bool:
    """Replace an unquantized BF16 Linear/LMHead module's quant_method with Marlin W{bits}A16."""
    w = getattr(linear_mod, "weight", None)
    if w is None or w.ndim != 2 or w.dtype != torch.bfloat16 or not w.is_cuda:
        return False
    N, K = int(w.shape[0]), int(w.shape[1])
    if N % 64 != 0 or K % max(128, group_size) != 0:
        return False
    q_m, s_m, ws, qt, N, K = pack_bf16_to_marlin(w, bits=bits, group_size=group_size)
    linear_mod.register_buffer("_marlin_qweight", q_m, persistent=False)
    linear_mod.register_buffer("_marlin_scales", s_m, persistent=False)
    linear_mod.register_buffer("_marlin_workspace", ws, persistent=False)
    linear_mod.quant_method = _MarlinApplyMethod(
        linear_mod._marlin_qweight,
        linear_mod._marlin_scales,
        linear_mod._marlin_workspace,
        qt,
        N,
        K,
    )
    if free_bf16:
        # Release the BF16 tensor storage while keeping an empty stub for any metadata checks.
        linear_mod.weight = nn.Parameter(
            torch.empty((0,), dtype=torch.bfloat16, device=w.device), requires_grad=False
        )
    return True
