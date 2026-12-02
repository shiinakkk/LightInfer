from __future__ import annotations

import torch
import torch.nn as nn


class GLM5MoE(nn.Module):
    """288 routed + 1 shared expert (top-8) FP8 MoE using DeepGEMM + silu_and_mul_fp8_quant."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        n_routed_experts: int = 288,
        num_experts_per_tok: int = 8,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.n_routed_experts = n_routed_experts
        self.num_experts_per_tok = num_experts_per_tok

    def forward(self, hidden_states: torch.Tensor, batch_meta: object) -> torch.Tensor:
        raise NotImplementedError(
            "Wire to lightops.ops.{moe_topk_route, fp8_grouped_gemm_*, silu_and_mul_fp8_quant}"
        )
