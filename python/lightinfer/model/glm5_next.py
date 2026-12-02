from __future__ import annotations

import torch
import torch.nn as nn

from lightinfer.config import EngineConfig
from lightinfer.model.layers.dsa_attn import DSAAttention
from lightinfer.model.layers.kda_attn import KDAAttention
from lightinfer.model.layers.linear import FP8BlockLinear
from lightinfer.model.layers.mhc import MHC4ResidualNorm
from lightinfer.model.layers.moe import GLM5MoE
from lightinfer.model.layers.mtp import MTPDraftHead
from lightinfer.model.registry import register_model


class GLM5NextDecoderLayer(nn.Module):
    """Single GLM-5.3-Flash layer: (KDA or DSA) + (Dense FFN or 288+1 MoE) + 4-stream mHC."""

    def __init__(self, cfg: EngineConfig, layer_idx: int) -> None:
        super().__init__()
        mcfg = cfg.model
        self.layer_idx = layer_idx
        self.is_dsa = mcfg.is_dsa_layer(layer_idx)
        self.is_moe = mcfg.is_moe_layer(layer_idx)

        self.attn_mhc_norm = MHC4ResidualNorm(mcfg.hidden_size, mcfg.num_mhc_streams)
        if self.is_dsa:
            self.self_attn: nn.Module = DSAAttention(
                layer_idx=layer_idx,
                hidden_size=mcfg.hidden_size,
                num_heads=mcfg.num_attention_heads // cfg.parallel.tp_size,
                kv_lora_rank=mcfg.kv_lora_rank,
                qk_rope_head_dim=mcfg.qk_rope_head_dim,
                index_head_dim=mcfg.index_head_dim,
            )
        else:
            self.self_attn = KDAAttention(
                layer_idx=layer_idx,
                hidden_size=mcfg.hidden_size,
                num_heads=mcfg.num_attention_heads // cfg.parallel.tp_size,
                head_dim=mcfg.kda_head_dim,
            )

        self.ffn_mhc_norm = MHC4ResidualNorm(mcfg.hidden_size, mcfg.num_mhc_streams)
        if self.is_moe:
            self.ffn: nn.Module = GLM5MoE(
                hidden_size=mcfg.hidden_size,
                intermediate_size=mcfg.moe_intermediate_size,
                n_routed_experts=mcfg.n_routed_experts,
                num_experts_per_tok=mcfg.num_experts_per_tok,
            )
        else:
            self.ffn = FP8BlockLinear(mcfg.hidden_size, mcfg.hidden_size, mcfg.fp8_block_size)


@register_model("glm5_next")
class GLM5NextForCausalLM(nn.Module):
    """GLM-5.3-Flash (320B-A18B, FP8): 34x KDA + 11x DSA, 3x Dense + 42x MoE, 1L MTP."""

    def __init__(self, cfg: EngineConfig) -> None:
        super().__init__()
        self.cfg = cfg
        mcfg = cfg.model
        self.layers = nn.ModuleList(
            [GLM5NextDecoderLayer(cfg, i) for i in range(mcfg.num_hidden_layers)]
        )
        self.mtp_head = (
            MTPDraftHead(mcfg.hidden_size, mcfg.vocab_size)
            if mcfg.num_nextn_predict_layers > 0
            else None
        )

    def summary(self) -> dict[str, int]:
        n_dsa = sum(1 for layer in self.layers if layer.is_dsa)
        n_kda = len(self.layers) - n_dsa
        n_moe = sum(1 for layer in self.layers if layer.is_moe)
        n_dense = len(self.layers) - n_moe
        return {
            "total_layers": len(self.layers),
            "kda_layers": n_kda,
            "dsa_layers": n_dsa,
            "dense_layers": n_dense,
            "moe_layers": n_moe,
        }

    def forward(self, input_ids: torch.Tensor, batch_meta: object) -> torch.Tensor:
        raise NotImplementedError("Full forward will be wired in Milestone 1.2")
