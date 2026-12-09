from __future__ import annotations

from collections import deque
from typing import Any

import torch

from lightinfer.memory.state import register_state_manager


@register_state_manager("kda_state")
class KDAStateManager:
    """Built-in StateManager for 34-layer KDA Recurrent + Q/K/V Conv1d + ReplaySSM Ring Buffer."""

    name = "kda_state"
    is_paged: bool = False

    def __init__(
        self,
        num_kda_layers: int,
        num_slots: int,
        num_heads_per_rank: int = 16,
        head_dim: int = 128,
        short_conv_k: int = 4,
        max_reqs: int = 32,
        replay_ring_capacity: int = 6,
        state_dtype: torch.dtype = torch.float32,
        conv_dtype: torch.dtype = torch.bfloat16,
        layer_indices: tuple[int, ...] | None = None,
        device: torch.device | str = "cpu",
        allocate_tensors: bool = False,
    ) -> None:
        self.num_kda_layers = num_kda_layers
        self.num_slots = num_slots
        self.num_heads_per_rank = num_heads_per_rank
        self.head_dim = head_dim
        self.short_conv_k = short_conv_k
        self.max_reqs = max_reqs
        self.replay_ring_capacity = replay_ring_capacity
        self.device = torch.device(device)
        if layer_indices is None:
            layer_indices = tuple(range(num_kda_layers))
        self.layer_indices = tuple(layer_indices)
        self.layer_to_slot: dict[int, int] = {l: i for i, l in enumerate(self.layer_indices)}

        self._free_slots: deque[int] = deque(range(num_slots))
        self._req_handles: dict[str, list[int]] = {}
        self.ssm_buffer: torch.Tensor | None = None
        self.conv_q_buffer: torch.Tensor | None = None
        self.conv_k_buffer: torch.Tensor | None = None
        self.conv_v_buffer: torch.Tensor | None = None
        self.conv_buffer: torch.Tensor | None = None
        self.replay_ring: torch.Tensor | None = None
        # Static pre-allocated verify rollback buffers (fixed GPU addresses for CUDA Graph capture)
        self._spec_slots: list[int] | None = None
        self._spec_active_b: int = 0
        self._spec_active_s: int = 0
        self._spec_max_b: int = 0
        self._spec_max_s: int = 0
        self._spec_ssm_snap: torch.Tensor | None = None
        self._spec_conv_snap: dict[str, torch.Tensor] | None = None
        self._spec_ssm_steps: torch.Tensor | None = None
        self._spec_conv_steps: dict[str, torch.Tensor] | None = None

        if allocate_tensors and num_slots > 0 and num_kda_layers > 0:
            self.ssm_buffer = torch.zeros(
                (num_kda_layers, num_slots, num_heads_per_rank, head_dim, head_dim),
                dtype=state_dtype,
                device=self.device,
            )
            conv_shape = (num_kda_layers, num_slots, num_heads_per_rank * head_dim, short_conv_k)
            self.conv_q_buffer = torch.zeros(conv_shape, dtype=conv_dtype, device=self.device)
            self.conv_k_buffer = torch.zeros(conv_shape, dtype=conv_dtype, device=self.device)
            self.conv_v_buffer = torch.zeros(conv_shape, dtype=conv_dtype, device=self.device)
            self.conv_buffer = self.conv_q_buffer
            self.replay_ring = torch.zeros(
                (num_kda_layers, max_reqs, replay_ring_capacity, num_heads_per_rank, head_dim),
                dtype=conv_dtype,
                device=self.device,
            )

    @property
    def num_free(self) -> int:
        return len(self._free_slots)

    @property
    def num_used(self) -> int:
        return self.num_slots - len(self._free_slots)

    def alloc(self, req_id: str, num_units: int = 1) -> list[int]:
        if num_units > len(self._free_slots):
            raise RuntimeError(
                f"KDAStateManager OOM: requested {num_units} slots, {len(self._free_slots)} free"
            )
        slots = [self._free_slots.popleft() for _ in range(num_units)]
        if self.ssm_buffer is not None:
            for s in slots:
                self.ssm_buffer[:, s].zero_()
                self.conv_q_buffer[:, s].zero_()
                self.conv_k_buffer[:, s].zero_()
                self.conv_v_buffer[:, s].zero_()
        return slots

    def free(self, handles: list[int] | tuple[int, ...]) -> None:
        self._free_slots.extend(handles)

    def ensure_req(self, req_id: str, total_tokens: int) -> list[int]:
        del total_tokens
        handles = self._req_handles.get(req_id)
        if not handles:
            handles = self.alloc(req_id, 1)
            self._req_handles[req_id] = handles
        return handles

    def release_req(self, req_id: str) -> None:
        handles = self._req_handles.pop(req_id, None)
        if handles:
            self.free(handles)

    def capture_dummy_handle(self) -> int:
        return max(0, self.num_slots - 1)

    def checkpoint(self, req_id: str, token_pos: int, src_slot: int | None = None) -> list[int]:
        dst = self.alloc(req_id, 1)
        if src_slot is not None and self.ssm_buffer is not None:
            d = dst[0]
            self.ssm_buffer[:, d].copy_(self.ssm_buffer[:, src_slot])
            self.conv_q_buffer[:, d].copy_(self.conv_q_buffer[:, src_slot])
            self.conv_k_buffer[:, d].copy_(self.conv_k_buffer[:, src_slot])
            self.conv_v_buffer[:, d].copy_(self.conv_v_buffer[:, src_slot])
        return dst

    def restore(self, req_id: str, handles: list[int], dst_slot: int | None = None) -> None:
        if dst_slot is not None and handles and self.ssm_buffer is not None:
            src = handles[0]
            self.ssm_buffer[:, dst_slot].copy_(self.ssm_buffer[:, src])
            self.conv_q_buffer[:, dst_slot].copy_(self.conv_q_buffer[:, src])
            self.conv_k_buffer[:, dst_slot].copy_(self.conv_k_buffer[:, src])
            self.conv_v_buffer[:, dst_slot].copy_(self.conv_v_buffer[:, src])

    def ensure_spec_buffers(self, max_batch: int, max_steps: int) -> None:
        """Pre-allocate fixed-address verify rollback buffers once (zero malloc during CUDA Graph)."""
        if self.ssm_buffer is None:
            return
        if (
            self._spec_ssm_steps is not None
            and max_batch <= self._spec_max_b
            and max_steps <= self._spec_max_s
        ):
            return
        cap_b = max(max_batch, self._spec_max_b)
        cap_s = max(max_steps, self._spec_max_s, self.replay_ring_capacity)
        self._spec_max_b = cap_b
        self._spec_max_s = cap_s
        with torch.inference_mode(False):
            self._spec_ssm_snap = torch.empty(
                (self.num_kda_layers, cap_b, self.num_heads_per_rank, self.head_dim, self.head_dim),
                dtype=self.ssm_buffer.dtype,
                device=self.device,
            )
            conv_snap_shape = (
                self.num_kda_layers,
                cap_b,
                self.num_heads_per_rank * self.head_dim,
                self.short_conv_k,
            )
            self._spec_conv_snap = {
                "conv_q_buffer": torch.empty(conv_snap_shape, dtype=self.conv_q_buffer.dtype, device=self.device),
                "conv_k_buffer": torch.empty(conv_snap_shape, dtype=self.conv_k_buffer.dtype, device=self.device),
                "conv_v_buffer": torch.empty(conv_snap_shape, dtype=self.conv_v_buffer.dtype, device=self.device),
            }
            self._spec_ssm_steps = torch.empty(
                (self.num_kda_layers, cap_b, cap_s, self.num_heads_per_rank, self.head_dim, self.head_dim),
                dtype=self.ssm_buffer.dtype,
                device=self.device,
            )
            conv_step_shape = (
                self.num_kda_layers,
                cap_b,
                cap_s,
                self.num_heads_per_rank * self.head_dim,
                self.short_conv_k,
            )
            self._spec_conv_steps = {
                "conv_q_buffer": torch.empty(conv_step_shape, dtype=self.conv_q_buffer.dtype, device=self.device),
                "conv_k_buffer": torch.empty(conv_step_shape, dtype=self.conv_k_buffer.dtype, device=self.device),
                "conv_v_buffer": torch.empty(conv_step_shape, dtype=self.conv_v_buffer.dtype, device=self.device),
            }

    def snapshot_for_spec(self, batch: Any) -> None:
        """Snapshot pre-verify SSM & conv1d states into static fixed-address rollback buffers."""
        if self.ssm_buffer is None:
            return
        if isinstance(batch, dict):
            explicit_slots = batch.get("slots")
            req_ids = batch.get("req_ids") or ([batch["req_id"]] if "req_id" in batch else [])
            s_len = int(batch.get("num_verify_tokens", self.replay_ring_capacity))
        else:
            explicit_slots = None
            req_ids = list(getattr(batch, "req_ids", ()))
            s_len = int(getattr(batch, "num_verify_tokens", self.replay_ring_capacity))
        if explicit_slots is not None:
            slots = [int(s) for s in explicit_slots]
        else:
            slots = [self._req_handles[rid][0] for rid in req_ids if rid in self._req_handles]
        if not slots:
            return
        b_sz = len(slots)
        self.ensure_spec_buffers(b_sz, s_len)
        self._spec_slots = slots
        self._spec_active_b = b_sz
        self._spec_active_s = s_len
        for bi, slot in enumerate(slots):
            self._spec_ssm_snap[:, bi].copy_(self.ssm_buffer[:, slot])
            self._spec_conv_snap["conv_q_buffer"][:, bi].copy_(self.conv_q_buffer[:, slot])
            self._spec_conv_snap["conv_k_buffer"][:, bi].copy_(self.conv_k_buffer[:, slot])
            self._spec_conv_snap["conv_v_buffer"][:, bi].copy_(self.conv_v_buffer[:, slot])

    def commit_spec(self, batch: Any, accept_lens: torch.Tensor) -> None:
        """Commit exact ReplaySSM & conv1d states at `accept_lens` and discard rejected draft steps."""
        del batch
        if self.ssm_buffer is None or not self._spec_slots:
            return
        slots = self._spec_slots
        max_s = self._spec_active_s
        for bi, slot in enumerate(slots):
            acc = int(accept_lens[bi].item())
            if acc <= 0:
                if self._spec_ssm_snap is not None:
                    self.ssm_buffer[:, slot].copy_(self._spec_ssm_snap[:, bi])
                if self._spec_conv_snap is not None:
                    self.conv_q_buffer[:, slot].copy_(self._spec_conv_snap["conv_q_buffer"][:, bi])
                    self.conv_k_buffer[:, slot].copy_(self._spec_conv_snap["conv_k_buffer"][:, bi])
                    self.conv_v_buffer[:, slot].copy_(self._spec_conv_snap["conv_v_buffer"][:, bi])
            else:
                step_idx = min(acc, max_s) - 1
                self.ssm_buffer[:, slot].copy_(self._spec_ssm_steps[:, bi, step_idx])
                self.conv_q_buffer[:, slot].copy_(self._spec_conv_steps["conv_q_buffer"][:, bi, step_idx])
                self.conv_k_buffer[:, slot].copy_(self._spec_conv_steps["conv_k_buffer"][:, bi, step_idx])
                self.conv_v_buffer[:, slot].copy_(self._spec_conv_steps["conv_v_buffer"][:, bi, step_idx])
        self._spec_slots = None
        self._spec_active_b = 0
        self._spec_active_s = 0

    def evict_to_tier(self, handles: list[int], ctx: Any) -> None:
        return None

    def prefetch_from_tier(self, handles: list[int], ctx: Any) -> None:
        return None

    def prepare_step(self, batch: Any, ctx: Any) -> None:
        del batch, ctx
        return None

    def bind(
        self,
        op: str,
        ctx: Any,
        *,
        layer: int | None = None,
        phase: str = "decode",
        field: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Bind layer-local (or custom) KDA state views + per-step indices for `op`."""
        del kwargs
        meta = getattr(ctx, "batch_meta", None)
        slot = int(self.layer_to_slot[layer]) if layer is not None else 0
        if op == "causal_conv1d_prefill":
            conv_buf = getattr(self, field or "conv_q_buffer")[slot]
            return conv_buf, meta.kda_cache_indices, meta.cu_seqlens
        if op == "causal_conv1d_update":
            field_name = field or "conv_q_buffer"
            conv_buf = getattr(self, field_name)[slot]
            if phase == "verify":
                conv_steps = (
                    self._spec_conv_steps[field_name][slot, : self._spec_active_b, : self._spec_active_s]
                    if (self._spec_conv_steps is not None and self._spec_active_b > 0)
                    else None
                )
                return conv_buf, meta.kda_cache_indices, conv_steps
            return conv_buf, meta.kda_cache_indices
        if op == "kda_chunk_prefill":
            return self.ssm_buffer[slot], int(meta.kda_cache_indices[0].item())
        if op == "kda_recurrent_decode":
            return self.ssm_buffer[slot], meta.kda_cache_indices
        if op == "kda_replayssm_verify":
            ssm_steps = (
                self._spec_ssm_steps[slot, : self._spec_active_b, : self._spec_active_s]
                if (self._spec_ssm_steps is not None and self._spec_active_b > 0)
                else None
            )
            return self.ssm_buffer[slot], meta.kda_cache_indices, meta.accept_lens, ssm_steps
        return self.ssm_buffer[slot] if (layer is not None and self.ssm_buffer is not None) else self
