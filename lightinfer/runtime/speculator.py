"""Speculative decoding protocol, registry, and built-in MTP5 speculator."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import lightops
import torch

from lightinfer.config import SpecConfig
from lightinfer.memory.state import StateManager


@dataclass
class DraftPacket:
    """Candidate draft tokens + optional verification mask passed between propose() and verify()."""

    draft_token_ids: torch.Tensor
    verify_mask: torch.Tensor | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class SpecStepResult:
    """Outcome of one speculative propose -> verify -> accept/commit -> draft-extend round."""

    accepted_tokens: list[int]
    draft_tokens: list[int]
    num_matched: int
    accept_len: int


@runtime_checkable
class Speculator(Protocol):
    """Protocol for speculative decoding & verification (MTP 5-step, Block Verification, EAGLE)."""

    name: str

    @property
    def num_verify_tokens(self) -> int: ...
    def propose(self, batch: Any, runner: Any, ctx: Any) -> DraftPacket: ...
    def verify(self, batch: Any, draft: DraftPacket, runner: Any, ctx: Any) -> torch.Tensor: ...
    def accept_and_commit(
        self,
        batch: Any,
        draft: DraftPacket,
        target_logits: torch.Tensor,
        state_managers: list[StateManager],
        ctx: Any,
    ) -> Any: ...


_SPECULATORS: dict[str, type[Any]] = {}


def register_speculator(name: str) -> Callable[[type[Any]], type[Any]]:
    def dec(cls: type[Any]) -> type[Any]:
        _SPECULATORS[name] = cls
        return cls

    return dec


def get_speculator(name: str) -> type[Any]:
    return _SPECULATORS[name]


@register_speculator("mtp_eagle")
class MTP5Speculator:
    """Built-in K-step MTP (K+1 verify tokens) + ReplaySSM-aware Speculator.

    Lifecycle per request:
    1. `on_prefill`: runs companion draft `forward_prefill` on shifted prompt tokens + target
       hidden states to populate Layer-45 KV cache and produce the 1st draft token & hidden state.
    2. `propose`: rolls the draft model autoregressively for remaining `K - 1` decode steps to
       produce `K` candidate draft tokens.
    3. `verify`: snapshots target states and runs a single target `forward_verify` on
       `[last_token, d_1, ..., d_K]` (`K + 1` tokens), capturing target logits & hidden states.
    4. `accept_and_commit`: evaluates `mtp_verify_accept`, commits target ReplaySSM/conv1d states
       at `accept_len` (rolling back rejected draft steps), and extends draft KV with the
       accepted tokens + true target hidden states to seed the next round.
    """

    name = "mtp_eagle"

    def __init__(self, cfg: SpecConfig) -> None:
        self.cfg = cfg
        self._req_next_draft: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self._req_draft_seq_len: dict[str, int] = {}

    @property
    def num_verify_tokens(self) -> int:
        return self.cfg.num_draft_tokens if self.cfg.enabled else 1

    @property
    def num_draft_steps(self) -> int:
        if not self.cfg.enabled:
            return 0
        return max(1, min(self.cfg.num_steps, self.cfg.num_draft_tokens - 1))

    def release_req(self, req_id: str) -> None:
        self._req_next_draft.pop(req_id, None)
        self._req_draft_seq_len.pop(req_id, None)

    def has_req(self, req_id: str) -> bool:
        return req_id in self._req_next_draft

    def on_prefill(
        self,
        req_id: str,
        prompt_ids: torch.Tensor,
        first_token: int,
        target_hidden: torch.Tensor,
        runner: Any,
        *,
        temperature: float = 0.0,
    ) -> None:
        """Prime companion draft KV cache over the prompt and seed `(d_1, h_d1)`."""
        t_len = int(prompt_ids.shape[0])
        first_tok_t = torch.tensor([first_token], dtype=torch.long, device=runner.device)
        shifted = torch.cat([prompt_ids[1:], first_tok_t], dim=0) if t_len > 1 else first_tok_t
        draft_logits, draft_hidden = runner.draft_extend(
            req_id=req_id,
            token_ids=shifted,
            hidden_states=target_hidden,
            start_pos=0,
            last_only=True,
        )
        d1_t = lightops.ops.sample_tokens(draft_logits[-1:], temperature=temperature).reshape(1)
        self._req_next_draft[req_id] = (d1_t.detach().clone(), draft_hidden[-1:].detach().clone())
        self._req_draft_seq_len[req_id] = t_len

    def propose(self, batch: Any, runner: Any, ctx: Any) -> DraftPacket:
        del ctx
        req_id = str(batch["req_id"])
        k_steps = int(batch.get("num_draft_steps", self.num_draft_steps))
        temperature = float(batch.get("temperature", 0.0))
        if req_id not in self._req_next_draft or k_steps <= 0:
            empty = torch.empty((1, 0), dtype=torch.long, device=runner.device)
            return DraftPacket(draft_token_ids=empty, extra={"req_id": req_id})

        d_tok_t, cur_h = self._req_next_draft[req_id]
        if not isinstance(d_tok_t, torch.Tensor):
            d_tok_t = torch.tensor([int(d_tok_t)], dtype=torch.long, device=runner.device)
        draft_tok_tensors: list[torch.Tensor] = [d_tok_t.reshape(1)]
        base_pos = self._req_draft_seq_len[req_id]

        # Run remaining (K - 1) autoregressive draft steps with zero host-device syncs
        for step in range(k_steps - 1):
            d_logits, cur_h = runner.draft_decode_step(
                req_id=req_id,
                token_id=d_tok_t,
                hidden_state=cur_h,
                pos=base_pos + step,
            )
            d_tok_t = lightops.ops.sample_tokens(d_logits[-1:], temperature=temperature).reshape(1)
            draft_tok_tensors.append(d_tok_t)

        draft_ids = torch.cat(draft_tok_tensors, dim=0).unsqueeze(0)
        return DraftPacket(
            draft_token_ids=draft_ids,
            extra={"req_id": req_id},
        )

    def verify(self, batch: Any, draft: DraftPacket, runner: Any, ctx: Any) -> torch.Tensor:
        del ctx
        req_id = str(batch["req_id"])
        anchor_tok = int(batch["last_token"])
        anchor_t = torch.tensor([anchor_tok], dtype=torch.long, device=runner.device)
        if draft.draft_token_ids.numel() > 0:
            verify_ids = torch.cat([anchor_t, draft.draft_token_ids.reshape(-1)], dim=0)
        else:
            verify_ids = anchor_t
        return runner.verify_step(verify_ids, req_id=req_id)

    def accept_and_commit(
        self,
        batch: Any,
        draft: DraftPacket,
        target_logits: torch.Tensor,
        state_managers: list[StateManager],
        ctx: Any,
    ) -> SpecStepResult:
        req_id = str(batch["req_id"])
        runner = batch["runner"]
        temperature = float(batch.get("temperature", 0.0))

        # 1. Verify draft tokens against target logits (exact greedy / rejection sampling)
        tokens_out, accept_lens, _ = lightops.ops.mtp_verify_accept(
            draft.draft_token_ids,
            target_logits.unsqueeze(0),
            temperature=temperature,
        )
        acc_len = int(accept_lens[0].item())
        accepted_t = tokens_out[0, :acc_len]
        accepted = [int(t) for t in accepted_t.tolist()]
        draft_tokens = (
            [int(t) for t in draft.draft_token_ids[0].tolist()]
            if draft.draft_token_ids.numel() > 0
            else []
        )

        # 2. Commit target StateManagers at `accept_lens` (KDA ReplaySSM + conv1d rollback)
        commit_batch = {"req_id": req_id, "req_ids": [req_id], "accept_len": acc_len}
        for sm in state_managers:
            commit_fn = getattr(sm, "commit_spec", None)
            if callable(commit_fn):
                commit_fn(commit_batch, accept_lens)
        runner._req_seq_len[req_id] = runner._req_seq_len.get(req_id, 0) + acc_len

        # 3. Extend draft KV cache using accepted tokens + true target hidden states for next round
        target_hidden = getattr(ctx, "last_hidden_states", None)
        if target_hidden is not None and runner.has_draft_model:
            prev_draft_len = self._req_draft_seq_len.get(req_id, 0)
            ext_hidden = target_hidden[:acc_len].detach()
            draft_logits, draft_hidden = runner.draft_extend(
                req_id=req_id,
                token_ids=accepted_t.to(dtype=torch.long),
                hidden_states=ext_hidden,
                start_pos=prev_draft_len,
                last_only=True,
            )
            d1_t = lightops.ops.sample_tokens(draft_logits[-1:], temperature=temperature).reshape(1)
            self._req_next_draft[req_id] = (
                d1_t.detach().clone(),
                draft_hidden[-1:].detach().clone(),
            )
            self._req_draft_seq_len[req_id] = prev_draft_len + acc_len

        return SpecStepResult(
            accepted_tokens=accepted,
            draft_tokens=draft_tokens,
            num_matched=max(0, acc_len - 1),
            accept_len=acc_len,
        )
