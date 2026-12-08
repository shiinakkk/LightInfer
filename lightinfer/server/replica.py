"""Single-step Replica Driver with TP lockstep broadcast & step-boundary hot-reload safepoint.

Guarantees:
- First token is produced from prefill; when `max_new_tokens == 1`, `decode_step` is executed 0 times.
- Real token-by-token streaming: each token is emitted immediately via `DeltaEvent` as computed.
- Cancellation takes effect at the next safe step boundary and immediately releases KV/KDA slots.
- Control-plane `AdminCommand` (hot-reload forward / kernel / recapture CUDA Graphs) executes
  atomically at step boundaries across all TP ranks without dropping active requests' KV/KDA states.
"""

from __future__ import annotations

import threading
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import lightops
import torch

from lightinfer.config import EngineConfig, FusionConfig
from lightinfer.runtime.model_runner import ModelRunner
from lightinfer.server.protocol import (
    AcceptedEvent,
    AdminCommand,
    AdminResult,
    CancelRequest,
    DeltaEvent,
    EndEvent,
    RejectedEvent,
    SamplingConfig,
    SessionEvent,
    SubmitRequest,
)


@dataclass
class _ActiveRequest:
    req: SubmitRequest
    emit: Callable[[SessionEvent], None]
    last_token: int
    prompt_tokens: int
    emitted_tokens: int = 0


def _sample_next_token(logits_row: torch.Tensor, sampling: SamplingConfig) -> int:
    row_2d = logits_row.unsqueeze(0) if logits_row.ndim == 1 else logits_row[-1:]
    tok = lightops.ops.sample_tokens(
        row_2d,
        temperature=sampling.temperature,
        top_k=sampling.top_k,
        top_p=sampling.top_p,
    )
    return int(tok.reshape(-1)[0].item())


def _execute_admin_on_runner(runner: ModelRunner, cmd: AdminCommand) -> AdminResult:
    """Execute a control-plane command synchronously on `runner` (all TP ranks call this in lockstep)."""
    action = cmd.action
    payload = cmd.payload or {}
    try:
        if action == "status":
            hot_k = {
                f"{op}[{backend}]": {
                    "generation": rec.generation,
                    "source": rec.source_path,
                    "force_select": rec.force_select,
                }
                for (op, backend), rec in runner.list_hot_kernels().items()
            }
            return AdminResult(
                cmd_id=cmd.cmd_id,
                ok=True,
                data={
                    "model_type": runner.spec.model_type,
                    "active_slot": runner.active_slot,
                    "loaded_slots": sorted(runner.slots.keys()),
                    "captured_cuda_graph_buckets": list(runner.cuda_graph.captured_batch_sizes()),
                    "hot_kernels": hot_k,
                    "tp_size": runner.tp_size,
                    "tp_rank": runner.tp_rank,
                    "device": str(runner.device),
                },
            )

        if action == "reload_forward":
            path = payload.get("path")
            slot = str(payload.get("slot", "hot"))
            activate = bool(payload.get("activate", True))
            recapture = bool(payload.get("recapture_graphs", True))
            if path:
                res = runner.reload_forward_from_file(
                    path, slot=slot, activate=activate, recapture_graphs=recapture
                )
            else:
                disable_fusions = payload.get("disable_fusions")
                if disable_fusions is not None:
                    new_fusion = replace(
                        runner.cfg.fusion,
                        disable_fusions=[str(x) for x in disable_fusions],
                    )
                    new_cfg = replace(runner.cfg, fusion=new_fusion)
                else:
                    new_cfg = runner.cfg
                res = runner.reload_forward_from_compiler(
                    new_cfg,
                    slot=slot,
                    activate=activate,
                    recapture_graphs=recapture,
                )
            if not res.ok:
                return AdminResult(cmd_id=cmd.cmd_id, ok=False, error=res.error)
            return AdminResult(
                cmd_id=cmd.cmd_id,
                ok=True,
                data={
                    "slot": res.slot,
                    "generation": res.generation,
                    "active_slot": runner.active_slot,
                    "recaptured_buckets": list(res.recaptured_buckets),
                },
            )

        if action == "use_slot":
            slot = str(payload["slot"])
            recapture = bool(payload.get("recapture_graphs", True))
            runner.use_slot(slot, recapture_graphs=recapture)
            return AdminResult(
                cmd_id=cmd.cmd_id,
                ok=True,
                data={
                    "active_slot": runner.active_slot,
                    "captured_cuda_graph_buckets": list(runner.cuda_graph.captured_batch_sizes()),
                },
            )

        if action == "reload_kernel":
            recapture = bool(payload.get("recapture_graphs", True))
            force_select = bool(payload.get("force_select", True))
            if payload.get("cu_paths") or payload.get("cu_path"):
                cu_src = payload.get("cu_paths") or payload.get("cu_path")
                res_k = runner.reload_kernel_from_cu(
                    cu_src,
                    op=str(payload["op"]),
                    fn_name=payload.get("fn_name"),
                    backend=str(payload.get("backend", "cuda")),
                    extra_cuda_cflags=payload.get("extra_cuda_cflags"),
                    extra_cflags=payload.get("extra_cflags"),
                    extra_include_paths=payload.get("extra_include_paths"),
                    force_select=force_select,
                    recapture_graphs=recapture,
                )
            elif payload.get("path"):
                res_k = runner.reload_kernel_from_file(
                    payload["path"],
                    op=payload.get("op"),
                    backend=payload.get("backend"),
                    fn_name=payload.get("fn_name"),
                    force_select=force_select,
                    recapture_graphs=recapture,
                )
            else:
                return AdminResult(
                    cmd_id=cmd.cmd_id,
                    ok=False,
                    error="reload_kernel requires 'path' (Python/Triton/TileLang) or 'cu_path'/'cu_paths'",
                )
            if not res_k.ok:
                return AdminResult(cmd_id=cmd.cmd_id, ok=False, error=res_k.error)
            return AdminResult(
                cmd_id=cmd.cmd_id,
                ok=True,
                data={
                    "reloaded": [
                        {
                            "op": r.op,
                            "backend": r.backend,
                            "generation": r.generation,
                            "source": r.source_path,
                        }
                        for r in res_k.records
                    ],
                    "recaptured_buckets": list(res_k.recaptured_buckets),
                },
            )

        if action == "restore_kernel":
            op = payload.get("op")
            backend = payload.get("backend")
            recapture = bool(payload.get("recapture_graphs", True))
            buckets = runner.restore_kernel(op, backend=backend, recapture_graphs=recapture)
            return AdminResult(
                cmd_id=cmd.cmd_id,
                ok=True,
                data={
                    "restored_op": op or "all",
                    "recaptured_buckets": list(buckets),
                },
            )

        if action == "recapture_graphs":
            buckets_raw = payload.get("batch_sizes")
            max_pages = int(payload.get("max_pages", runner._capture_max_pages))
            if buckets_raw is not None:
                buckets_tuple = tuple(int(b) for b in buckets_raw)
                runner.cuda_graph.clear()
                runner._decode_graph_buffers.clear()
                captured = runner.capture_decode_graphs(buckets_tuple, max_pages=max_pages)
            else:
                captured = list(runner.invalidate_and_recapture_graphs(recapture_graphs=True))
            return AdminResult(
                cmd_id=cmd.cmd_id,
                ok=True,
                data={"captured_cuda_graph_buckets": list(captured)},
            )

        return AdminResult(cmd_id=cmd.cmd_id, ok=False, error=f"Unknown admin action '{action}'")
    except Exception as exc:
        return AdminResult(cmd_id=cmd.cmd_id, ok=False, error=f"{type(exc).__name__}: {exc}")


_TP_CMD_DECODE = 1
_TP_CMD_CONTROL = 2


class ReplicaDriver:
    """Single-replica step driver owning one ModelRunner (rank 0 leader when TP > 1)."""

    def __init__(
        self,
        runner: ModelRunner,
        *,
        max_waiting_requests: int = 256,
        tp_ready: bool | None = None,
    ) -> None:
        self.runner = runner
        self.max_waiting_requests = max_waiting_requests
        self.replica_epoch = 1

        # Refuse serving if configured for TP > 1 without an active distributed TP group
        if tp_ready is None:
            self.tp_ready = (runner.tp_size <= 1) or (runner.ctx.tp_group is not None)
        else:
            self.tp_ready = tp_ready

        self._lock = threading.Lock()
        self._wakeup = threading.Condition(self._lock)
        self._waiting: deque[tuple[SubmitRequest, Callable[[SessionEvent], None]]] = deque()
        self._cancelled: set[str] = set()
        self._admin_queue: deque[tuple[AdminCommand, Callable[[AdminResult], None]]] = deque()
        self._active: _ActiveRequest | None = None
        self._shutdown = False

        # Pre-allocated 16-byte GPU tensor for zero-pickle decode TP broadcast
        self._tp_cmd_buf = torch.zeros((2,), dtype=torch.int64, device=runner.device)
        self._tp_cmd_host = torch.zeros(
            (2,),
            dtype=torch.int64,
            pin_memory=(runner.device.type == "cuda" and torch.cuda.is_available()),
        )

        # Observable counters for diagnostics & tests
        self.prefill_steps: int = 0
        self.decode_steps: int = 0
        self.spec_steps: int = 0
        self.spec_total_draft_tokens: int = 0
        self.spec_total_matched_tokens: int = 0
        self.completed_requests: int = 0
        self.aborted_requests: int = 0

    def _broadcast_tp_decode(self, token_id: int) -> torch.Tensor:
        """Zero-pickle fast-path TP broadcast for a single decode token; returns [1] int64 tensor."""
        self._tp_cmd_host[0] = _TP_CMD_DECODE
        self._tp_cmd_host[1] = token_id
        self._tp_cmd_buf.copy_(self._tp_cmd_host, non_blocking=(self.runner.device.type == "cuda"))
        if self.runner.tp_size > 1 and self.runner.ctx.tp_group is not None:
            import torch.distributed as dist

            dist.broadcast(self._tp_cmd_buf, src=0, group=self.runner.ctx.tp_group)
        return self._tp_cmd_buf[1:2]

    def _broadcast_tp_command(self, msg: dict[str, Any]) -> None:
        """Broadcast a non-hot-path control command (prefill / release / admin / shutdown) to TP peers."""
        if self.runner.tp_size <= 1 or self.runner.ctx.tp_group is None:
            return
        import torch.distributed as dist

        self._tp_cmd_host[0] = _TP_CMD_CONTROL
        self._tp_cmd_host[1] = 0
        self._tp_cmd_buf.copy_(self._tp_cmd_host, non_blocking=(self.runner.device.type == "cuda"))
        dist.broadcast(self._tp_cmd_buf, src=0, group=self.runner.ctx.tp_group)
        obj_list = [msg]
        dist.broadcast_object_list(obj_list, src=0, group=self.runner.ctx.tp_group)

    def submit(self, req: SubmitRequest, emit: Callable[[SessionEvent], None]) -> None:
        with self._wakeup:
            if not self.tp_ready:
                emit(
                    RejectedEvent(
                        req_id=req.req_id,
                        reason=(
                            f"Replica not ready: configured for TP={self.runner.tp_size} "
                            "without an active TP rank group"
                        ),
                        code=503,
                    )
                )
                return
            if len(self._waiting) >= self.max_waiting_requests:
                emit(
                    RejectedEvent(
                        req_id=req.req_id,
                        reason=f"Replica queue full (max_waiting_requests={self.max_waiting_requests})",
                        code=503,
                    )
                )
                return
            self._waiting.append((req, emit))
            self._wakeup.notify()

    def cancel(self, req_id: str, reason: str = "cancelled") -> None:
        del reason
        with self._wakeup:
            self._cancelled.add(req_id)
            self._wakeup.notify()

    def submit_admin(self, cmd: AdminCommand, on_done: Callable[[AdminResult], None]) -> None:
        with self._wakeup:
            self._admin_queue.append((cmd, on_done))
            self._wakeup.notify()

    def request_shutdown(self) -> None:
        with self._wakeup:
            self._shutdown = True
            self._wakeup.notify_all()

    def has_pending_work(self) -> bool:
        with self._lock:
            return bool(self._admin_queue or self._waiting or self._active is not None)

    def status_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "tp_ready": self.tp_ready,
                "active_req_id": self._active.req.req_id if self._active else None,
                "waiting_requests": len(self._waiting),
                "pending_admin_commands": len(self._admin_queue),
                "prefill_steps": self.prefill_steps,
                "decode_steps": self.decode_steps,
                "spec_steps": self.spec_steps,
                "spec_total_draft_tokens": self.spec_total_draft_tokens,
                "spec_total_matched_tokens": self.spec_total_matched_tokens,
                "completed_requests": self.completed_requests,
                "aborted_requests": self.aborted_requests,
            }

    def wait_for_work(self, timeout: float = 0.05) -> bool:
        with self._wakeup:
            if self._shutdown:
                return False
            if self._admin_queue or self._waiting or self._active is not None:
                return True
            self._wakeup.wait(timeout=timeout)
            return not self._shutdown

    def _release_active(self, active: _ActiveRequest, finish_reason: str, error: str | None = None) -> None:
        try:
            self._broadcast_tp_command({"op": "release", "req_id": active.req.req_id})
            self.runner.release_req(active.req.req_id)
        except Exception:
            pass
        if finish_reason == "abort":
            self.aborted_requests += 1
        elif finish_reason in ("stop", "length"):
            self.completed_requests += 1
        with self._lock:
            self._cancelled.discard(active.req.req_id)
        active.emit(
            EndEvent(
                req_id=active.req.req_id,
                finish_reason=finish_reason,
                prompt_tokens=active.prompt_tokens,
                completion_tokens=active.emitted_tokens,
                error=error,
            )
        )

    def step(self) -> bool:
        """Execute at most one atomic step (admin safepoint, prefill, or single decode token).

        Returns True if work was performed, False if idle.
        """
        # 1. Step-boundary Admin Safepoint (executes cleanly between inference steps)
        admin_item: tuple[AdminCommand, Callable[[AdminResult], None]] | None = None
        with self._lock:
            if self._admin_queue:
                admin_item = self._admin_queue.popleft()
        if admin_item is not None:
            cmd, on_done = admin_item
            self._broadcast_tp_command(
                {"op": "admin", "cmd_id": cmd.cmd_id, "action": cmd.action, "payload": cmd.payload}
            )
            res = _execute_admin_on_runner(self.runner, cmd)
            if cmd.action == "status" and res.ok:
                merged = dict(res.data)
                merged.update(self.status_snapshot())
                res = AdminResult(cmd_id=res.cmd_id, ok=True, data=merged)
            on_done(res)
            return True

        # 2. Check cancellation on currently active request
        active = self._active
        if active is not None:
            with self._lock:
                is_cancelled = active.req.req_id in self._cancelled
            if is_cancelled:
                self._active = None
                self._release_active(active, finish_reason="abort")
                return True

        # 3. Admit a waiting request and run its Prefill (emitting token 0)
        if active is None:
            item: tuple[SubmitRequest, Callable[[SessionEvent], None]] | None = None
            with self._lock:
                if self._waiting:
                    item = self._waiting.popleft()
            if item is None:
                return False

            req, emit = item
            with self._lock:
                pre_cancelled = req.req_id in self._cancelled
                self._cancelled.discard(req.req_id)
            if pre_cancelled:
                self.aborted_requests += 1
                emit(
                    EndEvent(
                        req_id=req.req_id,
                        finish_reason="abort",
                        prompt_tokens=len(req.prompt_token_ids),
                        completion_tokens=0,
                    )
                )
                return True

            if not req.prompt_token_ids:
                emit(RejectedEvent(req_id=req.req_id, reason="Empty prompt_token_ids", code=400))
                return True

            prompt_len = len(req.prompt_token_ids)
            emit(
                AcceptedEvent(
                    req_id=req.req_id,
                    replica_epoch=self.replica_epoch,
                    prompt_tokens=prompt_len,
                )
            )
            if req.sampling.max_new_tokens <= 0:
                self.completed_requests += 1
                emit(
                    EndEvent(
                        req_id=req.req_id,
                        finish_reason="length",
                        prompt_tokens=prompt_len,
                        completion_tokens=0,
                    )
                )
                return True

            try:
                self._broadcast_tp_command(
                    {"op": "prefill", "req_id": req.req_id, "prompt_ids": req.prompt_token_ids}
                )
                p_tensor = torch.tensor(req.prompt_token_ids, dtype=torch.long, device=self.runner.device)
                logits = self.runner.prefill(p_tensor, req_id=req.req_id)
                self.prefill_steps += 1
                first_tok = _sample_next_token(logits[-1], req.sampling)
            except Exception as exc:
                import traceback

                traceback.print_exc()
                try:
                    self._broadcast_tp_command({"op": "release", "req_id": req.req_id})
                    self.runner.release_req(req.req_id)
                except Exception:
                    pass
                emit(
                    EndEvent(
                        req_id=req.req_id,
                        finish_reason="error",
                        prompt_tokens=prompt_len,
                        completion_tokens=0,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )
                return True

            new_active = _ActiveRequest(
                req=req,
                emit=emit,
                last_token=first_tok,
                prompt_tokens=prompt_len,
                emitted_tokens=1,
            )
            emit(DeltaEvent(req_id=req.req_id, offset=0, token_ids=(first_tok,)))

            hit_eos = (not req.sampling.ignore_eos) and (first_tok in req.sampling.stop_token_ids)
            if hit_eos:
                self._release_active(new_active, finish_reason="stop")
            elif req.sampling.max_new_tokens <= 1:
                # Explicitly completes after prefill without executing decode_step!
                self._release_active(new_active, finish_reason="length")
            else:
                if self.runner.spec_decode_active:
                    self._broadcast_tp_command(
                        {
                            "op": "spec_prime",
                            "req_id": req.req_id,
                            "first_token": first_tok,
                            "temperature": req.sampling.temperature,
                        }
                    )
                    self.runner.prime_spec_after_prefill(
                        req.req_id, first_tok, temperature=req.sampling.temperature
                    )
                self._active = new_active
            return True

        # 4. Decode Step on the active request (Speculative MTP when active, else 1-token fast path)
        remaining = active.req.sampling.max_new_tokens - active.emitted_tokens
        use_spec = (
            self.runner.spec_decode_active
            and remaining > 1
            and self.runner.speculator is not None
            and getattr(self.runner.speculator, "has_req", lambda _: False)(active.req.req_id)
        )
        if use_spec:
            try:
                k_steps = min(getattr(self.runner.speculator, "num_draft_steps", 1), remaining - 1)
                self._broadcast_tp_command(
                    {
                        "op": "spec_step",
                        "req_id": active.req.req_id,
                        "last_token": active.last_token,
                        "temperature": active.req.sampling.temperature,
                        "num_draft_steps": k_steps,
                    }
                )
                spec_res = self.runner.spec_decode_step(
                    active.last_token,
                    req_id=active.req.req_id,
                    temperature=active.req.sampling.temperature,
                    num_draft_steps=k_steps,
                )
                self.decode_steps += 1
                self.spec_steps += 1
                self.spec_total_draft_tokens += len(spec_res.draft_tokens)
                self.spec_total_matched_tokens += spec_res.num_matched
            except Exception as exc:
                self._active = None
                self._release_active(active, finish_reason="error", error=f"{type(exc).__name__}: {exc}")
                return True

            emitted_chunk: list[int] = []
            hit_eos = False
            for tok in spec_res.accepted_tokens[:remaining]:
                emitted_chunk.append(tok)
                if (not active.req.sampling.ignore_eos) and (tok in active.req.sampling.stop_token_ids):
                    hit_eos = True
                    break

            offset = active.emitted_tokens
            active.last_token = emitted_chunk[-1]
            active.emitted_tokens += len(emitted_chunk)
            active.emit(DeltaEvent(req_id=active.req.req_id, offset=offset, token_ids=tuple(emitted_chunk)))

            if hit_eos:
                self._active = None
                self._release_active(active, finish_reason="stop")
            elif active.emitted_tokens >= active.req.sampling.max_new_tokens:
                self._active = None
                self._release_active(active, finish_reason="length")
            return True

        try:
            tok_t = self._broadcast_tp_decode(active.last_token)
            logits = self.runner.decode_step(tok_t, req_id=active.req.req_id)
            self.decode_steps += 1
            next_tok = _sample_next_token(logits[-1], active.req.sampling)
        except Exception as exc:
            self._active = None
            self._release_active(active, finish_reason="error", error=f"{type(exc).__name__}: {exc}")
            return True

        offset = active.emitted_tokens
        active.last_token = next_tok
        active.emitted_tokens += 1
        active.emit(DeltaEvent(req_id=active.req.req_id, offset=offset, token_ids=(next_tok,)))

        hit_eos = (not active.req.sampling.ignore_eos) and (
            next_tok in active.req.sampling.stop_token_ids
        )
        if hit_eos:
            self._active = None
            self._release_active(active, finish_reason="stop")
        elif active.emitted_tokens >= active.req.sampling.max_new_tokens:
            self._active = None
            self._release_active(active, finish_reason="length")
        return True

    def notify_shutdown_to_tp_peers(self) -> None:
        self._broadcast_tp_command({"op": "shutdown"})


def run_tp_follower_loop(runner: ModelRunner) -> None:
    """Lockstep execution loop for non-zero TP ranks (`tp_rank > 0`).

    Uses a 16-byte int64 tensor broadcast on the decode hot path (zero pickle overhead),
    falling back to `broadcast_object_list` only for rare control messages.
    """
    import torch.distributed as dist

    assert runner.ctx.tp_group is not None, "TP follower requires an initialized tp_group"
    cmd_buf = torch.zeros((2,), dtype=torch.int64, device=runner.device)
    active_req_id: str = "req0"

    while True:
        dist.broadcast(cmd_buf, src=0, group=runner.ctx.tp_group)
        cmd_code = int(cmd_buf[0].item())
        if cmd_code == _TP_CMD_DECODE:
            try:
                runner.decode_step(cmd_buf[1:2], req_id=active_req_id)
            except Exception as exc:
                print(f"[TP rank {runner.tp_rank}] decode_step error: {exc}", flush=True)
            continue

        obj_list: list[Any] = [None]
        dist.broadcast_object_list(obj_list, src=0, group=runner.ctx.tp_group)
        msg = obj_list[0]
        if not isinstance(msg, dict):
            continue
        op = msg.get("op")
        if op == "shutdown":
            break
        if op == "prefill":
            active_req_id = str(msg["req_id"])
            try:
                p_tensor = torch.tensor(msg["prompt_ids"], dtype=torch.long, device=runner.device)
                runner.prefill(p_tensor, req_id=active_req_id)
            except Exception as exc:
                print(f"[TP rank {runner.tp_rank}] prefill error: {exc}", flush=True)
        elif op == "spec_prime":
            try:
                runner.prime_spec_after_prefill(
                    str(msg["req_id"]),
                    int(msg["first_token"]),
                    temperature=float(msg.get("temperature", 0.0)),
                )
            except Exception as exc:
                print(f"[TP rank {runner.tp_rank}] spec_prime error: {exc}", flush=True)
        elif op == "spec_step":
            try:
                runner.spec_decode_step(
                    int(msg["last_token"]),
                    req_id=str(msg["req_id"]),
                    temperature=float(msg.get("temperature", 0.0)),
                    num_draft_steps=int(msg["num_draft_steps"]),
                )
            except Exception as exc:
                print(f"[TP rank {runner.tp_rank}] spec_step error: {exc}", flush=True)
        elif op == "release":
            try:
                runner.release_req(msg["req_id"])
            except Exception:
                pass
        elif op == "admin":
            cmd = AdminCommand(
                cmd_id=str(msg.get("cmd_id", uuid.uuid4().hex)),
                action=str(msg["action"]),
                payload=dict(msg.get("payload", {})),
            )
            _execute_admin_on_runner(runner, cmd)
