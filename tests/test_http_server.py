"""End-to-end tests for LightInfer SGLang/OpenAI HTTP Server, single-step ReplicaDriver,
SSE streaming parity, client-disconnect cancellation, and live Admin hot-reload."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest
import torch

from lightinfer.config import (
    CudaGraphConfig,
    EngineConfig,
    ModelConfig,
    ParallelConfig,
    SpecConfig,
)
from lightinfer.runtime.model_runner import ModelRunner
from lightinfer.server import (
    AcceptedEvent,
    AsyncHTTPServer,
    DeltaEvent,
    DummyTokenizer,
    EndEvent,
    EngineController,
    ReplicaDriver,
    SamplingConfig,
    SessionEvent,
    SubmitRequest,
)
from lightinfer.server.launch_server import _build_config_and_spec, build_parser


def _tiny_glm_runner(*, tp_size: int = 1) -> ModelRunner:
    cfg = EngineConfig(
        model=ModelConfig(
            model_type="glm5_next",
            num_hidden_layers=2,
            hidden_size=128,
            intermediate_size=256,
            moe_intermediate_size=128,
            num_attention_heads=4,
            q_lora_rank=128,
            kv_lora_rank=128,
            qk_nope_head_dim=32,
            v_head_dim=32,
            kda_head_dim=32,
            index_n_heads=4,
            index_head_dim=32,
            index_topk=16,
            n_routed_experts=4,
            num_experts_per_tok=2,
            num_dense_layers=1,
            dsa_layer_indices=(1,),
            vocab_size=256,
        ),
        parallel=ParallelConfig(tp_size=tp_size),
        cuda_graph=CudaGraphConfig(enable_decode_graph=False),
        spec=SpecConfig(enabled=False),
    )
    runner = ModelRunner(cfg, device="cpu", workspace_bytes=4 * 1024 * 1024)
    if tp_size == 1:
        runner.load_weights(dummy=True)
        runner.init_states(num_kda_slots=4, num_dsa_pages=16, kv_dtype=torch.bfloat16)
    return runner


def test_replica_single_step_max_new_tokens_1_zero_decode_and_cancel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LIGHTOPS_FORCE_BACKEND", "reference")
    runner = _tiny_glm_runner()
    driver = ReplicaDriver(runner)

    # 1. max_new_tokens=1 -> Delta comes before End, and decode_steps == 0
    events_1: list[SessionEvent] = []
    driver.submit(
        SubmitRequest(
            req_id="r1",
            prompt_token_ids=[5, 10, 15],
            sampling=SamplingConfig(temperature=0.0, max_new_tokens=1),
        ),
        events_1.append,
    )
    while driver.step():
        pass

    assert isinstance(events_1[0], AcceptedEvent)
    assert isinstance(events_1[1], DeltaEvent) and events_1[1].offset == 0
    assert isinstance(events_1[2], EndEvent) and events_1[2].finish_reason == "length"
    assert driver.prefill_steps == 1
    assert driver.decode_steps == 0
    assert runner._req_kda_slot == {} and runner._req_paged_pages == {}

    # 2. Multi-token output matches offline runner.generate() token-for-token
    expected = runner.generate([5, 10, 15], max_new_tokens=4, temperature=0.0, req_id="ref")
    events_4: list[SessionEvent] = []
    driver.submit(
        SubmitRequest(
            req_id="r2",
            prompt_token_ids=[5, 10, 15],
            sampling=SamplingConfig(temperature=0.0, max_new_tokens=4),
        ),
        events_4.append,
    )
    while driver.step():
        pass
    streamed_toks = [t for ev in events_4 if isinstance(ev, DeltaEvent) for t in ev.token_ids]
    assert streamed_toks == expected
    assert driver.decode_steps == 3
    assert runner._req_kda_slot == {} and runner._req_paged_pages == {}

    # 3. Cancel after first token -> frees slots cleanly, next request reuses slot without stale tokens
    events_c: list[SessionEvent] = []
    driver.submit(
        SubmitRequest(
            req_id="r_cancel",
            prompt_token_ids=[5, 10, 15],
            sampling=SamplingConfig(temperature=0.0, max_new_tokens=8),
        ),
        events_c.append,
    )
    assert driver.step()  # prefill emits token 0
    driver.cancel("r_cancel", reason="user_abort")
    while driver.step():
        pass
    assert isinstance(events_c[-1], EndEvent) and events_c[-1].finish_reason == "abort"
    assert events_c[-1].completion_tokens == 1
    assert runner._req_kda_slot == {} and runner._req_paged_pages == {}

    # Follow-up request after cancel produces exact expected tokens
    events_after: list[SessionEvent] = []
    driver.submit(
        SubmitRequest(
            req_id="r_after",
            prompt_token_ids=[5, 10, 15],
            sampling=SamplingConfig(temperature=0.0, max_new_tokens=4),
        ),
        events_after.append,
    )
    while driver.step():
        pass
    after_toks = [t for ev in events_after if isinstance(ev, DeltaEvent) for t in ev.token_ids]
    assert after_toks == expected


def test_http_server_rejects_when_tp_ranks_not_ready() -> None:
    async def _run() -> None:
        cfg = EngineConfig(
            parallel=ParallelConfig(tp_size=4),
            cuda_graph=CudaGraphConfig(enable_decode_graph=False),
            spec=SpecConfig(enabled=False),
        )
        runner = ModelRunner(cfg, device="cpu", workspace_bytes=1024 * 1024)
        driver = ReplicaDriver(runner)  # tp_group is None -> tp_ready == False
        assert not driver.tp_ready
        controller = EngineController(driver, DummyTokenizer(vocab_size=256))
        server = AsyncHTTPServer(controller, host="127.0.0.1", port=0)
        await server.start()
        base = f"http://127.0.0.1:{server.bound_port}"
        try:
            async with httpx.AsyncClient(base_url=base, timeout=10.0, trust_env=False) as client:
                h = await client.get("/health")
                assert h.status_code == 503
                g = await client.post("/generate", json={"text": "hello", "sampling_params": {"max_new_tokens": 2}})
                assert g.status_code == 503
        finally:
            await server.stop()

    asyncio.run(_run())


def test_http_server_sglang_and_openai_streaming_parity_disconnect_and_hot_reload(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("LIGHTOPS_FORCE_BACKEND", "reference")

    async def _run() -> None:
        runner = _tiny_glm_runner()
        weights_id = id(runner.weights)
        driver = ReplicaDriver(runner)
        tok = DummyTokenizer(vocab_size=256)
        controller = EngineController(driver, tok, served_model_name="glm-5.3-flash-tiny")
        server = AsyncHTTPServer(
            controller,
            host="127.0.0.1",
            port=0,
            model_path="/models/glm53_tiny",
        )
        await server.start()
        base = f"http://127.0.0.1:{server.bound_port}"

        try:
            async with httpx.AsyncClient(base_url=base, timeout=20.0, trust_env=False) as client:
                # 1. Health & SGLang / OpenAI introspection endpoints
                assert (await client.get("/health")).status_code == 200
                hg = await client.get("/health_generate")
                assert hg.status_code == 200 and hg.json()["status"] == "ok"

                minfo = (await client.get("/get_model_info")).json()
                assert minfo["served_model_name"] == "glm-5.3-flash-tiny"
                assert minfo["is_generation"] is True

                sinfo = (await client.get("/get_server_info")).json()
                assert sinfo["active_slot"] == "default"
                assert sinfo["tp_size"] == 1

                models = (await client.get("/v1/models")).json()
                assert models["object"] == "list"
                assert models["data"][0]["id"] == "glm-5.3-flash-tiny"

                # 2. SGLang /generate: non-streaming vs streaming SSE parity
                gen_req = {
                    "text": "hello light",
                    "sampling_params": {"temperature": 0.0, "max_new_tokens": 4, "ignore_eos": True},
                }
                r_non = await client.post("/generate", json={**gen_req, "stream": False})
                assert r_non.status_code == 200
                non_json = r_non.json()
                assert non_json["meta_info"]["completion_tokens"] == 4

                stream_ids: list[int] = []
                last_text = ""
                saw_done = False
                async with client.stream("POST", "/generate", json={**gen_req, "stream": True}) as resp:
                    assert resp.status_code == 200
                    async for line in resp.aiter_lines():
                        if not line.startswith("data: "):
                            continue
                        payload = line[6:]
                        if payload == "[DONE]":
                            saw_done = True
                            break
                        obj = json.loads(payload)
                        stream_ids.extend(obj["output_ids"])
                        last_text = obj["text"]
                assert saw_done
                assert stream_ids == non_json["output_ids"]
                assert last_text == non_json["text"]

                # 3. OpenAI /v1/completions: non-streaming vs streaming SSE parity
                cmpl_req = {
                    "model": "glm-5.3-flash-tiny",
                    "prompt": "hello light",
                    "max_tokens": 4,
                    "temperature": 0.0,
                    "ignore_eos": True,
                }
                c_non = (await client.post("/v1/completions", json={**cmpl_req, "stream": False})).json()
                c_parts: list[str] = []
                async with client.stream("POST", "/v1/completions", json={**cmpl_req, "stream": True}) as resp:
                    assert resp.status_code == 200
                    async for line in resp.aiter_lines():
                        if not line.startswith("data: "):
                            continue
                        payload = line[6:]
                        if payload == "[DONE]":
                            break
                        obj = json.loads(payload)
                        c_parts.append(obj["choices"][0]["text"])
                assert "".join(c_parts) == c_non["choices"][0]["text"]

                # 4. OpenAI /v1/chat/completions: non-streaming vs streaming SSE parity
                chat_req = {
                    "model": "glm-5.3-flash-tiny",
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 3,
                    "temperature": 0.0,
                    "ignore_eos": True,
                }
                ch_non = (await client.post("/v1/chat/completions", json={**chat_req, "stream": False})).json()
                ch_parts: list[str] = []
                saw_role = False
                async with client.stream("POST", "/v1/chat/completions", json={**chat_req, "stream": True}) as resp:
                    assert resp.status_code == 200
                    async for line in resp.aiter_lines():
                        if not line.startswith("data: "):
                            continue
                        payload = line[6:]
                        if payload == "[DONE]":
                            break
                        obj = json.loads(payload)
                        delta = obj["choices"][0]["delta"]
                        if delta.get("role") == "assistant":
                            saw_role = True
                        if delta.get("content"):
                            ch_parts.append(delta["content"])
                assert saw_role
                assert "".join(ch_parts) == ch_non["choices"][0]["message"]["content"]

                # 5. Client disconnect aborts in-flight stream & leaks zero KDA/KV slots
                async with client.stream(
                    "POST",
                    "/v1/completions",
                    json={
                        "model": "glm-5.3-flash-tiny",
                        "prompt": "disconnect test",
                        "max_tokens": 32,
                        "temperature": 0.0,
                        "ignore_eos": True,
                        "stream": True,
                    },
                ) as resp:
                    assert resp.status_code == 200
                    async for line in resp.aiter_lines():
                        if line.startswith("data: "):
                            break
                # Wait briefly for replica step safepoint to observe cancellation and release slots
                for _ in range(40):
                    if not runner._req_kda_slot and not runner._req_paged_pages:
                        break
                    await asyncio.sleep(0.05)
                assert runner._req_kda_slot == {}
                assert runner._req_paged_pages == {}

                # 6. Live zero-restart Admin hot-reload forward & kernel over HTTP
                rf = await client.post(
                    "/admin/reload_forward",
                    json={"slot": "no_dual", "disable_fusions": ["dual_stream_branches"], "recapture_graphs": False},
                )
                assert rf.status_code == 200 and rf.json()["ok"] is True
                assert id(runner.weights) == weights_id
                st = (await client.get("/admin/status")).json()
                assert st["active_slot"] == "no_dual"

                # Output after hot-reloading forward matches baseline tokens
                r_after_rf = (await client.post("/generate", json={**gen_req, "stream": False})).json()
                assert r_after_rf["output_ids"] == non_json["output_ids"]

                # Hot-reload a kernel over HTTP, inspect status, then restore
                kfile = tmp_path / "live_rms.py"
                kfile.write_text(
                    """
import torch
def rms_norm(x, weight, eps=1e-6, out=None):
    xf = x.float()
    res = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * weight.float()).to(x.dtype)
    if out is not None:
        out.copy_(res)
        return out
    return res
""",
                    encoding="utf-8",
                )
                rk = await client.post(
                    "/admin/reload_kernel",
                    json={"path": str(kfile), "op": "rms_norm", "recapture_graphs": False},
                )
                assert rk.status_code == 200 and rk.json()["ok"] is True
                st_k = (await client.get("/admin/status")).json()
                assert "rms_norm[reference]" in st_k["hot_kernels"]

                rst = await client.post(
                    "/admin/restore_kernel", json={"op": "rms_norm", "recapture_graphs": False}
                )
                assert rst.status_code == 200 and rst.json()["ok"] is True
                st_clean = (await client.get("/admin/status")).json()
                assert st_clean["hot_kernels"] == {}
        finally:
            runner.restore_kernel()
            await server.stop()

    asyncio.run(_run())


def test_launch_server_cli_parser_and_config_builder() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "--dummy-weights",
            "--tiny",
            "--tp",
            "1",
            "--host",
            "127.0.0.1",
            "--port",
            "30001",
            "--disable-fusion",
            "dual_stream_branches",
        ]
    )
    cfg, spec = _build_config_and_spec(args)
    assert cfg.parallel.tp_size == 1
    assert cfg.fusion.disable_fusions == ["dual_stream_branches"]
    assert spec.model_type == "glm5_next"
    assert spec.num_layers == 2


def test_multi_eos_config_and_ignore_eos(tmp_path: Path) -> None:
    from lightinfer.server.tokenizer import HFTokenizerWrapper, _read_config_eos_ids

    (tmp_path / "config.json").write_text(
        json.dumps({"eos_token_id": [154820, 154827, 154829]}), encoding="utf-8"
    )
    assert _read_config_eos_ids(tmp_path) == (154820, 154827, 154829)

    class _FakeHFTok:
        eos_token_id = 154820
        vocab_size = 154880

        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            return [1, 2]

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return ""

    tok = HFTokenizerWrapper(_FakeHFTok(), extra_eos_token_ids=_read_config_eos_ids(tmp_path))
    assert tok.eos_token_id == 154820
    assert tok.eos_token_ids == (154820, 154827, 154829)

    runner = _tiny_glm_runner()
    ctrl = EngineController(ReplicaDriver(runner), tok)
    norm_default = ctrl._normalize_sampling(SamplingConfig(temperature=0.0, max_new_tokens=16))
    assert norm_default.stop_token_ids == (154820, 154827, 154829)

    norm_ignored = ctrl._normalize_sampling(
        SamplingConfig(temperature=0.0, max_new_tokens=16, ignore_eos=True)
    )
    assert norm_ignored.stop_token_ids == ()
