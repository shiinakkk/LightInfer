"""SGLang- & OpenAI-compatible HTTP/SSE Frontend for LightInfer.

Provides:
- OpenAI APIs: `/v1/models`, `/v1/completions`, `/v1/chat/completions` (streaming SSE & JSON)
- SGLang native APIs: `/generate`, `/health`, `/health_generate`, `/get_model_info`, `/get_server_info`
- LightInfer DevX Admin APIs (zero-restart step-boundary safepoint):
  `/admin/status`, `/admin/reload_forward`, `/admin/use_slot`,
  `/admin/reload_kernel`, `/admin/restore_kernel`, `/admin/recapture_graphs`

Runs on FastAPI + Uvicorn when installed (`pip install "lightinfer[server]"`), and includes
a zero-dependency `asyncio` HTTP/1.1 + chunked SSE server (`AsyncHTTPServer`) sharing 100% of
the route logic so smoke serving and tests work in any Python environment.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from lightinfer.server.engine_controller import EngineController
from lightinfer.server.protocol import SamplingConfig


def _parse_stop(raw_stop: Any) -> tuple[str, ...]:
    if raw_stop is None:
        return ()
    if isinstance(raw_stop, str):
        return (raw_stop,) if raw_stop else ()
    if isinstance(raw_stop, list):
        return tuple(str(s) for s in raw_stop if s)
    return ()


def _parse_stop_token_ids(raw: Any) -> tuple[int, ...]:
    if raw is None:
        return ()
    if isinstance(raw, int):
        return (raw,)
    if isinstance(raw, list):
        return tuple(int(x) for x in raw)
    return ()


@dataclass(frozen=True)
class HTTPResult:
    status: int
    body: dict[str, Any] | None = None
    sse_stream: AsyncIterator[str] | None = None


class HTTPService:
    """Framework-agnostic router & handlers shared by FastAPI and stdlib AsyncHTTPServer."""

    def __init__(
        self,
        controller: EngineController,
        *,
        model_path: str | None = None,
        tokenizer_path: str | None = None,
    ) -> None:
        self.controller = controller
        self.model_path = model_path or "<dummy>"
        self.tokenizer_path = tokenizer_path or self.model_path

    async def dispatch(self, method: str, path: str, body: dict[str, Any] | None) -> HTTPResult:
        clean_path = path.split("?", 1)[0].rstrip("/") or "/"
        m = method.upper()
        payload = body or {}

        if m == "GET":
            if clean_path == "/health":
                return await self.handle_health()
            if clean_path == "/health_generate":
                return await self.handle_health_generate()
            if clean_path == "/get_model_info":
                return await self.handle_get_model_info()
            if clean_path == "/get_server_info":
                return await self.handle_get_server_info()
            if clean_path == "/v1/models":
                return await self.handle_v1_models()
            if clean_path == "/admin/status":
                return await self.handle_admin("status", {})
            return HTTPResult(status=404, body={"error": f"Not found: {clean_path}"})

        if m == "POST":
            if clean_path == "/generate":
                return await self.handle_generate(payload)
            if clean_path == "/v1/completions":
                return await self.handle_v1_completions(payload)
            if clean_path == "/v1/chat/completions":
                return await self.handle_v1_chat_completions(payload)
            if clean_path == "/admin/reload_forward":
                return await self.handle_admin("reload_forward", payload)
            if clean_path == "/admin/use_slot":
                return await self.handle_admin("use_slot", payload)
            if clean_path == "/admin/reload_kernel":
                return await self.handle_admin("reload_kernel", payload)
            if clean_path == "/admin/restore_kernel":
                return await self.handle_admin("restore_kernel", payload)
            if clean_path == "/admin/recapture_graphs":
                return await self.handle_admin("recapture_graphs", payload)
            return HTTPResult(status=404, body={"error": f"Not found: {clean_path}"})

        return HTTPResult(status=405, body={"error": f"Method not allowed: {m}"})

    # ------------------------------------------------------------------
    # Health & Introspection (SGLang-compatible)
    # ------------------------------------------------------------------

    async def handle_health(self) -> HTTPResult:
        if not self.controller.driver.tp_ready:
            return HTTPResult(
                status=503,
                body={"status": "not_ready", "reason": "TP rank group not ready"},
            )
        return HTTPResult(status=200, body={"status": "ok"})

    async def handle_health_generate(self) -> HTTPResult:
        if not self.controller.driver.tp_ready:
            return HTTPResult(status=503, body={"status": "not_ready"})
        try:
            prompt_ids = self.controller.tokenizer.encode("hi", add_special_tokens=True)
            out = await self.controller.generate_complete(
                prompt_ids,
                SamplingConfig(temperature=0.0, max_new_tokens=1),
            )
            if out.error:
                return HTTPResult(status=500, body={"status": "error", "error": out.error})
            return HTTPResult(
                status=200,
                body={"status": "ok", "completion_tokens": out.completion_tokens},
            )
        except Exception as exc:
            return HTTPResult(status=500, body={"status": "error", "error": str(exc)})

    async def handle_get_model_info(self) -> HTTPResult:
        runner = self.controller.driver.runner
        return HTTPResult(
            status=200,
            body={
                "model_path": self.model_path,
                "tokenizer_path": self.tokenizer_path,
                "served_model_name": self.controller.served_model_name,
                "model_type": runner.spec.model_type,
                "vocab_size": runner.spec.vocab_size,
                "is_generation": True,
            },
        )

    async def handle_get_server_info(self) -> HTTPResult:
        res = await self.controller.execute_admin("status")
        info = dict(res.data)
        info["served_model_name"] = self.controller.served_model_name
        info["model_path"] = self.model_path
        info["uptime_s"] = round(self.controller.uptime_s, 3)
        return HTTPResult(status=200, body=info)

    async def handle_v1_models(self) -> HTTPResult:
        return HTTPResult(
            status=200,
            body={
                "object": "list",
                "data": [
                    {
                        "id": self.controller.served_model_name,
                        "object": "model",
                        "created": int(self.controller._start_time),
                        "owned_by": "lightinfer",
                        "root": self.model_path,
                    }
                ],
            },
        )

    # ------------------------------------------------------------------
    # SGLang Native /generate
    # ------------------------------------------------------------------

    async def handle_generate(self, body: dict[str, Any]) -> HTTPResult:
        if not self.controller.driver.tp_ready:
            return HTTPResult(status=503, body={"error": "Replica TP group not ready"})

        if "input_ids" in body and body["input_ids"] is not None:
            prompt_ids = [int(i) for i in body["input_ids"]]
        elif "text" in body and body["text"] is not None:
            prompt_ids = self.controller.tokenizer.encode(str(body["text"]), add_special_tokens=True)
        else:
            return HTTPResult(status=400, body={"error": "Either 'text' or 'input_ids' is required"})

        sp = dict(body.get("sampling_params") or {})
        sampling = SamplingConfig(
            temperature=float(sp.get("temperature", 0.0)),
            top_p=float(sp.get("top_p", 1.0)),
            top_k=int(sp.get("top_k", -1)),
            max_new_tokens=int(sp.get("max_new_tokens", 256)),
            stop_token_ids=_parse_stop_token_ids(sp.get("stop_token_ids")),
            stop_strings=_parse_stop(sp.get("stop")),
            ignore_eos=bool(sp.get("ignore_eos", False)),
        )
        stream = bool(body.get("stream", False))
        rid = str(body.get("rid") or f"gen-{uuid.uuid4().hex[:12]}")

        if stream:
            async def _gen_sse() -> AsyncIterator[str]:
                t0 = time.perf_counter()
                accum = []
                async for chunk in self.controller.stream_generate(prompt_ids, sampling, req_id=rid):
                    if chunk.text_delta:
                        accum.append(chunk.text_delta)
                    payload = {
                        "text": "".join(accum),
                        "output_ids": list(chunk.token_ids),
                        "meta_info": {
                            "id": chunk.req_id,
                            "finish_reason": {"type": chunk.finish_reason} if chunk.finished else None,
                            "prompt_tokens": chunk.prompt_tokens,
                            "completion_tokens": chunk.completion_tokens,
                            "e2e_latency": round(time.perf_counter() - t0, 6),
                        },
                    }
                    yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"

            return HTTPResult(status=200, sse_stream=_gen_sse())

        try:
            out = await self.controller.generate_complete(prompt_ids, sampling, req_id=rid)
        except Exception as exc:
            return HTTPResult(status=503, body={"error": str(exc)})
        if out.error:
            return HTTPResult(status=500, body={"error": out.error})
        return HTTPResult(
            status=200,
            body={
                "text": out.text,
                "output_ids": list(out.token_ids),
                "meta_info": {
                    "id": out.req_id,
                    "finish_reason": {"type": out.finish_reason},
                    "prompt_tokens": out.prompt_tokens,
                    "completion_tokens": out.completion_tokens,
                    "e2e_latency": round(out.elapsed_s, 6),
                },
            },
        )

    # ------------------------------------------------------------------
    # OpenAI /v1/completions
    # ------------------------------------------------------------------

    async def handle_v1_completions(self, body: dict[str, Any]) -> HTTPResult:
        if not self.controller.driver.tp_ready:
            return HTTPResult(status=503, body={"error": {"message": "Replica TP group not ready"}})

        prompt = body.get("prompt")
        if prompt is None:
            return HTTPResult(status=400, body={"error": {"message": "'prompt' is required"}})
        if isinstance(prompt, list) and prompt and isinstance(prompt[0], int):
            prompt_ids = [int(i) for i in prompt]
        elif isinstance(prompt, list):
            prompt_ids = self.controller.tokenizer.encode(str(prompt[0]), add_special_tokens=True)
        else:
            prompt_ids = self.controller.tokenizer.encode(str(prompt), add_special_tokens=True)

        sampling = SamplingConfig(
            temperature=float(body.get("temperature", 0.0)),
            top_p=float(body.get("top_p", 1.0)),
            top_k=int(body.get("top_k", -1)),
            max_new_tokens=int(body.get("max_tokens", 256)),
            stop_token_ids=_parse_stop_token_ids(body.get("stop_token_ids")),
            stop_strings=_parse_stop(body.get("stop")),
            ignore_eos=bool(body.get("ignore_eos", False)),
        )
        stream = bool(body.get("stream", False))
        model_name = str(body.get("model") or self.controller.served_model_name)
        cmpl_id = f"cmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())

        if stream:
            async def _cmpl_sse() -> AsyncIterator[str]:
                async for chunk in self.controller.stream_generate(prompt_ids, sampling, req_id=cmpl_id):
                    if chunk.text_delta or chunk.finished:
                        data = {
                            "id": cmpl_id,
                            "object": "text_completion",
                            "created": created,
                            "model": model_name,
                            "choices": [
                                {
                                    "index": 0,
                                    "text": chunk.text_delta,
                                    "logprobs": None,
                                    "finish_reason": chunk.finish_reason if chunk.finished else None,
                                }
                            ],
                        }
                        yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"

            return HTTPResult(status=200, sse_stream=_cmpl_sse())

        try:
            out = await self.controller.generate_complete(prompt_ids, sampling, req_id=cmpl_id)
        except Exception as exc:
            return HTTPResult(status=503, body={"error": {"message": str(exc)}})
        if out.error:
            return HTTPResult(status=500, body={"error": {"message": out.error}})
        return HTTPResult(
            status=200,
            body={
                "id": cmpl_id,
                "object": "text_completion",
                "created": created,
                "model": model_name,
                "choices": [
                    {
                        "index": 0,
                        "text": out.text,
                        "logprobs": None,
                        "finish_reason": out.finish_reason,
                    }
                ],
                "usage": {
                    "prompt_tokens": out.prompt_tokens,
                    "completion_tokens": out.completion_tokens,
                    "total_tokens": out.prompt_tokens + out.completion_tokens,
                },
            },
        )

    # ------------------------------------------------------------------
    # OpenAI /v1/chat/completions
    # ------------------------------------------------------------------

    async def handle_v1_chat_completions(self, body: dict[str, Any]) -> HTTPResult:
        if not self.controller.driver.tp_ready:
            return HTTPResult(status=503, body={"error": {"message": "Replica TP group not ready"}})

        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            return HTTPResult(
                status=400, body={"error": {"message": "'messages' must be a non-empty list"}}
            )

        prompt_ids = self.controller.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True
        )
        max_tokens = body.get("max_completion_tokens", body.get("max_tokens", 256))
        sampling = SamplingConfig(
            temperature=float(body.get("temperature", 0.0)),
            top_p=float(body.get("top_p", 1.0)),
            top_k=int(body.get("top_k", -1)),
            max_new_tokens=int(max_tokens if max_tokens is not None else 256),
            stop_token_ids=_parse_stop_token_ids(body.get("stop_token_ids")),
            stop_strings=_parse_stop(body.get("stop")),
            ignore_eos=bool(body.get("ignore_eos", False)),
        )
        stream = bool(body.get("stream", False))
        model_name = str(body.get("model") or self.controller.served_model_name)
        chat_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())

        if stream:
            async def _chat_sse() -> AsyncIterator[str]:
                first_chunk = {
                    "id": chat_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [
                        {"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}
                    ],
                }
                yield f"data: {json.dumps(first_chunk, ensure_ascii=False)}\n\n"

                async for chunk in self.controller.stream_generate(prompt_ids, sampling, req_id=chat_id):
                    if chunk.text_delta:
                        delta_obj = {
                            "id": chat_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"content": chunk.text_delta},
                                    "finish_reason": None,
                                }
                            ],
                        }
                        yield f"data: {json.dumps(delta_obj, ensure_ascii=False)}\n\n"
                    if chunk.finished:
                        end_obj = {
                            "id": chat_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [
                                {"index": 0, "delta": {}, "finish_reason": chunk.finish_reason}
                            ],
                            "usage": {
                                "prompt_tokens": chunk.prompt_tokens,
                                "completion_tokens": chunk.completion_tokens,
                                "total_tokens": chunk.prompt_tokens + chunk.completion_tokens,
                            },
                        }
                        yield f"data: {json.dumps(end_obj, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"

            return HTTPResult(status=200, sse_stream=_chat_sse())

        try:
            out = await self.controller.generate_complete(prompt_ids, sampling, req_id=chat_id)
        except Exception as exc:
            return HTTPResult(status=503, body={"error": {"message": str(exc)}})
        if out.error:
            return HTTPResult(status=500, body={"error": {"message": out.error}})
        return HTTPResult(
            status=200,
            body={
                "id": chat_id,
                "object": "chat.completion",
                "created": created,
                "model": model_name,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": out.text},
                        "finish_reason": out.finish_reason,
                    }
                ],
                "usage": {
                    "prompt_tokens": out.prompt_tokens,
                    "completion_tokens": out.completion_tokens,
                    "total_tokens": out.prompt_tokens + out.completion_tokens,
                },
            },
        )

    # ------------------------------------------------------------------
    # LightInfer DevX Control-Plane (Step-Boundary Safepoint)
    # ------------------------------------------------------------------

    async def handle_admin(self, action: str, payload: dict[str, Any]) -> HTTPResult:
        res = await self.controller.execute_admin(action, payload)
        if not res.ok:
            return HTTPResult(status=400, body={"ok": False, "error": res.error})
        return HTTPResult(status=200, body={"ok": True, **res.data})


# ----------------------------------------------------------------------
# Transport 1: FastAPI + Uvicorn (used automatically when installed)
# ----------------------------------------------------------------------


def create_fastapi_app(
    controller: EngineController,
    *,
    model_path: str | None = None,
    tokenizer_path: str | None = None,
) -> Any:
    """Create a FastAPI application backed by `HTTPService` (requires `fastapi`)."""
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse, StreamingResponse

    service = HTTPService(controller, model_path=model_path, tokenizer_path=tokenizer_path)
    app = FastAPI(title="LightInfer Server", version="0.1.0")

    @app.on_event("startup")
    async def _on_startup() -> None:
        controller.start()

    @app.on_event("shutdown")
    async def _on_shutdown() -> None:
        controller.stop()

    async def _handle(request):  # type: ignore[no-untyped-def]
        body: dict[str, Any] | None = None
        if request.method in ("POST", "PUT", "PATCH"):
            raw = await request.body()
            if raw:
                try:
                    body = json.loads(raw.decode("utf-8"))
                except json.JSONDecodeError as exc:
                    return JSONResponse(status_code=400, content={"error": f"Invalid JSON: {exc}"})

        res = await service.dispatch(request.method, request.url.path, body)
        if res.sse_stream is not None:
            stream_iter = res.sse_stream

            async def _disconnect_aware_stream() -> AsyncIterator[bytes]:
                try:
                    async for item in stream_iter:
                        if await request.is_disconnected():
                            break
                        yield item.encode("utf-8")
                finally:
                    await stream_iter.aclose()

            return StreamingResponse(
                _disconnect_aware_stream(),
                status_code=res.status,
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        return JSONResponse(status_code=res.status, content=res.body or {})

    # Resolve real fastapi.Request class directly (bypassing PEP 563 stringified local annotations)
    _handle.__annotations__ = {"request": Request}

    for route_path, methods in (
        ("/health", ["GET"]),
        ("/health_generate", ["GET"]),
        ("/get_model_info", ["GET"]),
        ("/get_server_info", ["GET"]),
        ("/v1/models", ["GET"]),
        ("/generate", ["POST"]),
        ("/v1/completions", ["POST"]),
        ("/v1/chat/completions", ["POST"]),
        ("/admin/status", ["GET"]),
        ("/admin/reload_forward", ["POST"]),
        ("/admin/use_slot", ["POST"]),
        ("/admin/reload_kernel", ["POST"]),
        ("/admin/restore_kernel", ["POST"]),
        ("/admin/recapture_graphs", ["POST"]),
    ):
        app.add_api_route(route_path, _handle, methods=methods)

    return app


# ----------------------------------------------------------------------
# Transport 2: Built-in Zero-Dependency AsyncIO HTTP/1.1 + SSE Server
# ----------------------------------------------------------------------

_STATUS_PHRASES = {
    200: "OK",
    400: "Bad Request",
    404: "Not Found",
    405: "Method Not Allowed",
    500: "Internal Server Error",
    503: "Service Unavailable",
}


class AsyncHTTPServer:
    """Minimal stdlib asyncio HTTP/1.1 + chunked SSE server sharing 100% of HTTPService."""

    def __init__(
        self,
        controller: EngineController,
        *,
        host: str = "127.0.0.1",
        port: int = 30000,
        model_path: str | None = None,
        tokenizer_path: str | None = None,
    ) -> None:
        self.controller = controller
        self.host = host
        self.port = port
        self.service = HTTPService(controller, model_path=model_path, tokenizer_path=tokenizer_path)
        self._server: asyncio.AbstractServer | None = None

    @property
    def bound_port(self) -> int:
        if self._server is not None and self._server.sockets:
            return int(self._server.sockets[0].getsockname()[1])
        return self.port

    async def start(self) -> None:
        self.controller.start()
        self._server = await asyncio.start_server(self._handle_client, self.host, self.port)

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        self.controller.stop()

    async def serve_forever(self) -> None:
        await self.start()
        assert self._server is not None
        try:
            async with self._server:
                await self._server.serve_forever()
        finally:
            self.controller.stop()

    async def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            req_line_raw = await asyncio.wait_for(reader.readline(), timeout=30.0)
            if not req_line_raw:
                return
            parts = req_line_raw.decode("latin-1").strip().split(" ")
            if len(parts) < 2:
                return
            method, path = parts[0], parts[1]

            headers: dict[str, str] = {}
            while True:
                line = await asyncio.wait_for(reader.readline(), timeout=30.0)
                if not line or line in (b"\r\n", b"\n"):
                    break
                decoded = line.decode("latin-1").strip()
                if ":" in decoded:
                    k, v = decoded.split(":", 1)
                    headers[k.strip().lower()] = v.strip()

            content_length = int(headers.get("content-length", "0") or "0")
            body_dict: dict[str, Any] | None = None
            if content_length > 0:
                raw_body = await asyncio.wait_for(reader.readexactly(content_length), timeout=60.0)
                try:
                    body_dict = json.loads(raw_body.decode("utf-8"))
                except json.JSONDecodeError as exc:
                    await self._write_json(writer, 400, {"error": f"Invalid JSON: {exc}"})
                    return

            res = await self.service.dispatch(method, path, body_dict)
            if res.sse_stream is not None:
                await self._write_sse(writer, res.status, res.sse_stream)
            else:
                await self._write_json(writer, res.status, res.body or {})
        except (ConnectionResetError, BrokenPipeError, asyncio.IncompleteReadError, asyncio.TimeoutError):
            pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    async def _write_json(
        self, writer: asyncio.StreamWriter, status: int, payload: dict[str, Any]
    ) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        phrase = _STATUS_PHRASES.get(status, "OK")
        header = (
            f"HTTP/1.1 {status} {phrase}\r\n"
            f"Content-Type: application/json; charset=utf-8\r\n"
            f"Content-Length: {len(raw)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("latin-1")
        writer.write(header + raw)
        await writer.drain()

    async def _write_sse(
        self, writer: asyncio.StreamWriter, status: int, stream_iter: AsyncIterator[str]
    ) -> None:
        phrase = _STATUS_PHRASES.get(status, "OK")
        header = (
            f"HTTP/1.1 {status} {phrase}\r\n"
            f"Content-Type: text/event-stream; charset=utf-8\r\n"
            f"Cache-Control: no-cache\r\n"
            f"Transfer-Encoding: chunked\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("latin-1")
        writer.write(header)
        await writer.drain()
        try:
            async for item in stream_iter:
                chunk = item.encode("utf-8")
                writer.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
                await writer.drain()
            writer.write(b"0\r\n\r\n")
            await writer.drain()
        except (ConnectionResetError, BrokenPipeError):
            pass
        finally:
            await stream_iter.aclose()


def serve_http(
    controller: EngineController,
    *,
    host: str = "0.0.0.0",
    port: int = 30000,
    model_path: str | None = None,
    tokenizer_path: str | None = None,
    backend: str = "auto",
) -> None:
    """Start the HTTP server (FastAPI+Uvicorn when available, else built-in AsyncHTTPServer)."""
    use_fastapi = False
    if backend == "fastapi":
        use_fastapi = True
    elif backend == "auto":
        try:
            import fastapi  # noqa: F401
            import uvicorn  # noqa: F401

            use_fastapi = True
        except ImportError:
            use_fastapi = False

    if use_fastapi:
        import uvicorn

        app = create_fastapi_app(
            controller, model_path=model_path, tokenizer_path=tokenizer_path
        )
        uvicorn.run(app, host=host, port=port, log_level="info")
    else:
        server = AsyncHTTPServer(
            controller,
            host=host,
            port=port,
            model_path=model_path,
            tokenizer_path=tokenizer_path,
        )
        asyncio.run(server.serve_forever())
