"""SGLang-style HTTP server launcher for LightInfer.

Examples:
    # 1. Deploy GLM-5.3-Flash FP8 on 4xGB300 (single command, auto-spawns TP=4 ranks)
    python -m lightinfer.server.launch_server \\
        --model-path /path/to/GLM-5.3-Flash \\
        --tp 4 --host 0.0.0.0 --port 30000

    # 2. Or launch via torchrun
    torchrun --nproc_per_node=4 -m lightinfer.server.launch_server \\
        --model-path /path/to/GLM-5.3-Flash --tp 4 --port 30000

    # 3. Instant local CPU smoke server with tiny dummy model (zero GPU/weights needed)
    python -m lightinfer.server.launch_server \\
        --dummy-weights --tiny --host 127.0.0.1 --port 30000
"""

from __future__ import annotations

import argparse
import os
import socket
import sys
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from lightcompiler.frontend import ModelSpec, build_model_spec, load_model_spec_from_yaml
from lightinfer.config import (
    CudaGraphConfig,
    EngineConfig,
    FusionConfig,
    ModelConfig,
    ParallelConfig,
    SpecConfig,
)
from lightinfer.runtime.model_runner import ModelRunner
from lightinfer.server.engine_controller import EngineController
from lightinfer.server.http_server import serve_http
from lightinfer.server.replica import ReplicaDriver, run_tp_follower_loop
from lightinfer.server.tokenizer import load_tokenizer


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m lightinfer.server.launch_server",
        description="Launch LightInfer OpenAI/SGLang-compatible HTTP Server",
    )
    p.add_argument("--model-path", type=str, default=None, help="Path to HF checkpoint directory")
    p.add_argument("--tokenizer-path", type=str, default=None, help="Optional separate tokenizer path")
    p.add_argument("--served-model-name", type=str, default=None, help="Model name exposed in /v1/models")
    p.add_argument("--spec-yaml", type=str, default=None, help="Optional declarative YAML model spec")
    p.add_argument("--tp", "--tp-size", dest="tp_size", type=int, default=1, help="Tensor parallel size")
    p.add_argument("--host", type=str, default="0.0.0.0", help="HTTP bind host")
    p.add_argument("--port", type=int, default=30000, help="HTTP bind port")
    p.add_argument("--device", type=str, default="auto", help="Device: auto | cuda | cpu")
    p.add_argument("--dummy-weights", action="store_true", help="Initialize random dummy weights")
    p.add_argument("--tiny", action="store_true", help="Use tiny 2-layer GLM dimensions for smoke testing")
    p.add_argument("--num-kda-slots", type=int, default=16, help="KDA recurrent state pool slots")
    p.add_argument("--num-kv-pages", type=int, default=1024, help="Paged KV / DSA cache pages")
    p.add_argument("--max-graph-pages", type=int, default=512, help="Max KV pages covered by decode CUDA Graph")
    p.add_argument("--disable-cuda-graph", action="store_true", help="Disable decode CUDA Graph capture")
    p.add_argument(
        "--capture-batch-sizes",
        type=str,
        default="1",
        help="Comma-separated decode CUDA Graph batch sizes (e.g. '1,2,4,8')",
    )
    p.add_argument(
        "--disable-fusion",
        action="append",
        default=[],
        help="Compiler fusion rule to disable (repeatable)",
    )
    p.add_argument("--dump-generated-dir", type=str, default=None, help="Dump compiled forward artifacts")
    p.add_argument(
        "--http-backend",
        choices=("auto", "fastapi", "asyncio"),
        default="auto",
        help="HTTP server transport backend",
    )
    p.add_argument("--trust-remote-code", action="store_true", default=True)
    return p


def _build_config_and_spec(args: argparse.Namespace) -> tuple[EngineConfig, ModelSpec]:
    capture_sizes = tuple(int(x.strip()) for x in args.capture_batch_sizes.split(",") if x.strip())
    if args.tiny:
        from models.glm5_next import GLM5NextConfig

        model_cfg: ModelConfig = GLM5NextConfig(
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
        )
    elif args.model_path and (Path(args.model_path) / "config.json").exists():
        model_cfg = ModelConfig.from_hf_config(args.model_path)
    elif args.spec_yaml:
        model_cfg = ModelConfig()
    else:
        from models.glm5_next import GLM5NextConfig

        model_cfg = GLM5NextConfig()

    cfg = EngineConfig(
        model=model_cfg,
        parallel=ParallelConfig(tp_size=args.tp_size),
        cuda_graph=CudaGraphConfig(
            enable_decode_graph=not args.disable_cuda_graph,
            decode_capture_sizes=capture_sizes or (1,),
        ),
        spec=SpecConfig(enabled=False),
        fusion=FusionConfig(disable_fusions=list(args.disable_fusion)),
        dump_generated_dir=args.dump_generated_dir,
    )
    if args.spec_yaml:
        spec = load_model_spec_from_yaml(Path(args.spec_yaml), cfg)
    else:
        spec = build_model_spec(cfg)
    return cfg, spec


def _resolve_device(device_arg: str, local_rank: int) -> torch.device:
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "cuda" or (device_arg == "auto" and torch.cuda.is_available()):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested via --device=cuda, but torch.cuda.is_available() is False")
        torch.cuda.set_device(local_rank)
        return torch.device(f"cuda:{local_rank}")
    return torch.device("cpu")


def _init_runner_for_rank(
    args: argparse.Namespace,
    *,
    rank: int,
    world_size: int,
    tp_group: object | None,
) -> tuple[ModelRunner, EngineConfig]:
    device = _resolve_device(args.device, rank)
    cfg, spec = _build_config_and_spec(args)

    workspace_bytes = 4 * 1024 * 1024 if args.tiny else cfg.memory.workspace_bytes
    runner = ModelRunner(
        cfg,
        device=device,
        spec=spec,
        workspace_bytes=workspace_bytes,
        tp_group=tp_group,
        tp_rank=rank,
        tp_size=world_size,
    )

    if device.type == "cuda" and world_size > 1 and cfg.parallel.use_symm_mem_allreduce and tp_group is not None:
        try:
            import torch.distributed._symmetric_memory as symm_mem

            max_tok = max(32, cfg.cuda_graph.decode_capture_sizes[-1])
            sbuf = symm_mem.empty((max_tok, cfg.model.hidden_size), dtype=torch.bfloat16, device=device)
            hdl = symm_mem.rendezvous(sbuf, tp_group)
            runner.ctx.symm_buf = sbuf
            runner.ctx.symm_group_name = tp_group.group_name
            runner.ctx.symm_hdl = hdl
        except Exception:
            pass

    if args.dummy_weights or not args.model_path:
        runner.load_weights(dummy=True)
    else:
        runner.load_weights(args.model_path, dummy=False)

    runner.init_states(
        num_kda_slots=args.num_kda_slots,
        num_dsa_pages=args.num_kv_pages,
        kv_dtype=torch.bfloat16,
    )

    if device.type == "cuda" and cfg.cuda_graph.enable_decode_graph:
        runner.capture_decode_graphs(
            cfg.cuda_graph.decode_capture_sizes,
            max_pages=args.max_graph_pages,
        )

    return runner, cfg


def _run_rank(rank: int, world_size: int, master_port: int, args: argparse.Namespace) -> None:
    tp_group = None
    inited_dist = False
    if world_size > 1:
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", str(master_port))
        backend = "nccl" if (args.device != "cpu" and torch.cuda.is_available()) else "gloo"
        if not dist.is_initialized():
            dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
            inited_dist = True
        tp_group = dist.group.WORLD

    try:
        runner, _ = _init_runner_for_rank(args, rank=rank, world_size=world_size, tp_group=tp_group)
        if rank > 0:
            run_tp_follower_loop(runner)
            return

        tok_path = args.tokenizer_path or (None if args.dummy_weights else args.model_path)
        tokenizer = load_tokenizer(
            tok_path,
            vocab_size=runner.spec.vocab_size,
            trust_remote_code=args.trust_remote_code,
        )
        served_name = args.served_model_name or (
            Path(args.model_path).name if args.model_path else runner.spec.model_type
        )
        driver = ReplicaDriver(runner, tp_ready=True)
        controller = EngineController(driver, tokenizer, served_model_name=served_name)

        print(
            f"[LightInfer] Serving model='{served_name}' (type={runner.spec.model_type}, "
            f"tp={world_size}, device={runner.device}) on http://{args.host}:{args.port}",
            flush=True,
        )
        serve_http(
            controller,
            host=args.host,
            port=args.port,
            model_path=args.model_path,
            tokenizer_path=tok_path,
            backend=args.http_backend,
        )
    finally:
        if inited_dist and dist.is_initialized():
            dist.destroy_process_group()


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.dummy_weights and not args.model_path:
        parser.error("Provide --model-path <dir> or pass --dummy-weights for smoke serving.")

    # Detect torchrun environment vs standalone single-command spawn
    env_world = int(os.environ.get("WORLD_SIZE", "1"))
    env_rank = int(os.environ.get("RANK", "0"))
    if env_world > 1:
        if env_world != args.tp_size:
            raise RuntimeError(f"torchrun WORLD_SIZE={env_world} does not match --tp={args.tp_size}")
        _run_rank(env_rank, env_world, int(os.environ.get("MASTER_PORT", "29500")), args)
    elif args.tp_size > 1:
        master_port = _find_free_port()
        mp.spawn(_run_rank, args=(args.tp_size, master_port, args), nprocs=args.tp_size, join=True)
    else:
        _run_rank(0, 1, 0, args)


if __name__ == "__main__":
    main(sys.argv[1:])
