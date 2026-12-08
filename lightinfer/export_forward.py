"""Export the same generated forward used by ModelRunner, or verify a saved copy."""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path

from lightcompiler import build_draft_model_spec, compile_model_spec, get_model_config_cls
from lightcompiler.frontend import build_model_spec, load_model_spec_from_yaml
from lightinfer.config import EngineConfig, FusionConfig, ModelConfig, ParallelConfig


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--spec", type=Path, help="YAML model spec (defaults to --model-type built-in spec)"
    )
    parser.add_argument(
        "--model-type", type=str, default="glm5_next", help="Registered model_type when --spec is omitted"
    )
    parser.add_argument("--with-draft", action="store_true", help="also export companion draft model if declared")
    parser.add_argument("--tp", type=int, default=ParallelConfig().tp_size)
    parser.add_argument("--unroll-layers", action="store_true", help="print each layer separately")
    parser.add_argument("--emit-probes", action="store_true", help="emit per-node ctx.record_probe calls")
    parser.add_argument(
        "--disable-fusion",
        action="append",
        default=[],
        help="disable one or more fusion/optimization rules (repeatable, e.g. --disable-fusion horizontal_gemm_fusion)",
    )
    parser.add_argument("--check", action="store_true", help="compare bytes without writing")
    parser.add_argument("--explain", action="store_true", help="print PassManager execution plan")
    args = parser.parse_args()

    model_cfg = ModelConfig() if args.spec else get_model_config_cls(args.model_type)()
    cfg = EngineConfig(
        model=model_cfg,
        parallel=ParallelConfig(tp_size=args.tp),
        fusion=FusionConfig(disable_fusions=list(args.disable_fusion)),
    )
    main_spec = (
        load_model_spec_from_yaml(args.spec, cfg)
        if args.spec
        else build_model_spec(cfg, model_type=args.model_type)
    )
    specs = [main_spec]
    if args.with_draft:
        draft_spec = build_draft_model_spec(cfg, main_spec)
        if draft_spec is not None:
            specs.append(draft_spec)

    for spec in specs:
        artifact = compile_model_spec(
            spec, cfg, emit_probes=args.emit_probes, unroll_layers=args.unroll_layers
        )
        if args.explain:
            print(artifact.explain())
        source = artifact.forward_source.encode("utf-8")
        if args.check:
            path = args.output_dir / artifact.filename
            if not path.is_file() or path.read_bytes() != source:
                parser.exit(1, f"Missing or different from codegen: {path}\n")
            action = "Verified"
        else:
            path = artifact.dump(args.output_dir)
            action = "Generated"
        print(f"{action} {path} (SHA-256 {sha256(source).hexdigest()})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
