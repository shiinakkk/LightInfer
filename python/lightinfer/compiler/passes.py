from __future__ import annotations

from lightinfer.compiler.codegen import CompiledModelArtifact, generate_code
from lightinfer.compiler.ir import MacroGraph
from lightinfer.compiler.lowering import lower_graph_for_phase
from lightinfer.compiler.verifier import verify_model_spec
from lightinfer.compiler.workspace_plan import plan_workspace_bytes
from lightinfer.config import EngineConfig
from lightinfer.plugins.protocols import get_ir_passes
from lightinfer.specs.base import ModelSpec


def compile_model_spec(
    spec: ModelSpec,
    cfg: EngineConfig,
    *,
    checkpoint_weight_keys: set[str] | None = None,
    emit_probes: bool = False,
) -> CompiledModelArtifact:
    """Run the full 4-pass white-box compiler pipeline (including user IRPass plugins)."""
    report = verify_model_spec(spec, cfg, checkpoint_weight_keys=checkpoint_weight_keys)
    if not report.ok:
        raise ValueError("ModelSpec static verification failed:\n  " + "\n  ".join(report.errors))

    assert spec.build_graph is not None
    base_graph = spec.build_graph(cfg)
    assert isinstance(base_graph, MacroGraph)

    # Run user pre-lower IRPass plugins
    for p in get_ir_passes("pre_lower"):
        base_graph = p.run(base_graph, cfg)

    phase_graphs: dict[str, MacroGraph] = {}
    for phase in ("prefill", "decode", "verify"):
        g = lower_graph_for_phase(base_graph.clone(), cfg, phase=phase)
        for p in get_ir_passes("post_lower"):
            g = p.run(g, cfg)
        for p in get_ir_passes("post_fuse"):
            g = p.run(g, cfg)
        phase_graphs[phase] = g

    ws_bytes = plan_workspace_bytes(phase_graphs["prefill"], cfg)
    return generate_code(
        spec=spec,
        phase_graphs=phase_graphs,
        workspace_bytes=ws_bytes,
        emit_probes=emit_probes,
    )
