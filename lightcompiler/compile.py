from __future__ import annotations

from lightcompiler.analysis import plan_workspace_bytes, verify_model_spec
from lightcompiler.codegen import CompiledModelArtifact, generate_code
from lightcompiler.ir import MacroGraph
from lightcompiler.passes import PRE_PHASE_STAGES, PassManager
from lightcompiler.passes.core import lower_graph_for_phase
from lightcompiler.config import CompileConfig
from lightcompiler.frontend import ModelSpec


def compile_model_spec(
    spec: ModelSpec,
    cfg: CompileConfig,
    *,
    checkpoint_weight_keys: set[str] | None = None,
    emit_probes: bool = False,
    unroll_layers: bool = False,
    verify_ssa: bool = True,
    runtime_import: str = "from lightinfer.runtime import execution as _rt",
) -> CompiledModelArtifact:
    """Run the full white-box compiler pipeline via PassManager (auto-discovered rules + SSA check)."""
    report = verify_model_spec(spec, cfg, checkpoint_weight_keys=checkpoint_weight_keys)
    if not report.ok:
        raise ValueError("ModelSpec static verification failed:\n  " + "\n  ".join(report.errors))

    assert spec.build_graph is not None
    base_graph = spec.build_graph(cfg)
    assert isinstance(base_graph, MacroGraph)

    pm = PassManager(verify_ssa=verify_ssa)
    base_graph = pm.run_pipeline(PRE_PHASE_STAGES, base_graph, cfg, "all")

    phases = spec.phases or ("prefill", "decode", "verify")
    phase_graphs: dict[str, MacroGraph] = {}
    for phase in phases:
        phase_graphs[phase] = lower_graph_for_phase(
            base_graph.clone(),
            cfg,
            phase=phase,
            pass_manager=pm,
        )

    ws_graph = phase_graphs.get("prefill") or next(iter(phase_graphs.values()))
    ws_bytes = plan_workspace_bytes(ws_graph, cfg)
    return generate_code(
        spec=spec,
        phase_graphs=phase_graphs,
        workspace_bytes=ws_bytes,
        emit_probes=emit_probes,
        unroll_layers=unroll_layers,
        pass_log=pm.log,
        runtime_import=runtime_import,
    )
