# LightInfer

> **Mission: Build an LLM inference engine with a developer experience dramatically better than SGLang and vLLM.**
> Engineers maintaining the engine, onboarding new models, or developing new optimizations should write as little code as possible and get trustworthy answers as fast as possible.
> In traditional engines, onboarding $N$ models and implementing $M$ optimizations costs **$N \times M$** effort. LightInfer aims for **$N + M$**.

---

## Why LightInfer

In SGLang and vLLM, each model is a hand-written `nn.Module` file that tightly couples six concerns: **mathematical semantics, weight layout, tensor-parallel sharding, quantization dispatch, performance tricks (fusion / dual streams), and state management**. As a result:

- **Onboarding a new model** means copying the closest existing model file and modifying hundreds to thousands of lines. Reusable units are opaque `nn.Module` wrappers, so any slight architectural variation forces a fork.
- **Adding a new optimization** requires editing model files one by one ($N \times M$) for other models to benefit.
- **Validating and debugging** is slow and noisy: optimizations are tangled with semantics (making clean A/B toggles hard), a one-line edit often requires reloading hundreds of GB of weights, and tracking down numerical mismatches means sprinkling manual `print` statements layer by layer.

---

## Core Design: Three-Layer Separation + White-Box DevX Loop

### 1. Three-Layer Separation ($N + M$)

```mermaid
flowchart LR
    M["models/<br/>Declarative Model Semantics<br/>(Written once per model)"]
    C["lightcompiler/<br/>100% Model-Agnostic Compiler<br/>(Transparent composites + PassManager rules)"]
    R["lightinfer/<br/>Model-Agnostic Runtime + DevX<br/>(Hot-reload / A/B / Node-by-node diff)"]
    O["LightOps<br/>Single Target ISA<br/>(CUDA / TileLang / Triton / reference)"]

    M --> C --> R --> O
```

| Layer | Directory | Responsibility | Written |
| :--- | :--- | :--- | :--- |
| **Model Semantics** | `models/` | Declares layer composition, weight keys, and state requirements (`.py` or `.yaml`, auto-discovered). No fusion, no TP, no dual-stream logic. | Once per model |
| **Optimization Rules** | `lightcompiler/passes/rules/` & `LightOps` | Horizontal GEMM fusion, operator-chain fusion, symmetric communication buffers, dual-stream overlap, phase lowering. Every rule has an explicit switch and applies automatically to all matching models. | Once per optimization |
| **Low-Level Kernels** | `LightOps` | All compute/communication kernels, phase variant mappings (`prefill` / `decode` / `verify`), and pure-PyTorch `reference` ground truth. | Once per operator |

Key invariants:
- **Zero hand-written model execution code**: There is no `lightinfer/models/` runtime directory, and `lightcompiler/` contains **zero concrete model names**.
- **Transparent subgraph reuse (`lightcompiler/composites/`)**: Reusable building blocks (`kda_block`, `dsa_block`, `moe_block`, `gqa_block`) expand directly into fine-grained IR during graph construction, so the compiler sees through every internal op and applies all optimization rules seamlessly.
- **Auto-discovered `PassManager`**: Adding a new graph optimization is as simple as dropping a `.py` file with `@register_rule` into `lightcompiler/passes/rules/`. Discovery, DAG topological sorting, rule toggles, per-pass SSA verification, and `explain()` reporting happen automatically with zero changes to the core pipeline.
- **Joint ownership of graph, weights, and state**: The compiler coordinates weight-transforming rewrites (e.g., packing `qkvfgb`, `qkv`, and `w13` while preserving zero-copy slice views in `WeightStore` so fusion can be toggled off at any time for A/B) alongside 0-GPU static verification.

### 2. White-Box Developer Loop

| Task | Workflow in LightInfer |
| :--- | :--- |
| **Onboard a new model** | Drop a YAML or Python spec into `models/` → 0-GPU static verifier checks 100% weight coverage, FP8 block alignment, and TP divisibility in <1s → automatically inherits every existing optimization rule. |
| **Inspect actual execution** | `python -m lightinfer.export_forward --tp 4 --output-dir ./out --explain` exports readable, layer-loop-folded `forward_{prefill,decode,verify}.py` and prints the exact `PassManager` execution plan. |
| **Prototype an optimization** | Edit the exported `.py` directly → `ModelRunner.reload_forward_from_file()` performs **weight-resident hot-reload** (with atomic multi-GPU TP rollback and safe CUDA Graph invalidation) → `run_ab_compare()` runs one-click A/B comparison (op delta, source diff, step-by-step logits diff, isolated timing). |
| **Promote to all models** | Graduate validated prototypes into a `@register_rule` pass or a LightOps `FusionRule` so every matching model benefits automatically. Unavoidable model-specific edge cases are registered explicitly via `@override` with built-in numerical verification. |
| **Debug numerical mismatches** | `compare_nodes_against_reference()` aligns the fused execution graph node-by-node against the unfused `reference` graph in topological order and reports the **first diverging node's name, module path, and op**. |
| **Extend engine capabilities** | Attach custom behaviors via 5 orthogonal plugin protocols (`StateManager`, `Speculator`, `IRPass`, `ExecContext`, `SchedulingPolicy`) using `--plugins` without modifying the core engine. |

---

## Repository Layout

```text
LightInfer/
├── models/                            # Concrete model specs (compiler input, auto-discovered)
│   ├── glm5_next.py                   # GLM-5.3-Flash Python spec
│   └── yaml/glm5_3_flash.yaml         # GLM-5.3-Flash YAML spec
│
├── lightcompiler/                     # 100% model-agnostic compiler
│   ├── ir.py                          # SymbolicTensor, IRNode, MacroGraph
│   ├── compile.py                     # Main compilation entrypoint (compile_model_spec)
│   ├── overrides.py                   # Explicit @override registry & numerical verification
│   ├── frontend/                      # ModelSpec schema, YAML loader, models/ auto-discovery
│   ├── composites/                    # Reusable transparent subgraphs (kda, dsa, moe, gqa)
│   ├── analysis/                      # 0-GPU static verifier & workspace planner
│   ├── passes/                        # Declarative pipeline.py, PassManager, core/ & auto-discovered rules/
│   └── codegen/                       # Readable forward code generation, naming & layer-loop folding
│
├── lightinfer/                        # Model-agnostic runtime & white-box DevX toolchain
│   ├── config.py                      # EngineConfig (ParallelConfig, FusionConfig, plugins, ...)
│   ├── engine.py                      # LightEngine micro-kernel
│   ├── export_forward.py              # CLI: export, --check, --disable-fusion, --explain
│   ├── devx/                          # One-click A/B (ab_test.py) & node-by-node diff (node_diff.py)
│   ├── runtime/                       # ExecContext, CudaGraph, ModelRunner (hot-reload), Scheduler, TPWorker
│   ├── weights/                       # WeightStore (zero-copy slice views) & TP safetensors loader
│   ├── memory/                        # Generic block-aligned RadixCache & RequestPageTable
│   ├── plugins/                       # 5 orthogonal plugin protocols & builtins (dsa_kv, kda_state, kv_cache, mtp)
│   ├── distributed/                   # TP/DP/EP communication group wrappers
│   └── ipc/protocol.py                # Cross-language frontend/backend IPC protocol
│
├── docs/                              # architecture.md, compiler_and_plugins.md
├── tests/                             # Compiler, 3-layer decoupling, PassManager, DevX, GQA & runtime tests
└── pyproject.toml
```

---

## Quick Start

```bash
pip install -e ".[dev]"
pytest

# Export readable GLM-5.3-Flash (TP=4) forward code and print the PassManager plan (no GPU/weights needed)
python -m lightinfer.export_forward --tp 4 --output-dir ./out --explain

# Disable a specific optimization rule for A/B inspection (e.g., horizontal GEMM fusion)
python -m lightinfer.export_forward --tp 4 --output-dir ./out_no_hgemm --disable-fusion horizontal_gemm_fusion --explain

# Verify exported artifact matches the compiler's current output byte-for-byte
python -m lightinfer.export_forward --tp 4 --output-dir ./out --check
```

### DevX Python APIs

```python
from lightinfer.devx import compare_nodes_against_reference, run_ab_compare

# 1. Weight-resident hot-reload of an edited forward file (atomic rollback on failure, zero weight reload)
runner.reload_forward_from_file("./out/edited_forward.py", slot="exp", activate=True)

# 2. One-click in-process A/B comparison sharing resident weights (edited file or FusionConfig toggle)
ab = run_ab_compare(runner, prompt_ids, candidate_file="./out/edited_forward.py", decode_steps=2)
print(ab.format_summary())

# 3. Node-by-node numerical diff against LightOps reference to pinpoint the first diverging node
diff = compare_nodes_against_reference(spec, cfg, prompt_ids, phase="prefill")
print(diff.format_summary())
```
