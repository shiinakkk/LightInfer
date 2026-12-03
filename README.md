# LightInfer

Lightweight, zero-bubble LLM inference engine paired with **`LightOps`**, differentiated by a **Declarative Macro-IR Model Compiler + Microkernel Plugin Architecture**. Designed for **GLM-5.3-Flash (`320B-A18B, FP8`, 34×KDA + 11×DSA + 42×MoE + 4-stream mHC + MTP)** on **NVIDIA B300 (`sm_103a`)** (primary: single-node 4×B300 `TP=4`; scalable to 8×B300 `2×TP4 DP` and `TP=8 + HiCache`).

## Key Architectural Highlights

1. **`LightOps` as the Exclusive Target ISA**: Zero inline CUDA/Triton/TileLang kernels inside `LightInfer`. All compiled graphs lower strictly to `lightops.ops.*` with a pre-allocated `lightops.Workspace`.
2. **Declarative Model Compiler & 0-GPU Static Verifier**: New models are described via concise `specs/` (~100 lines), statically audited in <1s against `config.json` + `safetensors.index.json` (100% weight key coverage, FP8 `128×128` scale pairing, TP divisibility, symbolic dataflow), automatically fused using `LightOps` ISA metadata, and compiled into readable `forward_{prefill,decode,verify}.py` (with `--dump-generated` escape hatch).
3. **Microkernel Extensibility via Standalone `.py` Plugins**: Frontier fine-grained techniques (**HiSparse**, **ReplaySSM**, **Block Verification**, **MTP**, custom scheduling) plug into 5 orthogonal protocols (`StateManager`, `Speculator`, `IRPass`, `ExecContext`, `SchedulingPolicy`) loaded via `--plugins path/to/plugin.py` without touching core engine code.
4. **Native Hybrid Memory & Dual CUDA Graphs**: Generic chunk-aligned `RadixCache` coordinating arbitrary `StateManager` plugins (`DSAKVStateManager`, `KDAStateManager`, custom `HiSparse`), 1-step ahead Zero-Bubble Overlap Scheduler, full Decode CUDA Graph (`bs <= 32`), and Breakable Prefill CUDA Graph (`tokens <= 8192`).
5. **Decoupled Frontend IPC**: Language-agnostic `ipc/protocol.py` supporting out-of-process Python FastAPI initially and drop-in Rust (`tokio + axum`) Prefix-Aware Router later.

## Directory Structure

```text
LightInfer/
├── docs/                              # architecture.md, compiler_and_plugins.md
├── pyproject.toml
├── python/lightinfer/
│   ├── config.py                      # EngineConfig (incl. plugins, dump_generated_dir)
│   ├── engine.py                      # Top-level LightEngine microkernel
│   ├── specs/                         # Level 1: declarative ModelSpecs (glm5_next.py, ...)
│   ├── compiler/                      # Macro-IR, 0-GPU Static Verifier, Two-Level Lowering, PassPipeline, Codegen
│   ├── plugins/                       # Level 2: 5 orthogonal protocols, dynamic .py loader, builtin/ plugins
│   ├── memory/                        # Generic chunk-aligned RadixCache + RequestPageTable
│   ├── runtime/                       # ExecContext, Request, Scheduler, Overlap, CudaGraph, ModelRunner, TPWorker
│   ├── distributed/                   # TP/DP process groups + LightOps AllReduce bridge
│   └── ipc/protocol.py                # Compact Frontend <-> Engine IPC protocol
└── tests/
    └── test_engine_framework.py       # Compiler, 0-GPU Verifier, Plugin loader, RadixCache, Scheduler & IPC tests
```

## Quick Start

```bash
pip install -e ".[dev]"
pytest
```
