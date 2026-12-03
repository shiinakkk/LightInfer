# LightInfer Engine Architecture (v0.2)

> **Positioning**: A lightweight, zero-bubble LLM inference engine paired with **`LightOps`**, distinguished from imperative monolithic engines (vLLM / SGLang) by a **Declarative Macro-IR Model Compiler + Microkernel Plugin Architecture**.  
> **Lead Workload**: **GLM-5.3-Flash (`320B-A18B, FP8`, 34×KDA + 11×DSA + 42×MoE + 4-stream mHC + MTP)** on **NVIDIA B300 (`sm_103a`)** — primary single-node 4×B300 (`TP=4`), scaling to 8×B300 (`2×TP4 DP` / `TP=8 + HiCache`).

---

## 1. Core Architectural Principles

1. **`LightOps` as the Sole Target ISA**: `LightInfer` contains zero inline CUDA/Triton/TileLang kernels. All compute and collective execution targets `lightops.ops.*` with pre-allocated `lightops.Workspace`.
2. **Declarative Model Onboarding + 0-GPU Static Verification**: New models are described via concise Macro-IR specs (~100 lines), statically audited against `config.json` + `safetensors.index.json` in <1s without GPUs, and compiled into readable `load_weights` + multi-phase `forward_{prefill,decode,verify}` code (see `docs/compiler_and_plugins.md`).
3. **Microkernel Extensibility via Python Plugins**: Frontier fine-grained techniques (**HiSparse**, **ReplaySSM**, **Block Verification**, **MTP**, custom scheduling) plug into 5 orthogonal protocols (`StateManager`, `Speculator`, `IRPass`, `ExecContext`, `SchedulingPolicy`) via standalone `.py` plugins without modifying engine core code.
4. **Native Hybrid Memory First**: 11-layer DSA Paged FP8 KV (`page_size=64`) + 34-layer KDA Recurrent/Checkpoint/ReplaySSM State Pool coordinated atomically under a chunk-aligned `HybridRadixCache`.
5. **Zero-Bubble Overlap & Dual CUDA Graphs**: 1-step ahead CPU/GPU overlap scheduler, full Decode CUDA Graph (`bs <= 32`, including 5-step MTP + ReplaySSM with zero `.item()`), and Breakable Prefill CUDA Graph (`tokens <= 8192`).
6. **Decoupled Frontend IPC**: Clean language-agnostic `ipc/protocol.py` supporting out-of-process Python FastAPI initially and drop-in Rust (`tokio + axum`) Prefix-Aware Router for `2×TP4 DP` and high concurrency.

---

## 2. 5-Layer System Architecture

```mermaid
flowchart TD
    subgraph L0["L0: Frontend & Router (Out-of-process Python FastAPI; optional Rust tokio/axum)"]
        FE["OpenAI HTTP/SSE + Tokenizer + Prefix Cache-Aware Router"]
    end

    subgraph L1["L1: Control Plane (Zero-Bubble Overlap Scheduler + SchedulingPolicy Plugin)"]
        SCH["Request Admission + Chunked Prefill (16384) + PD Interleaving"]
        RAD["Generic Chunk-Aligned RadixCache (Coordinates Registered StateManagers)"]
    end

    subgraph L2["L2: Pluggable Hybrid Memory Layer (StateManager Protocol)"]
        DSA["DSAKVPool (11L FP8 MLA KV + Indexer, page_size=64)"]
        KDA["KDAStatePool (34L Active + Prefix Checkpoint + ReplaySSM Ring)"]
        EXT_S["Plugin StateManagers (HiCache DRAM / HiSparse Tiered Blocks / Engram)"]
    end

    subgraph L3["L3: Compiler, Execution & Speculation (ModelRunner + Dual CUDA Graphs)"]
        COMP["Macro-IR Model Compiler + IRPass Plugins -> forward_{prefill,decode,verify}"]
        SPEC["Speculator Plugin (MTP 5-step / Block Verification / EAGLE Tree)"]
        CG["Decode CUDA Graph (bs<=32) + Breakable Prefill Graph (<=8192) + ExecContext"]
    end

    subgraph L4["L4: LightOps Target ISA (Sole Stateless Compute/Comm Layer)"]
        LO["lightops.ops.* + Static Workspace"]
    end

    FE --> SCH <--> RAD
    RAD <--> DSA & KDA & EXT_S
    SCH --> SPEC --> CG --> COMP --> LO
```

---

## 3. Verified B300 (`TP=4`) Memory & Execution Budget (GLM-5.3-Flash FP8)

Measured directly on 4×NVIDIA B300 SXM6 AC (`275 GB` HBM/GPU, `sm_103a`):

| Resource | Per-GPU Footprint (`TP=4`) | Notes |
| :--- | :---: | :--- |
| **FP8 Weights** | **75.51 GB** | 46 safetensors shards, `~55s` NFS load |
| **11L DSA FP8 KV + Indexer Pool** | **148.95 GB** *(no radix)* / **~100 GB** *(w/ radix)* | `page_size=64`, FP8 E4M3 latent KV |
| **34L KDA State Pool** | **1.14 GB** *(bs=32)* / **50.01 GB** *(1454 radix slots)* | `conv_state` (`k=4`) + `ssm_state` + ReplaySSM ring |
| **Workspace & CUDA Graph Reserve** | **~40 GB headroom** | Zero dynamic malloc inside graph capture/replay |

---

## 4. Deployment Topologies

- **Primary (`1 × TP=4`, 4×B300)**: Pareto-optimal efficiency (`conc=1` >= 382 tok/s/u; `conc=48` >= 68.3k tok/s/chip).
- **8-GPU Scaling**:
  - **`2 × TP=4` (`DP=2 × TP=4`) + Prefix-Aware Router**: Linearly doubles TP=4 peak efficiency across 8 GPUs.
  - **`1 × TP=8` + Host DRAM HiCache**: Matches and surpasses SGLang TP=8 high-concurrency baseline (`conc=64/96`).
