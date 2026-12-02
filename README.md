# LightInfer

Lightweight, zero-bubble LLM inference engine paired with **`LightOps`**, designed for **GLM-5.3-Flash (`320B-A18B, FP8`, 34×KDA + 11×DSA + 42×MoE + 4-stream mHC + MTP)** on **NVIDIA B300** (primary: single-node 4×B300 `TP=4`; scalable to 8×B300 `2×TP4 DP` and `TP=8 + HiCache`).

## Key Architectural Highlights

1. **Strict Engine–Kernel Decoupling**: Zero inline CUDA/Triton/TileLang kernels inside `LightInfer`. All high-performance compute and collectives go through `lightops.ops.*` with a pre-allocated `lightops.Workspace`.
2. **Native Hybrid Memory (34×KDA + 11×DSA)**:
   - **11-layer `DSAKVPool`**: Paged FP8 E4M3 MLA Latent KV + Indexer Key Cache.
   - **34-layer `KDAStatePool`**: Active recurrent states + **chunk-level prefix checkpoints** + **ReplaySSM ring buffers**.
   - **`HybridRadixCache`**: Chunk-aligned prefix tree guaranteeing prefix hits land on nodes holding both DSA pages and valid KDA state checkpoints, with ref-count pinning and atomic LRU eviction.
3. **Zero-Bubble 1-Step Overlap & Dual CUDA Graphs**:
   - 1-step ahead CPU/GPU overlap scheduler (Continuous Batching + Chunked Prefill `16384` + `prefill_decode_interval=1`).
   - **Decode CUDA Graph (`bs <= 32`)**: Target Verify (6 tokens) + ReplaySSM state commit/rollback + 5-step MTP Draft + Sampling entirely on GPU with zero `.item()` and zero dynamic allocation.
   - **Breakable Prefill CUDA Graph (`tokens <= 8192`)**: Segmented graph capture eliminating 45-layer hybrid kernel launch overhead during long-context prefill.
4. **Decoupled Frontend IPC**: Language-agnostic `ipc/protocol.py` decouples HTTP/tokenization from GPU scheduling—using an out-of-process Python FastAPI frontend initially, with drop-in replacement by a Rust (`tokio + axum`) Prefix-Aware Router for `2×TP4 DP` and high-concurrency serving.

## 5-Layer Architecture

```mermaid
flowchart TD
    subgraph L0["L0: Frontend & Router (Python FastAPI initially; optional Rust tokio/axum)"]
        FE["OpenAI HTTP/SSE + Tokenizer + Prefix Cache-Aware Router"]
    end

    subgraph L1["L1: Control Plane (Zero-Bubble Overlap Scheduler)"]
        SCH["Request Admission + Chunked Prefill (16384) + PD Interleaving"]
        RAD["HybridRadixCache (Chunk-Aligned DSA Pages + KDA Checkpoints)"]
    end

    subgraph L2["L2: Hybrid Memory Manager"]
        DSA["11L DSA Paged FP8 KV + Indexer Pool"]
        KDA["34L KDA State / Checkpoint / ReplaySSM Ring Pool"]
        HI["Host DRAM HiCache (Milestone 5 Async DMA)"]
    end

    subgraph L3["L3: Execution & Dual CUDA Graphs (TPWorker & ModelRunner)"]
        CG["Decode CUDA Graph (bs<=32, MTP+ReplaySSM)<br/>Breakable Prefill CUDA Graph (<=8192)"]
        MOD["GLM5NextForCausalLM (45L: 34xKDA + 11xDSA, 3xDense + 42xMoE, 1L MTP)"]
    end

    subgraph L4["L4: LightOps Operator Library"]
        LO["lightops.ops.* + Static Workspace"]
    end

    FE --> SCH <--> RAD
    RAD <--> DSA & KDA
    DSA & KDA <--> HI
    SCH --> CG --> MOD --> LO
```

## Directory Structure

```text
LightInfer/
├── pyproject.toml
├── python/lightinfer/
│   ├── config.py                      # ModelConfig (GLM-5.3-Flash) / Parallel / Memory / Scheduler / Spec / CudaGraph
│   ├── engine.py                      # Top-level LightEngine (single TP=4 / TP=8 serving unit)
│   ├── model/
│   │   ├── glm5_next.py               # 45-layer 3:1 hybrid backbone + 1L MTP
│   │   ├── loader.py                  # Streaming sharded safetensors FP8 loader
│   │   ├── registry.py                # Model architecture registry
│   │   └── layers/                    # FP8BlockLinear / MHC4ResidualNorm / KDAAttention / DSAAttention / GLM5MoE / MTPDraftHead
│   ├── memory/                        # DSAKVPool / KDAStatePool / HybridRadixCache / RequestPageTable / HiCacheManager
│   ├── runtime/                       # Request / Scheduler / OverlapExecutor / MTPSpecRunner / CudaGraphRunner / ModelRunner / TPWorker
│   ├── distributed/                   # TP/DP process groups + LightOps AllReduce bridge
│   └── ipc/protocol.py                # Compact Frontend <-> Engine IPC protocol
└── tests/
    └── test_engine_framework.py       # Topology, HybridRadix, Chunked Prefill scheduler, and IPC tests
```

## Quick Start

```bash
pip install -e ".[dev]"
pytest
```
