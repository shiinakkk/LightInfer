# LightInfer

Lightweight, zero-bubble LLM inference engine paired with **LightOps**, targeting **GLM-5.3-Flash (320B-A18B, FP8, 34×KDA + 11×DSA + 4-stream mHC + MTP)** on **NVIDIA B300** (primary: single-node `TP=4`, scalable to `2×TP4 DP` and `TP=8 + HiCache`).

## Architecture Highlights
- **Strict Op Decoupling**: Calls only `lightops.ops.*` + pre-allocated `lightops.Workspace`. Zero inline CUDA/Triton/TileLang kernels inside the engine.
- **Native Hybrid Memory**: Unified `HybridRadixCache` coordinating 11-layer DSA Paged FP8 KV + 34-layer KDA Recurrent/Checkpoint State Pool + ReplaySSM Ring Buffers.
- **Zero-Bubble Overlap + Dual CUDA Graph**: 1-step ahead CPU/GPU overlap scheduler, full Decode CUDA Graph (`bs <= 32`, including 5-step MTP + ReplaySSM), and Breakable Prefill CUDA Graph (`tokens <= 8192`).
- **Clean Frontend IPC**: Decoupled `ipc/protocol.py` supporting lightweight Python FastAPI now and drop-in Rust `tokio/axum` Prefix-Aware Router later.

## Quick Start
```bash
pip install -e ".[dev]"
pytest
```
