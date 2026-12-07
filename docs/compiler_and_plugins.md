# LightInfer Declarative Model Compiler & Microkernel Plugin Design

> **Goal**: Differentiate `LightInfer` from imperative frameworks (vLLM / SGLang) and rigid black-box compilers (TRT-LLM AutoDeploy / TVM) by combining **low-code declarative model onboarding with 0-GPU static verification** AND **surgical fine-grained extensibility via Python plugins** for frontier techniques (`HiSparse`, `ReplaySSM`, `Block Verification`, `MTP`).

---

## 1. Progressive Disclosure: Three Levels of Control

| User Tier | Use Case | What the Developer Writes |
| :--- | :--- | :--- |
| **Level 1: Model Onboarding** | Onboard a new architecture / checkpoint (GLM, DeepSeek, Qwen, LLaMA) | ~100-line declarative **Macro-IR Model Spec** (+ pure PyTorch `reference` op in `LightOps` if a novel math op exists). Zero engine code touched. |
| **Level 2: Frontier Systems / Algo Research** | Implement **`HiSparse`**, **`ReplaySSM`**, **`BV` (Block Verify)**, **`MTP`**, custom overlap/eviction | Standalone **Plugin `.py` file** (`--plugins my_plugin.py`) implementing 1–2 orthogonal microkernel protocols + stateless kernels in `LightOps`. Zero core engine forks. |
| **Level 3: Edit the generated forward** | Inspect or tune the Python calls for a model | `python -m lightinfer.export_forward` saves the same three phase functions that the runner compiles. Repeated layers share a loop body; `--unroll-layers` prints every layer separately. |

---

## 2. Declarative Macro-IR Model Compiler

### 2.1 Core Rule: `LightOps` is the Exclusive Target ISA
- Every compiled graph node lowers strictly to `lightops.ops.*` (including `embedding`, `bf16_gemm`, `lm_head`, and any custom model-specific op registered in `LightOps`).
- Novel exotic ops (e.g., 4-stream Sinkhorn mHC) start Day-0 as a ~30-line `backends/reference/` PyTorch op in `LightOps`; upgrading them later to `TileLang`/`Triton`/`CUDA` speeds up `LightInfer` with **zero changes to the model spec or compiler**.

### 2.2 Compilation Pipeline (4 Passes)

```mermaid
flowchart LR
    SPEC["Declarative Model Spec<br/>(Topology + WeightSpec + StateSpec)"] --> P1
    HF["config.json +<br/>safetensors.index.json"] --> P1

    P1["Pass 1: 0-GPU Static Verifier<br/>100% weight key coverage, dtype/scale,<br/>TP divisibility, symbolic shape check"] --> P2
    P2["Pass 2: Two-Level Lowering &<br/>Deterministic Fusion + User IRPass Plugins"] --> P3
    P3["Pass 3: Multi-Phase Expansion<br/>(prefill / decode / verify)<br/>+ Static Workspace Planning"] --> P4
    P4["Pass 4: Readable Codegen<br/>load_weights.py + forward_{prefill,decode,verify}.py<br/>(+ optional --emit-probes for Golden Diff)"]
```

### 2.3 Automatic Operator Selection (Two-Level Lowering)
Model specs declare **high-level semantic ops** (`Linear`, `Activation`, `RMSNorm`, `Attention`, `MoE`) — never concrete kernel names, quantization calls, or phase branches:

1. **Weight-Driven Quantization Lowering**: Compiler inspects `safetensors.index.json` + `config.json`:
   - No `.weight_scale_inv` (e.g., GLM-5.3-Flash 34L KDA projections) → `lightops.ops.bf16_gemm`.
   - `128×128` FP8 `.weight_scale_inv` (DSA / Dense / MoE) → inserts virtual `fp8_dynamic_quant` + lowers GEMM to `lightops.ops.fp8_block_gemm` (or `fp8_grouped_gemm_*`).
2. **Deterministic Fusion Pass**: Queries `LightOps` registry fusion metadata:
   - `Activation(silu_and_mul, limit=10.0)` + `fp8_dynamic_quant` → `lightops.ops.silu_and_mul_fp8_quant(limit=10.0)`
   - `mhc4_pre` + `RMSNorm` + `fp8_dynamic_quant` → `lightops.ops.mhc4_pre_norm_fp8_quant`
   - `RoPE` + `WritePagedKV` → `lightops.ops.indexer_rope_write_paged_kv`
3. **Multi-Phase Specialization**: Expands one IR into 3 flat execution graphs:
   - `prefill`: `kda_chunk_prefill(emit_checkpoint=True)`, `fp8_grouped_gemm_contiguous`
   - `decode`: `kda_recurrent_decode`, `fp8_grouped_gemm_masked`
   - `verify`: `kda_replayssm_verify`, `fp8_grouped_gemm_masked`
4. **Runtime Backend Selection**: Delegated entirely to `LightOps`'s `b300_sm100.yaml` policy router (`cuda` / `tilelang` / `triton`) at CUDA Graph capture time (zero Python overhead during replay).

### 2.4 0-GPU Static Structure & Weight Verifier (`lightinfer verify-spec`)
Before allocating a single byte of GPU memory or loading 306 GB of weights, Pass 1 validates:
- **Exact Weight Coverage**: Every tensor in `model.safetensors.index.json` is mapped once (zero unmapped keys, zero missing keys).
- **Precision & Scale Integrity**: Every FP8 weight has matching `.weight_scale_inv` with exact `ceil(M/128) × ceil(K/128)` shape.
- **Parallelism Invariants**: All TP-sharded dimensions divide cleanly by `tp_size` and FP8 block alignment (`128`).
- **End-to-End Symbolic Shape Closure**: Propagates `[T, H]`, `[B, S, H]`, and state tensor shapes across all 45 layers + MTP head.

### 2.5 Naming tensors in the generated forward

In a Python model spec, use `g.scope` for the module and `result_name` for the tensor's role:

```python
with g.scope(f"layers.{i}.self_attn"):
    norm = g.rms_norm(hidden, f"model.language_model.layers.{i}.input_layernorm.weight",
                      name=f"l{i}_input_norm", result_name="norm")
```

The default forward uses a Python layer loop when codegen can preserve the data flow of the lowered graph. Attention and MLP have separate sections. TP reductions write back to the input variable when the IR rebinds the same value. The layer-specific IR names, checkpoint keys, phase-specific kernels and cross-layer mHC fusions are preserved. A graph that does not fit the loop is emitted unchanged in its unrolled form.

Generated forwards call `lightops.ops.*` directly alongside model-agnostic runtime helpers in [runtime execution](../lightinfer/runtime/execution.py) (e.g. `symmetric_output_view`, `split_last`, `enter_aux_stream`). There is no model-specific runtime execution module.

To generate the GLM TP4 example, inspect its `PassManager` execution plan, and check it independently (no GPU or checkpoint needed):

```shell
python -m lightinfer.export_forward --tp 4 --output-dir ./glm53_tp4_forward --explain
python -m lightinfer.export_forward --tp 4 --output-dir ./glm53_tp4_forward --check
python -m lightinfer.export_forward --tp 4 --output-dir ./glm53_no_hgemm --disable-fusion horizontal_gemm_fusion
```

`--check` recompiles and compares the exact bytes without writing. To inspect one layer, export to a separate directory with `--unroll-layers` (Python API: `compile_model_spec(spec, cfg, unroll_layers=True)`). In that version the example above produces `layer0_attn_norm` under `# layers.0.self_attn`.

---

## 3. Microkernel Extension API (Standalone `.py` Plugins)

Advanced users attach custom `.py` plugins via `EngineConfig.plugins = ["path/to/plugin.py"]` or CLI `--plugins`. Five orthogonal protocols govern all runtime/compiler extension points:

### 3.1 `StateManager` Protocol (Memory, Prefix Cache, Tiering & Spec Rollback)
```python
class StateManager(Protocol):
    name: str
    def alloc(self, req_id: str, num_tokens: int) -> Any: ...
    def free(self, req_id: str) -> None: ...
    def checkpoint(self, req_id: str, token_pos: int) -> int: ...       # Hooks into RadixCache
    def restore(self, req_id: str, checkpoint_id: int) -> None: ...
    def snapshot_for_spec(self, batch: BatchMeta) -> None: ...          # Hooks into Speculator
    def commit_spec(self, batch: BatchMeta, accept_lens: torch.Tensor) -> None: ...
    def evict_to_tier(self, handle_ids: list[int], ctx: ExecContext) -> None: ...
    def prefetch_from_tier(self, handle_ids: list[int], ctx: ExecContext) -> None: ...
```

### 3.2 `Speculator` Protocol (Speculative Decoding & Verification Algorithms)
```python
class Speculator(Protocol):
    def propose(self, batch: BatchMeta, runner: ModelRunner, ctx: ExecContext) -> DraftPacket: ...
    def verify(self, batch: BatchMeta, draft: DraftPacket, runner: ModelRunner, ctx: ExecContext) -> torch.Tensor: ...
    def accept_and_commit(
        self,
        batch: BatchMeta,
        draft: DraftPacket,
        target_logits: torch.Tensor,
        state_managers: list[StateManager],
        ctx: ExecContext,
    ) -> torch.Tensor: ...  # Device-side accept_lens (zero host sync)
```

### 3.3 `IRPass` Protocol (White-Box Compiler Graph Transforms)
```python
class IRPass(Protocol):
    name: str
    stage: Literal["pre_lower", "post_lower", "post_fuse"]
    def run(self, graph: MacroGraph, cfg: EngineConfig) -> MacroGraph: ...
```

### 3.4 `ExecContext` (Managed Streams, Static Workspace & Graph Breaks)
Passed into all generated `forward_*` methods and plugins:
- Named CUDA streams managed safely by the runtime: `compute_stream`, `comm_stream`, `dma_stream`
- Event helpers for cross-layer overlap (`record_event`, `wait_event`)
- Pre-allocated `lightops.Workspace`
- Explicit `ctx.graph_break(reason=...)` annotation recognized by the Breakable Prefill Graph runner

### 3.5 `SchedulingPolicy` Protocol
Decouples scheduler queues/bookkeeping from policy hooks: `select_admit`, `allocate_chunk_budget`, and `select_eviction_victims` (e.g., attention-score eviction for HiSparse instead of plain LRU).

---

## 4. Blueprint: How Frontier Techniques Plug In Cleanly

| Frontier Technique | Stateless Kernels in `LightOps` | Stateful / Control Logic in `LightInfer` Plugin (`.py`) |
| :--- | :--- | :--- |
| **`HiSparse`** | `hisparse_select_blocks`, `hisparse_sparse_attn`, `hisparse_dma_transfer` | `HiSparseStateManager` (HBM/DRAM block ledger + summaries + staging) + `HiSparseIRPass` (layer `i` compute overlapped with layer `i+1` async prefetch on `ctx.dma_stream`) |
| **`RS (ReplaySSM)`** | `kda_replayssm_verify` | `ReplaySSMStateManager` (short input ring buffer + `commit_spec` pointer commit/rollback) |
| **`BV (Block Verification)`** | `block_verify_accept` | `BlockVerifySpeculator` (joint block acceptance rule broadcasting device-side `accept_lens` to all `StateManager`s) |
| **`MTP` / `DSpark`** | MTP draft ops + `mtp_verify_accept` | `MTPHiddenTapPass` (`IRPass` tapping target hidden states) + `MTPSpeculator` (5-step chain draft state machine) |
| **`TBO` (Two-Batch Overlap)** | Existing `LightOps` compute & comm ops | `MicrobatchOverlapPass` (`IRPass` splitting batch into A/B streams across `compute_stream` & `comm_stream`) |
