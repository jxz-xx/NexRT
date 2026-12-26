# Architecture Overview

NexRT is a **low-latency CUDA kernel library and reference implementation** for small-batch autoregressive and speculative decoding (`BS=1..4`). It **does not implement prefill** and is not intended to be a standalone production inference server. Instead, NexRT attaches to **SGLang** as a specialized low-latency decode branch: SGLang owns prefill, continuous-batching scheduling, KV lifecycle, and HTTP serving, while NexRT executes small-batch decode rounds via whole-round CUDA Graphs.

## Scope and Non-Goals

- **In scope:** Model-specific CUDA C++ decode kernels, zero-host-node CUDA Graph capture/replay, thin SGLang weight/KV sharing adapters, non-invasive SGLang launchers, and correctness/latency verification tests.
- **Out of scope:** Prefill kernels, custom HTTP/socket servers, request routers/proxies, general continuous-batching schedulers, auth/telemetry stacks, and high-concurrency (`BS > 4`) throughput paths. Live serving always runs through SGLang directly.

## Core Design Principles

1. **Whole-step / whole-round zero-host-node CUDA Graphs**
   - Every decode step (or complete speculative round: draft → Markov/DFlash proposals → target verify → full-vocabulary head → sampling/acceptance → EOS → KV/state commit) is captured into a **single CUDA Graph per rank** with **zero host callback nodes** and zero mid-round CPU synchronization.
   - Control words, accepted token buffers, sequence lengths, and sticky device error flags reside in fixed device addresses so graph replays require no re-capture across turns or varying context lengths.

2. **Model-specific, decoupled CUDA C++ backends**
   - Each backend under `nexrt/models/<model>/` owns its geometry constants, weight layouts, launch heuristics, and compiled `.so` artifacts.
   - Similar math across models does **not** trigger shared generic kernels; each operator site retains a single verified champion tuned for exact tile geometry, register budget (zero spills), and numerical rounding boundaries.

3. **Programmatic Dependent Launch (PDL) & NVLS Low-Latency Collectives**
   - Hopper (`sm_90a`) kernels overlap producer epilogues with consumer prologues via `cudaLaunchAttributeProgrammaticStreamSerialization` (`griddepcontrol.launch_dependents` / `griddepcontrol.wait`).
   - Tensor-parallel reductions use symmetric NVLink/NVLS low-latency inboxes and hardware `multimem` multicast instead of host-orchestrated NCCL launches inside the hot path.

4. **Zero-copy interoperability with SGLang**
   - Depending on the backend, NexRT interacts with SGLang through one of three clean boundaries:
     - **In-process prefill handoff primitives** (`nex_n2_5_pro`): SGLang prefills and appends KV/GDN state directly into NexRT pools via `sglang_prefill/bridge.py` (`SglangExt` weight aliasing), with no standalone HTTP server.
     - **In-place pool / CUDA IPC sharing** (`qwen3_5_35b_a3b`, `deepseek_v4_flash`): Borrows SGLang's live weights (including Humming W4A16 routed experts) and/or KV pools directly on GPU with zero duplicate weight loading.
     - **Multi-node PD disaggregation** (`deepseek_v4_1_flash`): Reuses unmodified upstream SGLang's `--disaggregation-mode decode` control plane with zero SGLang model weights loaded, optional 1/8 Rail-Striped IB RDMA + NVSwitch4 multicast, and on-GPU `KVLayout.V4` → NVFP4 conversion.

5. **Runtime JIT compilation from source**
   - No pre-built `.so` or `.cubin` binaries are shipped in Git.
   - Build helpers hash CUDA sources, headers, `nvcc` version, and compile flags into content-keyed libraries using `fcntl` file locks to prevent concurrent TP-rank compilation races.
