# DeepSeek-V4-Flash (MXFP4/FP8, 8×H200, TP=8)

Whole-round, zero-host-node **DSpark** speculative decoding backend for **DeepSeek-V4-Flash-0731** on **8×NVIDIA H200 SXM (TP=8, SM90a)** covering small-batch serving regimes (**`BS=1..4`**, verify widths **`M=4, 6, 8`**).

Each decode round runs inside a single captured CUDA Graph per rank: `3` parallel MTP draft layers → persistent Markov proposer & confidence head → `43` target trunk layers (`2` SWA-only, `21` CSA4, `20` HCA128) → full-vocabulary BF16 LM head → sampling / acceptance / EOS → target & draft KV/ring cache commit.

## Key Features

- **Zero-copy CUDA IPC weight sharing with SGLang (`reproduce/sglang_owner.py`, `reproduce/ipc_bank.py`):** Shares 100% of resident Humming W4A16 routed experts (`18.33 GiB/GPU`, 1,472 allocations) and non-routed parameters (`2.29 GiB/GPU`, 1,569 tensors/rank) over CUDA IPC — zero `safetensors` disk reads at attach time when sharing a live SGLang owner.
- **Zero-host-copy on-GPU KV bridge (`kv_bridge.py`, `kernels/kv_bridge.cuh`):** Imports SGLang's live paged V4 KV rings (`43` target + `3` draft layers), compressed CSA4/HCA128 blocks, indexer keys, and `CompressStatePool` into NexRT slot `0..3` directly over CUDA IPC (`121–165 µs` at 1K–8K, `379 µs` at 64K; `0.0` max abs diff).
- **Dynamic 1 ↔ 4 slot scheduling (`active_pair.py`):** Compact 15-mask surviving-subbatch CUDA Graphs (`BS=4 → 3 → 2 → 1`) with fused pack/finish kernels, supporting greedy, stochastic, and mixed greedy/stochastic subbatches without inactive-slot cache mutation.
- **Causal-tree verification (`BS=1/2, M=8`):** Tri-modal confidence-gated causal tree verification (`Linear-8 / 6+1+1 / 6+2`) in `kernels/markov_m8.cu` and `kernels/attention_m8.cu` with zero register spills and bit-exact greedy parity.
- **Shared-cache adaptive width (`adaptive_dspark.py`):** `AdaptiveDSpark` shares a single set of target and draft KV caches across co-resident `M ∈ {4, 6, 8}` CUDA Graphs and switches width in-graph with zero extra KV memory and zero cross-width copies.
- **Long-context support (up to 256K):** `CP=8` distributed sparse indexer for long prefixes (`>= 131K`), 4-warpgroup `HGMMA` hierarchical attention (`HcaAttentionTma` / `PlannedHcaAttention`), and `128 B`-coalesced `multimem.st` NVLS multicast communication.

## Hardware & Software Requirements

- **Hardware:** 8×NVIDIA H200 SXM (SM90a, 141 GiB/GPU) with NVLink/NVSwitch and NVLS multicast.
- **Software:** Linux, Bash 4+, CUDA Toolkit 12.9+ (**CUDA 13.0 / `nvcc` 13.0.88 recommended** for zero register spills; CUDA 12.9 can emit minor `ExpertL2` spills), Python 3.10+ (tested with 3.12), PyTorch (tested with 2.10–2.14, native allocator with `expandable_segments:False` for CUDA IPC handles), `safetensors`.
- **SGLang (for prefill, fixture capture, and live Humming weight/KV IPC):** An SGLang build supporting `DeepSeek-V4-Flash-0731` with `--speculative-algorithm DSPARK`, `--moe-runner-backend humming` (`humming-kernels==0.1.18`, imported in Python as `humming`), `flashinfer-python==0.7.4` (with SM90a JIT cache), and `sglang-kernel==0.4.11` (live owner verified against SGLang `f61c3b51f5`). *Pin the capture stack when regenerating exact reference fixtures, as near-tie greedy tokens can shift across SGLang / FlashInfer patch versions.*

## Checkpoint & Environment Variables

| Environment Variable | Purpose |
| --- | --- |
| `NEXRT_DSV4_CKPT_DIR` | Path to the `DeepSeek-V4-Flash-0731` Hugging Face checkpoint (48 sharded safetensors, MXFP4 routed experts + FP8 dense weights + UE8M0 scales). Falls back to `NEXRT_MODEL_DIR`. |
| `NEXRT_BUILD_DIR` | Writable node-local directory for content-keyed SM90a `.so` JIT builds and `*.build.json` spill-audit logs (`cuda_build.py` captures `nvcc -Xptxas=-v` stderr into the JSON `"stderr"` field rather than printing it to stdout; defaults to `kernels/build_ctypes/`). |
| `NEXRT_IPC_DIR` | Fresh (non-existent) node-local directory shared between the SGLang weight/KV owner process and NexRT workers (`serve.sh` creates it with `umask 077` and refuses to reuse an existing path). |
| `NEXRT_FIXTURES` | Root directory for captured SGLang reference fixtures (`b<BS>/m<M>/...`; `serve_reference.sh` requires `b<BS>/m<M>` not to exist yet). |
| `NEXRT_OUT` | Fresh output directory for benchmark and validation logs (`serve.sh` refuses to start if `events-m<M>` already exists inside `NEXRT_OUT`). |
| `NEXRT_DSV4_EVIDENCE` | Optional path to a recorded baseline JSON/JSON.GZ archive if comparing trajectory SHA-256 digests in `reproduce/bench_nexrt.py`. |

## Quick Start

All commands run from the repository root on an idle 8×H200 node.

### 1. Capture Reference Fixtures (for Correctness Gates)

Start the deterministic SGLang reference capture server for a shape `(BS, M)` (for example `BS=1, M=6`):

```bash
export NEXRT_DSV4_CKPT_DIR=/path/to/DeepSeek-V4-Flash-0731
export NEXRT_FIXTURES=/tmp/nexrt-dsv4-fixtures
export NEXRT_BUILD_DIR=/tmp/nexrt-dsv4-build

bash nexrt/models/deepseek_v4_flash/reproduce/serve_reference.sh 1 6 8k
```

In a second terminal, send the bundled 8K prompt request once the capture server listens on `127.0.0.1:31884`:

```bash
python3 -m nexrt.models.deepseek_v4_flash.reproduce.request_fixture 1 6
```

### 2. Start the Live SGLang Weight & KV Owner (CUDA IPC)

```bash
export NEXRT_OUT=/tmp/nexrt-dsv4-owner
export NEXRT_EXPORT_WEIGHTS=1
export NEXRT_IPC_DIR=/tmp/nexrt-dsv4-ipc

bash nexrt/models/deepseek_v4_flash/reproduce/serve.sh 6 1 8k
```

> **Note:** `PYTORCH_ALLOC_CONF=backend:native,expandable_segments:False` is required for CUDA IPC export and is configured automatically by `reproduce/serve.sh`.

### 3. Run Correctness Gates

Single-request (`BS=1`) natural-acceptance DSpark check against a captured fixture:

```bash
OMP_NUM_THREADS=1 NCCL_GRAPH_MIXING_SUPPORT=0 \
torchrun --standalone --nproc-per-node=8 \
    -m nexrt.models.deepseek_v4_flash.tools.check_dspark \
    --fixture "$NEXRT_FIXTURES/b1/m6/dsv4-dspark-fixture-8192" \
    --rows 6 --check-cache-state \
    --output /tmp/nexrt-dsv4-check-b1m6
```

Batched (`BS=2..4`) natural-acceptance check:

```bash
OMP_NUM_THREADS=1 NCCL_GRAPH_MIXING_SUPPORT=0 \
torchrun --standalone --nproc-per-node=8 \
    -m nexrt.models.deepseek_v4_flash.tools.check_batch2 \
    --contexts 8192 8192 --reference "$NEXRT_FIXTURES/b2/m6" \
    --rows 6 --check-cache-state \
    --output /tmp/nexrt-dsv4-check-b2m6
```

Or run the full `BS=1..4 × M={4,6}` sweep once all eight fixtures are captured:

```bash
bash nexrt/models/deepseek_v4_flash/reproduce/natural.sh
```

### 4. Benchmark Co-Resident Fixed-AL Rounds

`reproduce/bench_nexrt.py` requires `NEXRT_FIXTURES`, `NEXRT_IPC_DIR`, and `NEXRT_OUT` (writes `$NEXRT_OUT/final-trajectory.json`). Passing `--bs1-prefix 8192` sweeps **both** `(1, 4)` and `(1, 6)` (requires both `b1/m4` and `b1/m6` fixtures); omitting `--bs1-prefix` sweeps all 8 shapes `BS=1..4 × M={4,6}` (requires all 8 fixtures).

```bash
OMP_NUM_THREADS=1 NCCL_GRAPH_MIXING_SUPPORT=0 \
NEXRT_OUT=/tmp/nexrt-dsv4-bench \
torchrun --standalone --nproc-per-node=8 \
    -m nexrt.models.deepseek_v4_flash.reproduce.bench_nexrt \
    --bs1-prefix 8192
```

In `final-trajectory.json`, `summary["(b, m)"]["median_us"]` records warm `TP=8` rank-MAX median round time in **microseconds** (divide by `1000` for ms); cold-L2 per-rank windows live in `ranks[r]["cold"]["(b, m)"]` (take per-window `max` across all 8 ranks, then median across windows).

## Verification Criteria

- **Numerical contract vs. deterministic SGLang reference:** `relative L2 <= 0.01`, `max_abs / ref_peak <= 0.04` (measured across `BS=1..4 × M={4,6}`: max `relL2 = 5.45e-4`, max `peak = 6.10e-3`).
- **Discrete parity:** Exact match on draft proposals, target argmax, acceptance counts, emitted tokens, EOS flags, and committed KV/ring cache state across all 8 TP ranks.
- **Graph hygiene:** `0` CUDA Graph host nodes per captured round; `0` register spill stores/loads across SM90a `ptxas` builds on CUDA 13.0.88 (inspect `"stderr"` in `$NEXRT_BUILD_DIR/*.build.json`; note that `ExpertL1` for `rows ∈ {4, 6, 8}` reports an `8-byte` thread-local stack frame for `float values[2]` in `ActivateShared` with `0` spill stores and `0` spill loads).

## Measured Baseline (8×H200 SXM, TP=8, 8K Prefix, Fixed AL=4)

Co-resident round latency (`TP=8` rank-MAX median, Wave 10, `0` host nodes):

| Shape `(BS, M)` | Compute Rows | Warm / Cold (ms) | Steady tok/s (`AL=4`) | Speedup vs. Fastest SGLang | CUDA Graph Nodes |
| --- | ---: | ---: | ---: | ---: | ---: |
| `(1, 4)` | 4 | `3.948 / 3.887` | 1,013 | `+61.7% – +74.3%` | 886 |
| `(1, 6)` *(default)* | 6 | `4.137 / 4.107` | 967 | `+64.3% – +87.9%` | 886 |
| `(1, 8)` *(opt-in)* | 8 | `4.370 / 4.331` | 915 | Opt-in high-AL width | 907 |
| `(2, 4)` | 8 | `4.414 / 4.352` | 1,813 | `+58.1% – +62.7%` | 907 |
| `(2, 6)` | 12 | `5.317 / 5.219` | 1,505 | `+49.1% – +54.5%` | 907 |
| `(2, 8)` *(opt-in)* | 16 | `5.713 / 5.520` | 1,400 | Opt-in high-AL width | 907 |
| `(3, 4)` | 12 | `5.357 / 5.272` | 2,240 | `+44.4% – +48.1%` | 907 |
| `(3, 6)` | 18 | `6.755 / 6.522` | 1,776 | `+29.3% – +40.2%` | 907 |
| `(4, 4)` | 16 | `5.851 / 5.571` | 2,734 | `+33.1% – +44.3%` | 907 |
| `(4, 6)` | 24 | `7.329 / 7.254` | 2,183 | `+34.7% – +37.3%` | 907 |

*Note: Fixed-AL numbers measure device CUDA Graph speed only; prefill and KV import are timed separately. `Steady tok/s (AL=4)` is computed from **warm** round latency (`4000 * BS / warm_ms`). Opt-in `M=8` shapes `(1, 8)` and `(2, 8)` are not swept by `reproduce/bench_nexrt.py` (which benchmarks `M ∈ {4, 6}`).*

## Third-Party Components

`kernels/vendor/sglang/` includes standalone CUDA router and deterministic top-k headers extracted from [SGLang](https://github.com/sgl-project/sglang) (Apache-2.0). See `kernels/vendor/sglang/README.md` and `kernels/vendor/sglang/LICENSE` for exact provenance.

## Known Limitations

- Targets `DeepSeek-V4-Flash-0731` only (for `DeepSeek-V4.1-Flash-1017`, use `nexrt/models/deepseek_v4_1_flash/`).
- Scoped strictly to `BS <= 4`, `TP=8` on SM90a (`8×H200`); `BS > 4`, `TP=4`, grammar constraints, logit bias, and repetition penalties are out of scope.
- Relies on SGLang for prefill and live weight/KV ownership (`reproduce/serve.sh` and `reproduce/serve_reference.sh` prepend `localhost,127.0.0.1` to `NO_PROXY`/`no_proxy` so local warmup probes bypass HTTP proxies; on single-node IPC runs, `CUDA_ERROR_NOT_PERMITTED` for FABRIC handles falls back to POSIX file descriptors).
- In `reproduce/bench_long.py`, default capacity `max_position = min(262400, max(contexts) + 512)` enables `CP=8` starting at `131072`-token prefixes, while the shared `BS=4/M=6` HCA plan allocates at capacity `>= 262144`.
