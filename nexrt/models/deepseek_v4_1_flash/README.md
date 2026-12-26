# DeepSeek-V4.1-Flash (MXFP4/FP8, 8×H200, TP=8)

Whole-round, zero-host-node **DSpark** speculative decoding backend for **DeepSeek-V4.1-Flash-1017** on **8×NVIDIA H200 SXM (TP=8, SM90a)** supporting both **multi-node Prefill/Decode (PD) disaggregation** with **unmodified upstream SGLang** and **single-node co-located / standalone verification** for **`BS=1..4`**.

## Key Features

- **Zero SGLang weights on PD Decode (`launch_pd_decode.py`):** Reuses unmodified upstream SGLang (`--disaggregation-mode decode`) control plane (HTTP `/generate`, `/v1/completions`, `/v1/chat/completions`, streaming SSE, SGLang Router, `MooncakeKVManager` / `NixlKVManager` bootstrap, and RDMA landing KV pool) while skipping `74.5 GiB/GPU` of SGLang model weights.
- **Zero-sync async overlap scheduling (`ENABLE_OVERLAP=1`):** Default 4-slot ping-pong GPU output ring eliminates steady-state Python scheduling bubbles (`0.00–0.06 ms`).
- **Rail-Striped 1/8 RDMA + NVSwitch4 multicast (`launch_pd_prefill.py`, `pd_disagg.py`):** Non-invasive prefill wrapper hooks `CommonKVSender._prepare_send_indices` without modifying SGLang source, reducing cross-node IB RDMA traffic by ~8×; decode broadcasts stripes over hardware `multimem.st.u64` (`NvlsStripedKvBroadcaster`). Optional `DSV41_VERIFY_STRIPED_POISON=1` fills non-local pages with `0xFF` to audit stripe isolation.
- **Full-vocabulary Best-First Markov Tree-Verify (`DSV41_TREE_MODE=1`):** Single-stage 129,280-vocab `DraftMarkovBeamTreeKernel` (`DSV41_TREE_WIDTH=6|8`) keeping SGLang's `speculative_num_draft_tokens=6` wire protocol unchanged.
- **Wave 11 SM90a kernel suite (`engine.py`, `kernels/*.cu`):**
  - `40` target layers + `3` draft layers + Engram tables (`L1`/`L14`) + mHC (`Ozaki-2` BF16 WGMMA `HcMixFusedOz2`)
  - Native SM90 Cluster DSM `TpLlNvls5120Fused` and single-CTA 320-thread `TpLlNvls5120Fused1Cta320` (`rows >= 20`)
  - Fused `wq_b`+RoPE64 / `wo_a`+Quant32, fence-free 45-CTA `SharedW13`, MXFP4 `ExpertL1/L2`
  - `IndexQPrepareBf16`, zero-LDC `prmt.b32` FP4 unpack, 512-thread `SelectTop512`, `ldmatrix.x4.trans` `SparseAttnSplit32`
  - On-GPU `KVLayout.V4` (584 B/tok) → native NVFP4 (288 B/tok) conversion (`kv_bridge_v41.cu`)
  - Automatic `CP=8` NVSwitch4 distributed indexer when `max_seq_len > 16384` (up to 256K)
  - Zero register spills and zero CUDA Graph host nodes across all `BS=1..4` shapes
- **Single-node co-located mode (`sglang_ipc_owner_v41.py`):** Zero-copy CUDA VMM `POSIX_FD` sharing of SGLang's `23.61 GiB/GPU` Engram tables plus CUDA IPC KV pools.

## Architecture (Multi-Prefill → Single-Decode PD)

```text
                +----------------------------------------------+
                |   SGLang Router (--pd-disaggregation)        |
                |   /generate, /v1/completions, /v1/chat/...   |
                +------+-------------------------------+-------+
                       | bootstrap_host/port/room      |
          +------------v------------+     +------------v------------+
          | Prefill P0 .. P_{k-1}   |     | Decode D0 (8xH200)      |
          | Unmodified SGLang H200  |     | launch_pd_decode.py     |
          | --disaggregation-mode   |     | * 0 GiB SGLang weights  |
          |   prefill               |     | * SGLang landing KV pool|
          |                         |     |   (16/16 KVArgs match)  |
          | Mooncake / NIXL RDMA ---+---->|       | KvBridgeV41     |
          |  6 V4.1 state groups    |     |       v (0.35-1.86 ms)  |
          +-------------------------+     | BS=1..4 0-host-node     |
                                          | CUDA Graphs             |
                                          | (4.53-7.30 ms/round)    |
                                          +-------------------------+
```

The six V4.1 state groups transferred natively via SGLang Mooncake/NIXL (`16/16` matching `KVArgs`):

1. 40 target SWA KV layers (`state_type=swa`, `KVLayout.V4`, 584 B/tok, last 128 tokens valid)
2. 3 draft SWA KV layers + `request_row` (`swa_valid_from`)
3. 4 compressed KV groups (`L2/L8/L14` ratio-2 + `L20` ratio-1, converted on GPU to 288 B/slot NVFP4)
4. 4 MXFP4 indexer K groups (68 B/slot, bit-exact)
5. 3 ratio-2 pending compression states (`state_type=c128_state`, active on odd sequence lengths)
6. First token (`aux_data`) and 3-token Engram history (recovered from `origin_input_ids[-3:]`)

## Hardware & Software Requirements

- **Hardware:**
  - Decode node: `1 × 8×NVIDIA H200 SXM` (141 GiB/GPU, NVSwitch4, SM90a). Multi-node PD additionally requires `8×400 Gbps` InfiniBand/RoCE.
  - Prefill node(s) (optional, for PD mode): `N × 8×H200` running unmodified SGLang.
- **Software (verified baseline):**
  - Python 3.12, PyTorch with CUDA 12.8 / 13.0 (`nvcc -arch=sm_90a`), `safetensors`
  - Unmodified upstream [SGLang](https://github.com/sgl-project/sglang) pinned at commit **`c9784ff0aa`** (includes DSV4.1 DSpark PD support)
  - Verified with `humming-kernels==0.1.18` and `flashinfer-python==0.7.4` (upstream SGLang's `pyproject.toml` may pin `0.7.5.post1`; install SGLang with `--no-deps` when reusing compatible prebuilt FlashInfer wheels)
  - For PD disaggregation: `mooncake-transfer-engine==0.3.14`, `sglang-router==0.3.2`
  - On CUDA 13.x containers lacking `libcudart.so.12`, install `nvidia-cuda-runtime-cu12` (the launch scripts auto-detect and prepend it to `LD_LIBRARY_PATH`).

```bash
git clone https://github.com/sgl-project/sglang.git /opt/sglang
git -C /opt/sglang checkout c9784ff0aa
pip install --no-build-isolation --no-deps -e /opt/sglang/python
pip install mooncake-transfer-engine==0.3.14 sglang-router==0.3.2
# CUDA 13.x images only (for Mooncake libcudart.so.12):
pip install nvidia-cuda-runtime-cu12
```

## Environment Variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `NEXRT_DSV41_CKPT_DIR` / `MODEL_PATH` | *(required)* | Path to the `DeepSeek-V4.1-Flash-1017` Hugging Face checkpoint (falls back to `NEXRT_MODEL_DIR`). |
| `NEXRT_BUILD_DIR` | `/tmp/dsv41-sm90a-build` | Writable node-local cache for compiled SM90a `.so` libraries and `lib*.ptxas.log` spill-audit logs (`cuda_build.py` captures successful `nvcc -Xptxas=-v` stderr into these files). |
| `ENABLE_OVERLAP` | `1` | `1` = zero-sync async overlap schedule; `0` = synchronous fallback. |
| `RAIL_STRIPED_PD` | `0` | `1` = 1/8 IB RDMA + NVSwitch4 multicast (must match between Prefill and Decode). |
| `DSV41_VERIFY_STRIPED_POISON` | `0` | `1` = poison non-local KV pages with `0xFF` to verify stripe isolation. |
| `DSV41_PROFILE_PD` | `0` | `1` = log per-request Rail-Striped RDMA page counts on Prefill and `PD PROF` scheduling-bubble timings on Decode (rank 0). |
| `TREE_MODE` / `DSV41_TREE_MODE` | `1` | `1` = Best-First Markov Tree-Verify; `0` = linear verify. |
| `TREE_WIDTH` / `DSV41_TREE_WIDTH` | `6` | Tree verify width: `6` (BS=1..4) or `8` (BS=1..3 `N=8`, BS=4 `N=6`). |
| `CONTEXT_LENGTH` | `32768` | Maximum sequence length up to `262144` (auto-enables `CP=8` indexer above `16384`). |
| `MAX_BS` | `4` | Maximum concurrent decode batch size (`1..4`). |

## Quick Start

### Option A: Single-Node Regression & Fake-PD Smoke (No IB / Mooncake Needed)

Bundled lightweight prompts and a 64-token SGLang reference live in `tests/fixtures/`. From the repository root on a single `8×H200` node:

```bash
export NEXRT_DSV41_CKPT_DIR=/path/to/DeepSeek-V4.1-Flash-1017
export NEXRT_BUILD_DIR=/tmp/dsv41-sm90a-build

# 1. CP8 256K indexer bit-exact check + KV bridge & NVSwitch4 broadcast (8K / 256K)
python3 -m torch.distributed.run --standalone --nproc_per_node=8 \
    -m nexrt.models.deepseek_v4_1_flash.tests.test_wave8_and_deploy

# 2. DynamicDecodeBatcher (BS=1 -> BS=2 -> retire/compact -> BS=1) + 0-host-node audit
python3 -m torch.distributed.run --standalone --nproc_per_node=8 \
    -m nexrt.models.deepseek_v4_1_flash.tests.test_dynamic_batcher

# 3. Zero-sync async overlap + Rail-Striped 1/8 (0xFF non-local page poison + 64/64 parity)
python3 -m torch.distributed.run --standalone --nproc_per_node=8 \
    -m nexrt.models.deepseek_v4_1_flash.tests.test_pd_overlap_and_striped

# 4. Best-First Markov Tree-Verify (BS=1..4, N=6/N=8 cross-width overlap + 64/64 parity)
python3 -m torch.distributed.run --standalone --nproc_per_node=8 \
    -m nexrt.models.deepseek_v4_1_flash.tests.test_tree_verify
```

Single-node HTTP smoke with the `fake` transfer backend (verifies `/generate`, `/v1/completions`, SSE, and dynamic `BS=1..4` without IB):

```bash
MODEL_PATH="$NEXRT_DSV41_CKPT_DIR" \
DSV41_ALLOW_FAKE_PD=1 TRANSFER_BACKEND=fake \
CONTEXT_LENGTH=12288 MAX_TOTAL_TOKENS=40960 MEM_FRACTION=0.15 \
bash nexrt/models/deepseek_v4_1_flash/scripts/start_pd_decode_dsv41.sh
```

### Option B: Multi-Node PD Disaggregation (N×Prefill → 1×Decode)

1. **On each Prefill node (`8×H200`):**

   ```bash
   MODEL_PATH=/path/to/DeepSeek-V4.1-Flash-1017 \
   RAIL_STRIPED_PD=1 \
   IB_DEVICE='{"0":"mlx5_0","1":"mlx5_1","2":"mlx5_2","3":"mlx5_3","4":"mlx5_4","5":"mlx5_5","6":"mlx5_6","7":"mlx5_7"}' \
   CONTEXT_LENGTH=65536 VERIFY_WIDTH=6 \
   PORT=30000 BOOTSTRAP_PORT=8998 \
   bash nexrt/models/deepseek_v4_1_flash/scripts/start_pd_prefill_sglang.sh
   ```

2. **On the Decode node (`8×H200`):**

   ```bash
   MODEL_PATH=/path/to/DeepSeek-V4.1-Flash-1017 \
   RAIL_STRIPED_PD=1 ENABLE_OVERLAP=1 TREE_MODE=1 TREE_WIDTH=6 \
   IB_DEVICE='{"0":"mlx5_0","1":"mlx5_1","2":"mlx5_2","3":"mlx5_3","4":"mlx5_4","5":"mlx5_5","6":"mlx5_6","7":"mlx5_7"}' \
   CONTEXT_LENGTH=65536 MAX_TOTAL_TOKENS=131072 VERIFY_WIDTH=6 MAX_BS=4 MEM_FRACTION=0.20 \
   PORT=30001 \
   bash nexrt/models/deepseek_v4_1_flash/scripts/start_pd_decode_dsv41.sh
   ```

   *(Adjust `IB_DEVICE` to match your host's `nvidia-smi topo -m` PCIe-PIX NIC mapping, or leave unset for auto-discovery. For 256K long-context runs, set `CONTEXT_LENGTH=262144`, `MAX_TOTAL_TOKENS=327680`, and `MEM_FRACTION=0.35`.)*

3. **Launch SGLang Router:**

   ```bash
   PREFILL_URLS="http://<PREFILL_0_IP>:30000" \
   PREFILL_BOOTSTRAP_PORTS="8998" \
   DECODE_URL="http://<DECODE_IP>:30001" \
   PORT=8000 \
   bash nexrt/models/deepseek_v4_1_flash/scripts/start_pd_router.sh
   ```

   *(If you restart Decode alone while keeping `sglang-router` alive, restart `sglang-router` — or wait for its circuit breaker to reset — once Decode `/health` returns `200`; otherwise the router may return HTTP `503`.)*

4. **End-to-end verification:**

   ```bash
   python3 -m nexrt.models.deepseek_v4_1_flash.tests.verify_pd_e2e \
       --url http://<ROUTER_IP>:8000 \
       --batches 1 2 4 \
       --trials 3 \
       --long-ctx 32769 57345
   ```

   *(8K fixed-budget runs default to `--max-new-tokens 256`; `--long-ctx` runs default to `--long-max-new-tokens 128`. Add `--strict-sync-sse` when running against a deterministic Prefill backend.)*

   Or send a quick OpenAI-compatible streaming request (set `"model"` to the `id` returned by `GET /v1/models`, which defaults to `MODEL_PATH` unless `--served-model-name` is passed):

   ```bash
   curl -fsS http://<ROUTER_IP>:8000/health
   curl -sN http://<ROUTER_IP>:8000/v1/chat/completions \
       -H "Content-Type: application/json" \
       -d '{
           "model": "DeepSeek-V4.1-Flash-1017",
           "messages": [{"role": "user", "content": "Compute 123 * 456 step by step."}],
           "max_tokens": 256, "temperature": 0, "top_k": 1,
           "stream": true, "stream_options": {"include_usage": true}
       }'
   ```

## Measured Baseline (8×H200 SXM, TP=8, Wave 11)

- **Kernel round latency (8K realistic KV, fixed AL=4, `0` host nodes, `0` spills; `tests/bench_tp8_v41.py` benchmarks Linear mode by default, warm L2 or `--cold-l2`):**
  - `BS=1`: `Linear M=6` **`4.537 ms`**, `Tree N=6` **`4.539 ms`**, `Tree N=8` **`4.849 ms`**
  - `BS=2`: **`5.502 ms`**
  - `BS=3`: `Tree N=6` **`6.253 ms`**
  - `BS=4`: **`6.741 ms`** (`2,373.7 tok/s`, **1.83× vs. SGLang**)
- **7-scenario real acceptance (after `L39 t_taps[2]` fix):**
  - `BS=1`: `Linear M=6` `AL=3.190` (`714.6 tok/s`), `Tree N=6` `AL=3.408` (`755.7 tok/s`, code/long-doc peak `1,031–1,040 tok/s`), `Tree N=8` `AL=3.584` (`757.1 tok/s`)
  - `BS=2`: `1,314.3` (`Tree N=6`) / `1,353.5 tok/s` (`Tree N=8`)
- **Dual-node `2 × 8×H200` + `8×400 Gbps` IB post-TTFT aggregate decode throughput via SGLang Router** (`AggDecode = (completion_tokens - BS) / max(decode_ms)`, **excluding prefill TTFT**; measured with `verify_pd_e2e.py --trials 3`):
  - 8K fixed `256`-token output budget (`--max-new-tokens 256`):
    - `BS=1`: **`886.5 tok/s`** (`0.00 ms` scheduling bubble)
    - `BS=2`: **`1,505.2 tok/s`** (`0.00 ms` scheduling bubble)
    - `BS=4`: **`2,474.3 tok/s`** (peak **`2,523.7 tok/s`**, `0.06 ms` bubble)
  - Rail-Striped 1/8 RDMA single-request (`BS=1`) odd long-context (`--long-max-new-tokens 128`): verified at `8K` (`8.00×` page reduction), `32769` (`7.59×`, **`1,076.2 tok/s`** post-TTFT decode), and `57345` (`7.76×`, **`1,030.2 tok/s`** post-TTFT decode) with `0xFF` non-local page poisoning and `64/64` token parity.

*(Set `DSV41_PROFILE_PD=1` on both Prefill and Decode to print per-request RDMA page counts and `PD PROF` scheduling-bubble timings.)*

## Known Limitations

- **Sampling:** Currently greedy-only (`temperature=0, top_k=1`); stochastic sampling, logprobs, and grammar constraints are not yet wired into this backend.
- **Batch size & width:** Supports `MAX_BS <= 4` and static `VERIFY_WIDTH ∈ {4, 6}` (default `6`).
- **Numerical note:** Compressed KV is quantized on ingest from SGLang's FP8 `KVLayout.V4` to native NVFP4 (`2.03×` lower bandwidth). Under greedy decoding, long prefixes typically stay bit-identical to SGLang for 50–136+ tokens; occasional divergence on near-tie logits is expected.
- **Upstream SGLang prefill determinism:** On unmodified SGLang `c9784ff0aa`, `moe_align_block_size` atomic block ordering paired with Humming MoE Stream-K BF16 reduction can introduce minor BF16 rounding differences across separate greedy prefill calls, occasionally changing wording between non-streaming and SSE requests while keeping the result valid. `verify_pd_e2e.py` logs a warning by default and gates strict text equality behind `--strict-sync-sse`.
- **Unit parity test:** `tests/test_unit_parity.py` requires setting `DSV41_OFFICIAL_REF_DIR` to an external official reference implementation if run locally (not bundled in this repository).
