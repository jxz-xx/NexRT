# Nex-N2.5-Pro (FP8, 8×H100/H200, TP=8)

Whole-step and whole-round CUDA Graph decode kernels and SGLang prefill handoff primitives for **Nex-N2.5-Pro** FP8 on **8×NVIDIA H100 or H200 (TP=8, SM90a)**.

Integrate the decode kernels and `sglang_prefill/` handoff primitives inside SGLang, or run the offline state-extraction and GPU verification scripts below.

## Supported Modes

- **1-batch autoregressive decoding (`BS=1`)**
- **MTP speculative decoding (`M=4`)**
- **DFlash speculative decoding (`M=8`)**
- **Context parallelism (`CP`)** across 1K–256K input lengths

![Nex-N2.5-Pro decode throughput on 8×H100 with and without context parallelism](../../../assets/nex-n2.5-pro-performance.png)

Speculative throughput assumes the average acceptance length (`AL`, output tokens committed per round) shown in the chart.

## Hardware & Software Requirements

- **Hardware:** 8×NVIDIA H100 or H200 (SM90a) with TP=8, NVLink/NVSwitch, and NVLS multicast support.
- **Software:** Linux, Bash 4+, CUDA Toolkit 12.9+, Python 3.10+, PyTorch 2.6+, and `safetensors`.
- **Prefill integration:** Upstream **SGLang 0.5.15** (for prefill handoff / state extraction and DFlash target feature capture), `transformers>=4.45`, `tokenizers>=0.20`, and `numpy>=1.24`.

Ensure `nvcc` and `nvidia-smi` are on `PATH`, runtime CUDA libraries are on `LD_LIBRARY_PATH`, and `libcuda.so` is resolvable via `LIBRARY_PATH`.

## Checkpoint Preparation

Prepare checkpoints locally (NexRT does not download weights automatically):

| Environment Variable | Contents |
| --- | --- |
| `NEXRT_MODEL_DIR` | Nex-N2.5-Pro FP8 checkpoint in Hugging Face layout (`config.json`, sharded safetensors with `model.safetensors.index.json`, tokenizer, and chat template). Weights are FP8 with 128×128 block scales (`*.weight_scale_inv`). |
| `NEXRT_MTP_MODEL_DIR` (MTP only) | Same layout with the model's `mtp.*` tensors listed in `model.safetensors.index.json` (may be the target checkpoint itself). Read by `tools/extract_layers.py --mtp-src`. |
| `NEXRT_DFLASH_DIR` (DFlash only) | DFlash draft checkpoint: `config.json` with `dflash_config` plus one BF16 `model.safetensors`. Fixed geometry is validated at boot (`dflash/config.py`). |
| `NEXRT_LAYERS_DIR` | Output directory of `tools/extract_layers.py`: auxiliary CP attention layers and, with `--mtp-src`, `mtp.safetensors` (~8 GB). Pass `--full` when generating offline standalone decode fixtures. |

From the repository root:

```bash
export NEXRT_PYTHON=/path/to/python
export NEXRT_MODEL_DIR=/path/to/nex_n2_5_pro
export NEXRT_LAYERS_DIR=/path/to/nexrt-auxiliary-weights

# Prepare CP attention auxiliary weights (add --mtp-src for MTP M=4; add --full for offline state tests):
"$NEXRT_PYTHON" tools/extract_layers.py \
    --src "$NEXRT_MODEL_DIR" \
    --dst "$NEXRT_LAYERS_DIR"
```

## Quick Start & Verification

### 1. Preflight Check

```bash
.claude/skills/run-nexrt/scripts/preflight.sh --python "$NEXRT_PYTHON"
```

### 2. Verify Live SGLang Weight Aliasing (TP=8)

```bash
"$NEXRT_PYTHON" -m torch.distributed.run --standalone --nproc-per-node=8 \
    -m nexrt.models.nex_n2_5_pro.sglang_prefill.verify_weight_share
```

### 3. Extract SGLang Prefill State & Run Complete-Graph Decode Gates

```bash
# Extract per-rank TP=8 KV/GDN prefill state via SGLang ModelRunner:
"$NEXRT_PYTHON" -m torch.distributed.run --standalone --nproc-per-node=8 \
    -m nexrt.models.nex_n2_5_pro.sglang_prefill.extract_state \
    --L 8192 --out /tmp/nexrt_prefill_8192

# BS=1 whole-step CUDA Graph parity & timing (eager == graph):
NEXRT_NLAYERS=60 NEXRT_MOE_RAW=1 \
"$NEXRT_PYTHON" -m torch.distributed.run --standalone --nproc-per-node=8 \
    -m nexrt.models.nex_n2_5_pro.decode_engine --graph --greedy --steps 32

# M=8 verify smoke gate:
NEXRT_NLAYERS=60 NEXRT_MOE_RAW=1 \
"$NEXRT_PYTHON" -m torch.distributed.run --standalone --nproc-per-node=8 \
    -m nexrt.models.nex_n2_5_pro.tests.test_m8_smoke \
    --state-dir /tmp/nexrt_prefill_8192

# MTP M=4 golden E2E gate:
NEXRT_NLAYERS=60 NEXRT_MOE_RAW=1 \
"$NEXRT_PYTHON" -m torch.distributed.run --standalone --nproc-per-node=8 \
    -m nexrt.models.nex_n2_5_pro.tests.test_mtp_e2e_golden \
    --state-dir /tmp/nexrt_prefill_8192 --rounds 24

# DFlash M=8 complete-round smoke gate (requires NEXRT_DFLASH_DIR):
export NEXRT_DFLASH_DIR=/path/to/dflash-checkpoint
NEXRT_NLAYERS=60 NEXRT_MOE_RAW=1 \
"$NEXRT_PYTHON" -m torch.distributed.run --standalone --nproc-per-node=8 \
    -m nexrt.models.nex_n2_5_pro.tests.test_dflash_smoke \
    --state-dir /tmp/nexrt_prefill_8192

# Deterministic repeatability check (mode: bs1 | mtp | dflash):
NEXRT_NLAYERS=60 NEXRT_MOE_RAW=1 \
"$NEXRT_PYTHON" -m torch.distributed.run --standalone --nproc-per-node=8 \
    -m nexrt.models.nex_n2_5_pro.tests.test_decode_determinism \
    --mode dflash --state-dir /tmp/nexrt_prefill_8192
```

### 4. CPU-Only Unit Tests

```bash
"$NEXRT_PYTHON" -m pytest -q \
    nexrt/models/nex_n2_5_pro/tests/test_package_imports.py \
    nexrt/models/nex_n2_5_pro/tests/test_batch_gemm_naming.py \
    nexrt/models/nex_n2_5_pro/tests/test_kernel_build.py \
    nexrt/models/nex_n2_5_pro/tests/test_process_supervisor.py
```

## Additional Documentation

- [SGLang prefill handoff primitives](sglang_prefill/BRIDGE.md)
- [DFlash speculative decoding](dflash/README.md)
- [MTP speculative decoding](mtp/README.md)
- [Decode determinism guarantees](DETERMINISM.md)

## Known Limitations

- Single-request (`BS=1`) decode kernel library per TP=8 group; SGLang owns prefill, scheduling, and HTTP serving.
- Lower-SM Hopper variants (e.g., H20 or H100 PCIe) may require split non-cooperative attention launch if the cooperative grid exceeds resident SM capacity.
