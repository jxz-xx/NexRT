# Hardware & Topology Requirements

All four backends in NexRT v0.4.0 target **NVIDIA Hopper (`sm_90a`, compute capability 9.0)** with high-bandwidth NVLink/NVSwitch interconnect and **NVLS multicast** support.

## Quick Probe

```bash
python3 tools/check_hardware.py
```

## Per-Model Hardware Matrix

| Model | Min GPUs | TP | Target GPU Family | Min VRAM / GPU | NVLink / NVLS | Multi-Node IB |
| --- | ---: | ---: | --- | ---: | --- | --- |
| `nex_n2_5_pro` | 8 | 8 | H100 / H200 SXM | 80 GiB | Required | Not required |
| `qwen3_5_35b_a3b` | 2 | 2 | H100 / H200 SXM | 80 GiB | Required | Not required |
| `deepseek_v4_flash` | 8 | 8 | H200 SXM | 141 GiB | Required | Not required |
| `deepseek_v4_1_flash` | 8 | 8 | H200 SXM | 141 GiB | Required | Required only for multi-node PD (single-node tests need no IB) |

## CUDA & System Notes

- **NVCC / CUDA Toolkit:** CUDA 12.9+ required (13.0 recommended). Ensure `nvcc` and `nvidia-smi` are in `PATH`, and `libcuda.so` is discoverable by the linker (`LIBRARY_PATH`).
- **CUDA IPC (for `deepseek_v4_flash` live weight sharing):** PyTorch's native allocator must disable expandable segments (`PYTORCH_ALLOC_CONF=backend:native,expandable_segments:False`), and processes must share a host-local directory (`NEXRT_IPC_DIR`, `umask 077`).
- **Shared Memory & Locked Memory (containers):** Launch containers with `--ipc=host --ulimit memlock=-1 --ulimit stack=67108864`.
- **Single-node vs. Multi-node PD (`deepseek_v4_1_flash`):** Mooncake GPUDirect RDMA uses InfiniBand (`mlx5_*`) across nodes; single-node regression tests (`tests/test_*.py`) and `TRANSFER_BACKEND=fake` HTTP smoke tests run without IB or Mooncake.
- **Mooncake on CUDA 13 containers:** If `libcudart.so.12` is absent, install `nvidia-cuda-runtime-cu12`; the `deepseek_v4_1_flash` launch scripts auto-detect it and prepend it to `LD_LIBRARY_PATH`.
- **Lower-SM Hopper SKUs (H20 / H100 PCIe):** Cooperative attention launches assume sufficient resident SM capacity for the full grid and are currently qualified on full SXM Hopper devices.
