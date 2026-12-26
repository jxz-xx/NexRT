# Troubleshooting

## Environment & JIT Compilation

- **`nvcc` not found / wrong version:** Add CUDA Toolkit `bin/` (`>= 12.9`, **13.0 recommended** for zero spills on `deepseek_v4_flash`) to `PATH` and verify with `nvcc --version`.
- **`humming-kernels` import check fails:** The PyPI distribution `humming-kernels` exposes Python module `humming` (use `import humming` or `importlib.metadata.version("humming-kernels")`).
- **`cannot find -lcuda` during `nvcc` link:** Add the driver library directory containing `libcuda.so` (or stub `libcuda.so`) to `LIBRARY_PATH` and `LD_LIBRARY_PATH`.
- **Slow first run:** Custom `sm_90a` CUDA kernels JIT-compile on first use (several minutes once). Point `NEXRT_BUILD_DIR` to fast node-local storage rather than a slow network filesystem.
- **Module import errors (`No module named 'nexrt'`):** Run commands from the repository root with `PYTHONPATH=.` or install editable via `pip install --no-build-isolation --no-deps -e .`.

## Multi-GPU, NVLS, & RDMA

- **TP worker / NVLS failures:** Ensure all visible GPUs (`CUDA_VISIBLE_DEVICES`) are identical Hopper (`sm_90a`) GPUs connected via NVLink/NVSwitch with `--ipc=host --ulimit memlock=-1 --ulimit stack=67108864` in containers.
- **CUDA IPC errors (`deepseek_v4_flash`):** Ensure `PYTORCH_ALLOC_CONF=backend:native,expandable_segments:False` is set and `NEXRT_IPC_DIR` points to a fresh, non-existent node-local directory (`umask 077`). On single-node runs, a `CUDA_ERROR_NOT_PERMITTED` warning for FABRIC handles is benign when PyTorch/SGLang falls back to POSIX file descriptors.
- **HTTP `503` / `ProxyError` during local SGLang warmup:** Environments with `HTTP_PROXY`/`HTTPS_PROXY` can hijack `127.0.0.1` probes; export `NO_PROXY="localhost,127.0.0.1${NO_PROXY:+,$NO_PROXY}"` (and lowercase `no_proxy`).
- **HTTP `503` from `sglang-router` after restarting Decode (`deepseek_v4_1_flash`):** Restart `sglang-router` (or wait for its circuit breaker to clear) once the Decode node's `/health` returns `200`.
- **`libcudart.so.12` missing for Mooncake on CUDA 13 containers (`deepseek_v4_1_flash`):** Run `pip install nvidia-cuda-runtime-cu12`; the launch scripts auto-detect and prepend it to `LD_LIBRARY_PATH`.
- **PD disaggregation mismatch (`deepseek_v4_1_flash`):** Confirm `RAIL_STRIPED_PD`, `VERIFY_WIDTH`, `TRANSFER_BACKEND`, and `SGLANG_RAGGED_VERIFY_MODE=static` match on both Prefill and Decode nodes, and verify all IB devices (`mlx5_*`) report `PORT_ACTIVE`.

## Verification Failures

- **Check sticky device status and token alignment** using the same prompt and seed; never explain away a numerical mismatch as rounding without inspecting per-layer metrics.
- **Clean up lingering processes:** Confirm `nvidia-smi` shows free memory across all GPUs before starting the next distributed run.
