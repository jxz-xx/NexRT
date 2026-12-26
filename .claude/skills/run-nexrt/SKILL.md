---
name: run-nexrt
description: Discover host GPU eligibility, launch, and validate NexRT model backends on supported Hopper GPU hosts; diagnose environment, startup, and verification failures.
---

# Running and Validating NexRT

Use this skill when validating NexRT on a GPU host from a fresh checkout. Run all commands from the repository root.

## Step 1: Probe Hardware and Eligible Models

```bash
python3 tools/check_hardware.py --json
```

Confirm:
- GPU count, family (H100 / H200 SXM), compute capability (`9.0` / `sm_90a`), and VRAM per GPU.
- `nvcc` version (`>= 12.9`, `13.0` recommended) and `nvidia-smi` availability.
- Installed Python packages (`torch`, `safetensors`, `sglang`, and optional `mooncake-transfer-engine` / `sglang-router`).

## Step 2: Run Fast CPU Hygiene Checks

```bash
python3 tools/check_repo_hygiene.py
python3 -m compileall -q nexrt tools
```

## Step 3: Follow the Per-Model Verification Runbook

Select the model that matches your hardware and available local checkpoint:

| Model | Hardware / TP | Precision | Runbook |
| --- | --- | --- | --- |
| **Nex-N2.5-Pro** | 8×H100 or 8×H200 (`TP=8`) | FP8 | [models/nex_n2_5_pro.md](models/nex_n2_5_pro.md) |
| **Qwen3.5-35B-A3B** | 2×H100 or 2×H200 (`TP=2`) | BF16 | [models/qwen3_5_35b_a3b.md](models/qwen3_5_35b_a3b.md) |
| **DeepSeek-V4-Flash (`0731`)** | 8×H200 (`TP=8`) | MXFP4/FP8 | [models/deepseek_v4_flash.md](models/deepseek_v4_flash.md) |
| **DeepSeek-V4.1-Flash (`1017`)** | 8×H200 (`TP=8`) | MXFP4/FP8 | [models/deepseek_v4_1_flash.md](models/deepseek_v4_1_flash.md) |

## General Notes

- **Cold JIT compilation:** First execution compiles custom `sm_90a` CUDA C++ kernels and takes several minutes. Set `NEXRT_BUILD_DIR` to a fast node-local directory (for `deepseek_v4_flash` and `deepseek_v4_1_flash`).
- **Fail-closed verification:** Report exact stdout/stderr, sticky device status, numerical error metrics, and token parity results. Never ignore non-zero status codes or host nodes in captured graphs.
- **Cleanup:** Stop background servers and remove temporary IPC directories when finished.

## References

- [Hardware support](references/hardware-support.md)
- [Troubleshooting](references/troubleshooting.md)
- [Testing and measurements](references/benchmarks.md)
- [Repository support matrix](../../../docs/support-matrix.json)
