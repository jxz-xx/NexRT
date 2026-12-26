# Agent Guide for Testing and Working with NexRT

This repository is strictly **English-only**. NexRT is a **low-latency decode kernel library** that attaches to **SGLang** as a specialized decode branch (no prefill and no custom HTTP servers; live serving launches SGLang directly). Do not add standalone servers, proxies, schedulers, or unrelated boilerplate. Follow this workflow when cloning NexRT onto a GPU host to validate supported models.

## 1. Probe Hardware and Environment

Run from the repository root before compiling or loading any weights:

```bash
python3 tools/check_hardware.py --json
```

This reports visible GPUs, compute capability (`sm_90a`), per-GPU VRAM, `nvcc`, Python/PyTorch/SGLang versions, and the list of models in `docs/support-matrix.json` whose GPU count and compute capability match the host.

## 2. Run CPU-Only Hygiene and Unit Checks

```bash
python3 tools/check_repo_hygiene.py
python3 -m compileall -q nexrt tools
```

If `pytest` is installed, run the pure-CPU tests for `nex_n2_5_pro` (listed in `nexrt/models/nex_n2_5_pro/README.md`).

## 3. Select and Test a Model

Read the model-specific runbook under `.claude/skills/run-nexrt/models/<model>.md` and the full `nexrt/models/<model>/README.md`:

| Model Slug | Min Hardware | Runbook |
| --- | --- | --- |
| `nex_n2_5_pro` | 8×H100 or 8×H200 (`TP=8`, NVLS) | `.claude/skills/run-nexrt/models/nex_n2_5_pro.md` |
| `qwen3_5_35b_a3b` | 2×H100 or 2×H200 (`TP=2`, NVLS) | `.claude/skills/run-nexrt/models/qwen3_5_35b_a3b.md` |
| `deepseek_v4_flash` | 8×H200 (`TP=8`, NVLS) | `.claude/skills/run-nexrt/models/deepseek_v4_flash.md` |
| `deepseek_v4_1_flash` | 8×H200 (`TP=8`, NVLS) | `.claude/skills/run-nexrt/models/deepseek_v4_1_flash.md` |

## 4. Verification Discipline

- **First run compiles CUDA kernels:** Allow several minutes on a cold cache. Place JIT build caches (`NEXRT_BUILD_DIR`) on fast node-local storage, never committed into Git.
- **Check exact `PASS` criteria:** Do not ignore non-zero device status words, numerical gate failures, register spills, or CUDA Graph host nodes.
- **Do not modify production kernels during validation** unless diagnosing and explicitly requested to fix a failure.
- **Keep timing methodology honest:** Separate cold/warm L2, fixed-AL kernel timing vs. natural-AL wall-clock throughput, and prefill/import overhead vs. decode round replay. See `docs/benchmarking.md`.
- **Clean up background servers** and temporary IPC directories when finished.
