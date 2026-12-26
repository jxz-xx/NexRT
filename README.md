<div align="center">

# NexRT

CUDA decode kernel library for small-batch (`BS = 1..4`) LLM inference on NVIDIA Hopper (`sm_90a`) GPUs.

[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-0.4.0-informational.svg)](pyproject.toml)
[![CUDA](https://img.shields.io/badge/CUDA-12.9%2B%20%7C%2013.0-76B900.svg?logo=nvidia&logoColor=white)](docs/hardware-support.md)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?logo=python&logoColor=white)](pyproject.toml)

[Overview](#overview) · [Models](#supported-models) · [Benchmarks](#benchmarks) · [Architecture](#architecture) · [Quick Start](#quick-start) · [Structure](#repository-structure) · [Docs](#documentation)

<br />

<img src="assets/tps_animation.gif" alt="NexRT decode generation demo" width="85%" />

</div>

## Overview

**NexRT** is a CUDA C++ kernel library and reference implementation for low-latency, small-batch (`BS = 1..4`) decoding on NVIDIA Hopper (`sm_90a`) GPUs. It pairs with [SGLang](https://github.com/sgl-project/sglang), which handles prefill, request scheduling, and serving.

- **Whole-round CUDA Graphs:** Each decode step or speculative round executes in a single captured CUDA Graph per TP rank with zero host nodes.
- **Hopper `sm_90a` overlap and collectives:** Uses Programmatic Dependent Launch (`griddepcontrol`) to overlap adjacent kernel epilogues/prologues, and NVLink/NVLS low-latency inboxes with `multimem` multicast for TP reductions.
- **Direct SGLang interop:** Shares GPU weights and KV caches via in-process tensor aliasing, in-place pools / CUDA IPC, or Mooncake/NIXL PD disaggregation.
- **Isolated model backends:** Each directory under `nexrt/models/<model>/` holds model-specific CUDA kernels, Python drivers, and tests, JIT-compiled from source with `nvcc` on first run.

## Supported Models

| Model | Package | Precision | Hardware / TP | Batch Size | Max Context | Decode Modes | SGLang Integration | Guide |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- | :--- | :---: |
| DeepSeek-V4.1-Flash (`1017`) | `nexrt.models.deepseek_v4_1_flash` | MXFP4 routed / FP8 dense | `8×H200` (`TP=8`) | `1..4` | `256K` | DSpark (`M=4/6`), Markov tree (`N=6/8`), Engram, `CP=8` | Unmodified SGLang `c9784ff0aa` PD disaggregation (1/8 IB RDMA) or co-located | [README](nexrt/models/deepseek_v4_1_flash/README.md) |
| DeepSeek-V4-Flash (`0731`) | `nexrt.models.deepseek_v4_flash` | MXFP4 routed / FP8 dense | `8×H200` (`TP=8`) | `1..4` | `256K` | DSpark (`M=4/6/8`), causal tree, `AdaptiveDSpark`, `CP=8` | Live SGLang CUDA IPC weight & paged KV bridge (`KvBridge`) | [README](nexrt/models/deepseek_v4_flash/README.md) |
| Qwen3.5-35B-A3B | `nexrt.models.qwen3_5_35b_a3b` | BF16 | `2×H100/H200` (`TP=2`) | `1..4` | `256K` | AR (`BS=1..4`), MTP (`M=4`), Gumbel-max sampling + logprobs | Standalone `DecodeEngine` (`BS=1`) or SGLang-pool API (`BS=1..4`) | [README](nexrt/models/qwen3_5_35b_a3b/README.md) |
| Nex-N2.5-Pro | `nexrt.models.nex_n2_5_pro` | FP8 (`128×128` block) | `8×H100/H200` (`TP=8`) | `1` | `256K` | AR (`BS=1`), MTP (`M=4`), DFlash (`M=8`), `CP` | In-process SGLang `0.5.15` prefill handoff (`sglang_prefill/`) | [README](nexrt/models/nex_n2_5_pro/README.md) |

Machine-readable metadata is maintained in [docs/support-matrix.json](docs/support-matrix.json).

## Benchmarks

Reference measurements at **8K context** (`TP` rank-MAX medians, `0` CUDA Graph host nodes, excluding prefill; see [docs/benchmarking.md](docs/benchmarking.md)):

| Model | Setup | Metric | `BS=1` | `BS=2` | `BS=4` | Notes |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| DeepSeek-V4.1-Flash | `8×H200`, `TP=8` | Kernel round (`Linear M=6`, fixed `AL=4`) | `4.537 ms` | `5.502 ms` | `6.741 ms` | `2,373.7 tok/s` at `BS=4` (1.83× vs. SGLang) |
| DeepSeek-V4.1-Flash | `2 × 8×H200` + IB (`1P+1D`) | Post-TTFT HTTP decode (`AggDecode`, 256 out tok) | `886.5 tok/s` | `1,505.2 tok/s` | `2,474.3 tok/s` | Peak `2,523.7 tok/s`; `0.00–0.06 ms` bubble |
| DeepSeek-V4-Flash | `8×H200`, `TP=8` | Co-resident round (`M=4`, fixed `AL=4`, warm / cold) | `3.948 / 3.887 ms` | `4.414 / 4.352 ms` | `5.851 / 5.571 ms` | `1,013–2,734 tok/s` warm (+33% to +74% vs. SGLang) |
| DeepSeek-V4-Flash | `8×H200`, `TP=8` | Co-resident round (`M=6`, fixed `AL=4`, warm / cold) | `4.137 / 4.107 ms` | `5.317 / 5.219 ms` | `7.329 / 7.254 ms` | `967–2,183 tok/s` warm (+29% to +88% vs. SGLang) |
| Qwen3.5-35B-A3B | `2×H100`, `TP=2` | SGLang-pool hot step (page-1 KV, BF16) | `1,551.9 µs` | `2,115.0 µs` | `3,089.5 µs` | Standalone `BS=1`: `1,544.9 µs` (`647 tok/s`, 60% HBM3 BW) |

*Fixed-`AL` rows measure CUDA Graph replay latency. `AggDecode` reports `(completion_tokens - BS) / max(decode_ms)` through SGLang Router, excluding prefill TTFT. Full tables, long-context results (`32K–256K`), and natural acceptance rates are in each model's `README.md`.*

<details>
<summary>Nex-N2.5-Pro (8×H100, 1K–256K) throughput chart</summary>

<br />

![Nex-N2.5-Pro decode throughput on 8×H100 with and without context parallelism](assets/nex-n2.5-pro-performance.png)

*Autoregressive (`BS=1`), MTP (`M=4`), and DFlash (`M=8`) decode throughput on `8×H100` (`TP=8`) across 1K–256K contexts, with and without context parallelism (CP). See [nexrt/models/nex_n2_5_pro/README.md](nexrt/models/nex_n2_5_pro/README.md).*

</details>

## Architecture

```mermaid
flowchart TB
    SG["SGLang — Prefill, Scheduler & Serving"]

    SG -->|"In-process aliasing"| M1["nex_n2_5_pro"]
    SG -->|"In-place KV pool"| M2["qwen3_5_35b_a3b"]
    SG -->|"CUDA IPC"| M3["deepseek_v4_flash"]
    SG -->|"1/8 IB RDMA (PD)"| M4["deepseek_v4_1_flash"]

    subgraph Decode["NexRT Decode Engine — Single CUDA Graph per TP Rank (BS = 1..4, sm_90a, 0 host nodes)"]
        direction LR
        S1["1. Embed / Draft Propose"] --> S2["2. Target Layers (PDL + NVLS)"] --> S3["3. LM Head & Verify / Sample"] --> S4["4. KV & State Commit"]
    end

    M1 --> Decode
    M2 --> Decode
    M3 --> Decode
    M4 --> Decode
```

Each model backend captures its own `sm_90a` decode graph per TP rank (step for AR; full round for MTP, DFlash, and DSpark), reading weights and returning committed tokens and KV states through SGLang. `qwen3_5_35b_a3b` also provides a standalone `BS=1` `DecodeEngine`. See [docs/architecture.md](docs/architecture.md).

## Quick Start

### Prerequisites

- **OS:** Linux (`x86_64`), Bash 4+
- **Hardware:** NVIDIA Hopper SXM GPUs (`sm_90a`, H100 / H200) with NVLink/NVSwitch and NVLS multicast ([hardware matrix](docs/hardware-support.md))
- **Toolchain:** CUDA Toolkit `12.9+` (`13.0` recommended), Python `3.10+`, PyTorch `2.6+`, `safetensors>=0.4`
- **Weights:** Local Hugging Face `safetensors` checkpoints (not downloaded automatically)

Per-model SGLang and PD dependencies (`sglang`, `humming-kernels`, `flashinfer-python`, `mooncake-transfer-engine`, `sglang-router`) are documented in each model's `README.md`.

### Setup

```bash
git clone https://github.com/jxz-xx/NexRT.git
cd NexRT

# Inspect visible GPUs, toolchain, and eligible models (--json for scripts)
python3 tools/check_hardware.py

# Editable install from source (CUDA kernels JIT-compile on first run)
python3 -m pip install --no-build-isolation --no-deps -e .

# Optional CPU-only hygiene check
python3 tools/check_repo_hygiene.py
```

### Run by Model

<details open>
<summary><strong>DeepSeek-V4.1-Flash</strong> — 8×H200 single-node tests or 2×8×H200 PD</summary>

```bash
export NEXRT_DSV41_CKPT_DIR=/path/to/DeepSeek-V4.1-Flash-1017
export NEXRT_BUILD_DIR=/tmp/dsv41-sm90a-build

python3 -m torch.distributed.run --standalone --nproc_per_node=8 \
    -m nexrt.models.deepseek_v4_1_flash.tests.test_tree_verify
```

For multi-node PD setup with SGLang (`c9784ff0aa`) and Rail-Striped 1/8 IB RDMA (`scripts/start_pd_{prefill_sglang,decode_dsv41,router}.sh`), see [nexrt/models/deepseek_v4_1_flash/README.md](nexrt/models/deepseek_v4_1_flash/README.md).

</details>

<details>
<summary><strong>DeepSeek-V4-Flash</strong> — 8×H200 TP=8 with SGLang CUDA IPC</summary>

```bash
export NEXRT_DSV4_CKPT_DIR=/path/to/DeepSeek-V4-Flash-0731
export NEXRT_BUILD_DIR=/tmp/nexrt-dsv4-build
export NEXRT_FIXTURES=/tmp/nexrt-dsv4-fixtures
export NEXRT_IPC_DIR=/tmp/nexrt-dsv4-ipc
export NEXRT_OUT=/tmp/nexrt-dsv4-owner

# 1. Start the SGLang weight/KV owner (in background or a separate terminal):
NEXRT_EXPORT_WEIGHTS=1 bash nexrt/models/deepseek_v4_flash/reproduce/serve.sh 6 1 8k

# 2. Run BS=1 M=6 natural-acceptance check against captured fixtures:
OMP_NUM_THREADS=1 NCCL_GRAPH_MIXING_SUPPORT=0 \
torchrun --standalone --nproc-per-node=8 \
    -m nexrt.models.deepseek_v4_flash.tools.check_dspark \
    --fixture "$NEXRT_FIXTURES/b1/m6/dsv4-dspark-fixture-8192" \
    --rows 6 --check-cache-state \
    --output /tmp/nexrt-dsv4-check-b1m6
```

See [nexrt/models/deepseek_v4_flash/README.md](nexrt/models/deepseek_v4_flash/README.md) for fixture capture, `natural.sh`, and `bench_nexrt.py`.

</details>

<details>
<summary><strong>Qwen3.5-35B-A3B</strong> — 2×H100/H200 TP=2 BF16</summary>

```bash
export NEXRT_MODEL_DIR=/path/to/Qwen3.5-35B-A3B

torchrun --standalone --nproc_per_node=2 \
    -m nexrt.models.qwen3_5_35b_a3b.decode_engine \
    --chat --prompt "What is the capital of France?" --steps 64
```

See [nexrt/models/qwen3_5_35b_a3b/README.md](nexrt/models/qwen3_5_35b_a3b/README.md) for SGLang-pool `BS=1..4` and MTP `M=4` APIs.

</details>

<details>
<summary><strong>Nex-N2.5-Pro</strong> — 8×H100/H200 TP=8 FP8</summary>

```bash
export NEXRT_MODEL_DIR=/path/to/nex_n2_5_pro
export NEXRT_LAYERS_DIR=/path/to/nexrt-auxiliary-weights

# Prepare auxiliary CP attention weights (add --mtp-src for MTP M=4):
python3 tools/extract_layers.py --src "$NEXRT_MODEL_DIR" --dst "$NEXRT_LAYERS_DIR"

# Verify SGLang weight aliasing (TP=8):
torchrun --standalone --nproc-per-node=8 \
    -m nexrt.models.nex_n2_5_pro.sglang_prefill.verify_weight_share
```

See [nexrt/models/nex_n2_5_pro/README.md](nexrt/models/nex_n2_5_pro/README.md) for state extraction, `decode_engine`, MTP, and DFlash tests.

</details>

## Repository Structure

```text
NexRT/
├── nexrt/
│   └── models/
│       ├── deepseek_v4_1_flash/    # DeepSeek-V4.1-Flash-1017 MXFP4/FP8 (8×H200, TP=8)
│       ├── deepseek_v4_flash/      # DeepSeek-V4-Flash-0731 MXFP4/FP8 (8×H200, TP=8)
│       ├── qwen3_5_35b_a3b/        # Qwen3.5-35B-A3B BF16 (2×H100/H200, TP=2)
│       └── nex_n2_5_pro/           # Nex-N2.5-Pro FP8 (8×H100/H200, TP=8)
├── docs/                           # Architecture, hardware support, benchmarking, support-matrix.json
├── tools/                          # check_hardware.py, check_repo_hygiene.py, extract_layers.py
├── .claude/skills/run-nexrt/       # Verification runbooks & troubleshooting
└── assets/                         # Demo animation and benchmark figure
```

## Documentation

| Document | Contents |
| :--- | :--- |
| [docs/architecture.md](docs/architecture.md) | Design overview, CUDA Graph contract, PDL/NVLS, and SGLang interfaces |
| [docs/hardware-support.md](docs/hardware-support.md) | GPU, VRAM, NVLink/NVLS, CUDA Toolkit, and container requirements |
| [docs/benchmarking.md](docs/benchmarking.md) | Measurement rules: TP rank-MAX medians, warm/cold L2, fixed-AL vs. natural AL |
| [docs/support-matrix.json](docs/support-matrix.json) | Machine-readable model metadata used by `tools/check_hardware.py` |
| [AGENTS.md](AGENTS.md) | Guide for automated validation on GPU hosts |
| [.claude/skills/run-nexrt/SKILL.md](.claude/skills/run-nexrt/SKILL.md) | Per-model runbooks and [troubleshooting](.claude/skills/run-nexrt/references/troubleshooting.md) |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Coding conventions, Ruff / `clang-format`, and license headers |
| [SECURITY.md](SECURITY.md) | Vulnerability reporting and operational security notes |
| [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) | Provenance and licenses for third-party code under `kernels/vendor/` |

## Contributing

Contributions should be written in English. See [CONTRIBUTING.md](CONTRIBUTING.md) for formatting and repository conventions. Before opening a PR:

```bash
python3 tools/check_repo_hygiene.py
python3 -m compileall -q nexrt tools
```

## Citation

```bibtex
@software{nexrt2026,
  title   = {NexRT: Low-Latency CUDA Decode Kernel Library},
  author  = {Nex-AGI},
  year    = {2026},
  url     = {https://github.com/jxz-xx/NexRT},
  license = {Apache-2.0}
}
```

## Acknowledgement

We thank the teams behind [SGLang](https://github.com/sgl-project/sglang), [TileRT](https://www.tilert.ai/), [FlashInfer](https://github.com/flashinfer-ai/flashinfer), and [vLLM](https://github.com/vllm-project/vllm), as well as the authors of [*Every Microsecond Matters*](https://arxiv.org/abs/2607.16100), for their open-source work and inspiration.

## License

Apache License 2.0 — see [LICENSE](LICENSE), [NOTICE](NOTICE), and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
