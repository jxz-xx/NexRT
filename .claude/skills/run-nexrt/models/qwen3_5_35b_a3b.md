# Runbook: `qwen3_5_35b_a3b` (2×H100/H200, TP=2, BF16)

Full documentation: [nexrt/models/qwen3_5_35b_a3b/README.md](../../../../nexrt/models/qwen3_5_35b_a3b/README.md)

## Prerequisites

- 2×H100 or 2×H200 SXM (`sm_90a`, NVLink + NVLS; select via `CUDA_VISIBLE_DEVICES=0,1` on larger nodes)
- CUDA Toolkit 12.9+ (13.0 tested), PyTorch with `torch.distributed._symmetric_memory`, `safetensors`, `transformers`
- BF16 Hugging Face checkpoint `Qwen/Qwen3.5-35B-A3B` (quantized checkpoints are rejected)
- **No SGLang server is required** for standalone `DecodeEngine` verification.

## 1. Standalone Smoke Generation

```bash
export NEXRT_MODEL_DIR=/path/to/Qwen3.5-35B-A3B

torchrun --standalone --nproc_per_node=2 \
    -m nexrt.models.qwen3_5_35b_a3b.decode_engine \
    --chat --prompt "What is the capital of France?" --steps 64
```

**PASS criterion:** Both ranks compile `sm_90a` kernels cleanly into `build/sm90a/`, capture the step CUDA Graph, and emit coherent greedy text (`Paris`) with exit code `0`.

## 2. Determinism & Step Benchmark

```bash
torchrun --standalone --nproc_per_node=2 \
    -m nexrt.models.qwen3_5_35b_a3b.tests.determinism

torchrun --standalone --nproc_per_node=2 \
    -m nexrt.models.qwen3_5_35b_a3b.tests.bench_step
```

## 3. Optional SGLang Pool Verification

If testing in-place decoding against SGLang's weights and memory pools (`sgl_engine.py`, `sgl_b2`–`sgl_b4`, `sgl_mtp.py`), see the `Decoding in SGLang's own memory pools` section of `nexrt/models/qwen3_5_35b_a3b/README.md`.
