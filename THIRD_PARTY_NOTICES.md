# Third-Party Notices

This repository includes unmodified or adapted source files from the following
open-source projects. Each component retains its original copyright notice and
license in its respective directory.

## SGLang

- **Location:** `nexrt/models/deepseek_v4_flash/kernels/vendor/sglang/`
- **Files:** `route_math.cuh`, `topk_compat.cuh`, `topk_impl.cuh`, `README.md`, `LICENSE`
- **Upstream repository:** https://github.com/sgl-project/sglang
- **Upstream commit:** `3fa242f27c5e6caca28ccd2538f2043eec654740`
- **License:** Apache License 2.0 (see `nexrt/models/deepseek_v4_flash/kernels/vendor/sglang/LICENSE`)
- **Modifications:** Host bindings and unrelated headers removed; CUDA qualifiers made standalone; `topk_impl.cuh` adapted to fixed mode 2 without cluster paths. Upstream references deterministic top-k designs from [vLLM](https://github.com/vllm-project/vllm) and [FlashInfer](https://github.com/flashinfer-ai/flashinfer) (both Apache-2.0).
