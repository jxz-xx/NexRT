SGLang code extracted from commit `3fa242f27c5e6caca28ccd2538f2043eec654740` (Apache-2.0).

`route_math.cuh` retains the SM90 router scoring arithmetic from
`python/sglang/kernels/jit/csrc/moe/route_warp.cuh`; host bindings and unrelated code were removed and CUDA qualifiers made standalone.

`topk_impl.cuh` adapts the non-cluster device algorithm from
`python/sglang/kernels/jit/include/sgl_kernel/deepseek_v4/topk_impl.cuh`
(original SHA256 `b119bd919594653241308e5530aa45b444669d16a2b3db2dc39e9acdc5237129`),
with includes replaced by `topk_compat.cuh`, mode fixed to 2, and cluster code omitted.
Signed-zero tie comparisons use ordered FP32 keys, matching FlashInfer's
deterministic smaller-index contract for finite input scores.
The upstream wrapper credits these references:
- https://github.com/vllm-project/vllm/blob/a8c6ee9b787d273916206a29b77feebadb80c368/csrc/persistent_topk.cuh
- https://github.com/flashinfer-ai/flashinfer/blob/c2b4db2b1a84448d802f0e6ac445243312bd6a4c/include/flashinfer/topk.cuh
