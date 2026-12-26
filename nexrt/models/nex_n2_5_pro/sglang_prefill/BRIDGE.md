# SGLang Prefill Handoff Primitives

`nexrt/models/nex_n2_5_pro/sglang_prefill/` provides the low-level library primitives used to pair **SGLang prefill** with **NexRT whole-step / whole-round CUDA Graph decode** on **8×NVIDIA H100 or H200 (TP=8)**.

NexRT does not ship a standalone HTTP or socket server. Call these primitives directly from your SGLang worker integration (co-located in the same 8 TP ranks), or use `extract_state.py` to capture offline per-rank prefill states for kernel testing.

## Modules

| Module | Responsibility |
| --- | --- |
| `bridge.py` | SGLang `ServerArgs` helper, chunked-prefill driver, and CUDA `Handoff` append/finalize/gather/scatter driver backed by `kernels/util/nex_n2_5_pro_bridge_handoff_ctypes.cu`. |
| `bridge_dflash.py` | Chunked target-feature prefill and live handoff for DFlash block-8 decoding. |
| `sglang_dflash.py` | SGLang-native DFlash draft prompt-context prefill helper. |
| `sglang_mtp.py` | SGLang-native MTP draft prompt-context prefill helper. |
| `ext_weights.py` | Zero-copy tensor aliasing (`SglangExt`) adapting live SGLang TP=8 weights to NexRT block inputs. |
| `weight_loading.py` | SGLang FP8 weight loading wrapper with scale-name alias normalization and mmap prefetch. |
| `extract_state.py` | Offline SGLang `ModelRunner` prefill state extractor (per-rank TP=8 KV + GDN states up to 256K). |
| `verify_weight_share.py` | Bit-exact verification that NexRT aliases SGLang's live loaded TP=8 weight slices without duplicate copies. |
| `process_supervisor.py` | Validates single-node `torchrun` TP=8 environment variables (`LOCAL_RANK`, `RANK`, `WORLD_SIZE`, `LOCAL_WORLD_SIZE`). |

## Weight Sharing & Context Parallelism

- Standard TP=8 decode layers read SGLang's live GPU weight tensors directly via `ext_weights.SglangExt` with no duplicate weight copy.
- Long-context CP full-attention layers (`S >= 48K`) and optional MTP draft weights are loaded from `NEXRT_LAYERS_DIR` prepared once with `tools/extract_layers.py`. See [../README.md](../README.md) for checkpoint layout and verification commands.

## Verification & Timing

- See [../../../../docs/benchmarking.md](../../../../docs/benchmarking.md) for the repository measurement methodology.
- See [../DETERMINISM.md](../DETERMINISM.md) for repeatability guarantees from prefill handoff onward.
