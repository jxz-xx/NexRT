# Runbook: `deepseek_v4_1_flash` (8×H200, TP=8, MXFP4/FP8)

Full documentation: [nexrt/models/deepseek_v4_1_flash/README.md](../../../../nexrt/models/deepseek_v4_1_flash/README.md)

## Prerequisites

- Single-node validation: `1 × 8×H200 SXM` (`sm_90a`, 141 GiB/GPU, NVSwitch4; **no IB needed**)
- Multi-node PD disaggregation: `N+1 × 8×H200 SXM` + InfiniBand/RoCE (`mooncake-transfer-engine==0.3.14`, `sglang-router==0.3.2`)
- Unmodified upstream SGLang pinned at commit **`c9784ff0aa`**
- On CUDA 13.x containers lacking `libcudart.so.12`: `pip install nvidia-cuda-runtime-cu12`
- Checkpoint: `DeepSeek-V4.1-Flash-1017`

## 1. Single-Node Verification Suite (Bundled Fixtures, No IB)

```bash
export NEXRT_DSV41_CKPT_DIR=/path/to/DeepSeek-V4.1-Flash-1017
export NEXRT_BUILD_DIR=/tmp/dsv41-sm90a-build

python3 -m torch.distributed.run --standalone --nproc_per_node=8 \
    -m nexrt.models.deepseek_v4_1_flash.tests.test_wave8_and_deploy

python3 -m torch.distributed.run --standalone --nproc_per_node=8 \
    -m nexrt.models.deepseek_v4_1_flash.tests.test_dynamic_batcher

python3 -m torch.distributed.run --standalone --nproc_per_node=8 \
    -m nexrt.models.deepseek_v4_1_flash.tests.test_pd_overlap_and_striped

python3 -m torch.distributed.run --standalone --nproc_per_node=8 \
    -m nexrt.models.deepseek_v4_1_flash.tests.test_tree_verify
```

**PASS criterion:** All four distributed test suites exit `0` with `0` CUDA Graph host nodes, `0` `0xFF` poison mismatches on Rail-Striped 1/8 checks, and `64/64` token parity against `tests/fixtures/sglang_ref_64.json`.

## 2. Optional Single-Node Fake-PD HTTP Smoke

```bash
MODEL_PATH="$NEXRT_DSV41_CKPT_DIR" \
DSV41_ALLOW_FAKE_PD=1 TRANSFER_BACKEND=fake \
CONTEXT_LENGTH=12288 MAX_TOTAL_TOKENS=40960 MEM_FRACTION=0.15 \
bash nexrt/models/deepseek_v4_1_flash/scripts/start_pd_decode_dsv41.sh
```

Verify `curl -fsS http://127.0.0.1:30001/health`, then stop the process.

## 3. Optional Multi-Node PD End-to-End Check

Launch Prefill (`scripts/start_pd_prefill_sglang.sh`), Decode (`scripts/start_pd_decode_dsv41.sh`), and Router (`scripts/start_pd_router.sh`), matching `RAIL_STRIPED_PD` on both sides (if restarting Decode alone, restart Router afterwards to clear its circuit breaker), then run:

```bash
python3 -m nexrt.models.deepseek_v4_1_flash.tests.verify_pd_e2e \
    --url http://<ROUTER_IP>:8000 --batches 1 2 4 --trials 3 --long-ctx 32769 57345
```

Note: benchmark throughput targets in `README.md` are **post-TTFT aggregate decode tok/s** (`AggDecode`, excluding prefill TTFT), with `--max-new-tokens 256` for 8K batches and `--long-max-new-tokens 128` for `--long-ctx`. Pass `DSV41_PROFILE_PD=1` on Prefill and Decode to log per-request RDMA page counts and `PD PROF` bubble timings; check `$NEXRT_BUILD_DIR/lib*.ptxas.log` for `nvcc -Xptxas=-v` spill reports.
