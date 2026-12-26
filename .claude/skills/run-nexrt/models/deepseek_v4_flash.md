# Runbook: `deepseek_v4_flash` (8×H200, TP=8, MXFP4/FP8)

Full documentation: [nexrt/models/deepseek_v4_flash/README.md](../../../../nexrt/models/deepseek_v4_flash/README.md)

## Prerequisites

- 8×H200 SXM (`sm_90a`, 141 GiB/GPU, NVLink/NVSwitch + NVLS)
- CUDA Toolkit 12.9+ (13.0 tested), Python 3.12, PyTorch with native allocator (`expandable_segments:False` for CUDA IPC), `safetensors`
- SGLang with `DeepSeek-V4-Flash-0731` DSPARK + Humming W4A16 backend (`--moe-runner-backend humming`)
- Checkpoint: `DeepSeek-V4-Flash-0731` (48 sharded safetensors)

## 1. Capture an 8K Deterministic Reference Fixture (`BS=1, M=6`)

```bash
export NEXRT_DSV4_CKPT_DIR=/path/to/DeepSeek-V4-Flash-0731
export NEXRT_FIXTURES=/tmp/nexrt-dsv4-fixtures
export NEXRT_BUILD_DIR=/tmp/nexrt-dsv4-build

# Terminal 1 (wait until 127.0.0.1:31884 listens):
bash nexrt/models/deepseek_v4_flash/reproduce/serve_reference.sh 1 6 8k

# Terminal 2:
python3 -m nexrt.models.deepseek_v4_flash.reproduce.request_fixture 1 6
# Stop Terminal 1 once capture finishes.
```

## 2. Start Live SGLang Weight & KV Owner (CUDA IPC)

```bash
export NEXRT_OUT=/tmp/nexrt-dsv4-owner
export NEXRT_EXPORT_WEIGHTS=1
export NEXRT_IPC_DIR=/tmp/nexrt-dsv4-ipc

# Run in background / separate terminal until listening on 127.0.0.1:31885:
bash nexrt/models/deepseek_v4_flash/reproduce/serve.sh 6 1 8k
```

## 3. Run Natural-Acceptance Correctness Gate

```bash
OMP_NUM_THREADS=1 NCCL_GRAPH_MIXING_SUPPORT=0 \
torchrun --standalone --nproc-per-node=8 \
    -m nexrt.models.deepseek_v4_flash.tools.check_dspark \
    --fixture "$NEXRT_FIXTURES/b1/m6/dsv4-dspark-fixture-8192" \
    --rows 6 --check-cache-state \
    --output /tmp/nexrt-dsv4-check-b1m6
```

**PASS criterion:** Exit code `0`, `relL2 <= 0.01`, `max_abs / ref_peak <= 0.04`, exact proposal/argmax/acceptance/emitted token & committed cache match across all 8 ranks, `0` graph host nodes, and `0` register spills across `"stderr"` in `$NEXRT_BUILD_DIR/*.build.json`.

Note: `serve_reference.sh` requires `$NEXRT_FIXTURES/b<BS>/m<M>` not to exist yet, and `serve.sh` requires `$NEXRT_IPC_DIR` and `$NEXRT_OUT/events-m<M>` not to exist yet. For co-resident fixed-`AL=4` timing (`reproduce/bench_nexrt.py`), `--bs1-prefix 8192` requires both `b1/m4` and `b1/m6` fixtures (omitting it requires all 8 `BS=1..4 × M={4,6}` fixtures); opt-in `M=8` rows in `README.md` are outside `bench_nexrt.py`. Set `PYTHON` / `TORCHRUN` if overriding default `python3` / `torchrun`.

## 4. Cleanup

Stop the SGLang owner server and delete `$NEXRT_IPC_DIR`.
