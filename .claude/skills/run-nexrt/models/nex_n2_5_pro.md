# Runbook: `nex_n2_5_pro` (8×H100/H200, TP=8, FP8)

Full documentation: [nexrt/models/nex_n2_5_pro/README.md](../../../../nexrt/models/nex_n2_5_pro/README.md)

NexRT does not ship a standalone HTTP server for `nex_n2_5_pro`. Validate the backend using the preflight script, live SGLang weight-aliasing verification, offline SGLang prefill state extraction, and whole-graph decode tests.

## Prerequisites

- 8×H100 or 8×H200 SXM (`sm_90a`, NVLink + NVLS)
- CUDA Toolkit 12.9+, PyTorch 2.6+, `safetensors`, upstream **SGLang 0.5.15**
- Checkpoints: `NEXRT_MODEL_DIR` (FP8 HF layout), optional `NEXRT_MTP_MODEL_DIR` / `NEXRT_DFLASH_DIR`

## 1. Environment & Auxiliary Weights

```bash
export NEXRT_PYTHON="${NEXRT_PYTHON:-$(command -v python3)}"
export NEXRT_MODEL_DIR=/path/to/nex_n2_5_pro
export NEXRT_LAYERS_DIR=/path/to/nexrt-auxiliary-weights

# Prepare CP attention layers once (add --mtp-src "$NEXRT_MTP_MODEL_DIR" for MTP M=4;
# add --full if preparing offline standalone fixtures):
"$NEXRT_PYTHON" tools/extract_layers.py \
    --src "$NEXRT_MODEL_DIR" \
    --dst "$NEXRT_LAYERS_DIR"
```

## 2. Preflight & SGLang Weight-Aliasing Check

```bash
.claude/skills/run-nexrt/scripts/preflight.sh --python "$NEXRT_PYTHON"

"$NEXRT_PYTHON" -m torch.distributed.run --standalone --nproc-per-node=8 \
    -m nexrt.models.nex_n2_5_pro.sglang_prefill.verify_weight_share
```

## 3. Prefill State Extraction & Decode Smoke Gates

```bash
"$NEXRT_PYTHON" -m torch.distributed.run --standalone --nproc-per-node=8 \
    -m nexrt.models.nex_n2_5_pro.sglang_prefill.extract_state \
    --L 8192 --out /tmp/nexrt_prefill_8192

# BS=1 eager == CUDA Graph parity:
NEXRT_NLAYERS=60 NEXRT_MOE_RAW=1 \
"$NEXRT_PYTHON" -m torch.distributed.run --standalone --nproc-per-node=8 \
    -m nexrt.models.nex_n2_5_pro.decode_engine --graph --greedy --steps 32

# M=8 verify smoke:
NEXRT_NLAYERS=60 NEXRT_MOE_RAW=1 \
"$NEXRT_PYTHON" -m torch.distributed.run --standalone --nproc-per-node=8 \
    -m nexrt.models.nex_n2_5_pro.tests.test_m8_smoke --state-dir /tmp/nexrt_prefill_8192

# Optional MTP M=4 golden gate:
NEXRT_NLAYERS=60 NEXRT_MOE_RAW=1 \
"$NEXRT_PYTHON" -m torch.distributed.run --standalone --nproc-per-node=8 \
    -m nexrt.models.nex_n2_5_pro.tests.test_mtp_e2e_golden \
    --state-dir /tmp/nexrt_prefill_8192 --rounds 24

# Optional DFlash M=8 smoke (requires NEXRT_DFLASH_DIR):
NEXRT_NLAYERS=60 NEXRT_MOE_RAW=1 \
"$NEXRT_PYTHON" -m torch.distributed.run --standalone --nproc-per-node=8 \
    -m nexrt.models.nex_n2_5_pro.tests.test_dflash_smoke --state-dir /tmp/nexrt_prefill_8192
```

**PASS criterion:** Every executed command exits `0` with clean sticky device status (`0`), eager-vs-graph agreement, and bit-exact weight sharing where checked.
