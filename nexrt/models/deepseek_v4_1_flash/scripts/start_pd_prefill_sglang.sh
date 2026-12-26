#!/usr/bin/env bash
# Copyright (c) Nex-AGI. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Launch an UNMODIFIED SGLang H200 Prefill node (P_0, P_1, ...) for DeepSeek-V4.1-Flash-1017 PD Disaggregation.
# Run one copy per 8xH200 Prefill node; point your PD router at all Prefill nodes + the single Decode node.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"

MODEL_PATH="${MODEL_PATH:-${NEXRT_DSV41_CKPT_DIR:-${NEXRT_MODEL_DIR:-}}}"
: "${MODEL_PATH:?Set MODEL_PATH (or NEXRT_DSV41_CKPT_DIR / NEXRT_MODEL_DIR) to the DeepSeek-V4.1-Flash-1017 checkpoint}"
SGLANG_PYTHON="${SGLANG_PYTHON:-python3}"
SGLANG_REPO_PYTHON="${SGLANG_REPO_PYTHON:-}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-30000}"
BOOTSTRAP_PORT="${BOOTSTRAP_PORT:-8998}"
TRANSFER_BACKEND="${TRANSFER_BACKEND:-mooncake}"   # mooncake | nixl | mori
IB_DEVICE="${IB_DEVICE:-}"                         # e.g. mlx5_0,mlx5_1,... (optional; auto-discovered if empty)
CONTEXT_LENGTH="${CONTEXT_LENGTH:-32768}"          # set up to 262144 for 256K testing
VERIFY_WIDTH="${VERIFY_WIDTH:-6}"                  # 6 (default) or 4; MUST match Decode node
MEM_FRACTION="${MEM_FRACTION:-0.82}"
RAIL_STRIPED_PD="${RAIL_STRIPED_PD:-0}"            # 1=send 1/8 pages/rail via launch_pd_prefill (8x less RDMA!)

export SGLANG_RAGGED_VERIFY_MODE=static
export SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION=1
export SGLANG_OPT_DSV41_VERIFY_INDEXER_BF16_K_REUSE=1
export SGLANG_ENABLE_FP8_BLOCK_GEMV=1
export SGLANG_DSPARK_OPT_MARKOV_W2_TP_SHARD=1
export SGLANG_DSPARK_USE_GREEDY_DRAFT=1
export SGLANG_MOE_COPY_WEIGHT_VIEWS_BEFORE_H2D=1
export SGLANG_JIT_DEEPGEMM_PRECOMPILE="${SGLANG_JIT_DEEPGEMM_PRECOMPILE:-0}"
export SGLANG_WARMUP_TIMEOUT=1800
export DSV41_RAIL_STRIPED_PD="$RAIL_STRIPED_PD"

# Auto-detect nvidia/cuda_runtime/lib (provides libcudart.so.12 for mooncake-transfer-engine on CUDA 13 images)
CU12_LIB="$("$SGLANG_PYTHON" -c 'import os, glob, sysconfig; p=sysconfig.get_paths().get("purelib",""); c=glob.glob(os.path.join(p,"nvidia","cuda_runtime","lib")); print(c[0] if c else "")' 2>/dev/null || true)"
if [[ -n "$CU12_LIB" && -d "$CU12_LIB" ]]; then
  export LD_LIBRARY_PATH="${CU12_LIB}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

IB_ARGS=()
if [[ -n "$IB_DEVICE" ]]; then
  IB_ARGS+=(--disaggregation-ib-device "$IB_DEVICE")
fi

ENTRY_MODULE="sglang.launch_server"
if [[ "$RAIL_STRIPED_PD" == "1" ]]; then
  export PYTHONPATH="${REPO_ROOT}${SGLANG_REPO_PYTHON:+:${SGLANG_REPO_PYTHON}}${PYTHONPATH:+:${PYTHONPATH}}"
  ENTRY_MODULE="nexrt.models.deepseek_v4_1_flash.launch_pd_prefill"
elif [[ -n "$SGLANG_REPO_PYTHON" ]]; then
  export PYTHONPATH="${SGLANG_REPO_PYTHON}${PYTHONPATH:+:${PYTHONPATH}}"
fi

exec "$SGLANG_PYTHON" -m "$ENTRY_MODULE" \
  --model-path "$MODEL_PATH" --trust-remote-code \
  --tp-size 8 --ep-size 1 \
  --attention-backend dsv4 \
  --moe-runner-backend humming \
  --enable-decoder-swa-bounded-replay \
  --dsa-topk-backend sgl-kernel \
  --speculative-algorithm DSPARK \
  --speculative-num-draft-tokens "$VERIFY_WIDTH" \
  --speculative-dspark-block-size 5 \
  --disaggregation-mode prefill \
  --disaggregation-transfer-backend "$TRANSFER_BACKEND" \
  --disaggregation-bootstrap-port "$BOOTSTRAP_PORT" \
  "${IB_ARGS[@]}" \
  --context-length "$CONTEXT_LENGTH" \
  --mem-fraction-static "$MEM_FRACTION" \
  --swa-full-tokens-ratio 1.0 \
  --chunked-prefill-size 32768 --max-prefill-tokens 32768 \
  --disable-radix-cache \
  --watchdog-timeout 1800 \
  --host "$HOST" --port "$PORT"
