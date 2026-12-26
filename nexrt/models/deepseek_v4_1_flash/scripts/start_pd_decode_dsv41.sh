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

# Launch the single 8xH200 `deepseek_v4_1_flash` PD-Disaggregated Decode node (0 GiB SGLang model weights!).
# Speaks 100% native SGLang Mooncake/NIXL PD wire protocol + HTTP/OpenAI API, while running ALL decode
# steps on `deepseek_v4_1_flash`'s 0-host-node BS=1..4 SM90a CUDA Graphs (1.74x-2.26x faster than SGLang H200).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"

MODEL_PATH="${MODEL_PATH:-${NEXRT_DSV41_CKPT_DIR:-${NEXRT_MODEL_DIR:-}}}"
: "${MODEL_PATH:?Set MODEL_PATH (or NEXRT_DSV41_CKPT_DIR / NEXRT_MODEL_DIR) to the DeepSeek-V4.1-Flash-1017 checkpoint}"
SGLANG_PYTHON="${SGLANG_PYTHON:-python3}"
SGLANG_REPO_PYTHON="${SGLANG_REPO_PYTHON:-}"       # optional extra PYTHONPATH to sglang/python
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-30001}"
TRANSFER_BACKEND="${TRANSFER_BACKEND:-mooncake}"   # mooncake | nixl | mori (or fake with DSV41_ALLOW_FAKE_PD=1)
IB_DEVICE="${IB_DEVICE:-}"                         # e.g. mlx5_0,mlx5_1,... (optional; auto-discovered if empty)
CONTEXT_LENGTH="${CONTEXT_LENGTH:-32768}"          # set up to 262144 (auto-enables CP8 256K Indexer when >16384!)
MAX_TOTAL_TOKENS="${MAX_TOTAL_TOKENS:-131072}"     # SGLang RDMA landing KV pool token budget
VERIFY_WIDTH="${VERIFY_WIDTH:-6}"                  # 6 (default) or 4; MUST match Prefill nodes
MAX_BS="${MAX_BS:-4}"                              # 1..4 (DynamicDecodeBatcher captures BS=1..MAX_BS)
MEM_FRACTION="${MEM_FRACTION:-0.20}"               # SGLang landing KV pool only (~28 GiB; 0 GiB SGLang weights!)
ENABLE_OVERLAP="${ENABLE_OVERLAP:-1}"              # 1=0-sync async overlap schedule (recommended); 0=sync fallback
RAIL_STRIPED_PD="${RAIL_STRIPED_PD:-0}"            # 1=1/8 RDMA + NVSwitch4 broadcast (MUST match Prefill!)
TREE_MODE="${TREE_MODE:-1}"                        # 1=Full-Vocab Best-First Markov Tree-Verify (recommended); 0=linear
TREE_WIDTH="${TREE_WIDTH:-$VERIFY_WIDTH}"          # 6 (0-overhead across BS=1..4) or 8 (BS=1..3 N=8, BS=4 N=6)

# Auto-detect nvidia/cuda_runtime/lib (provides libcudart.so.12 for mooncake-transfer-engine on CUDA 13 images)
CU12_LIB="$("$SGLANG_PYTHON" -c 'import os, glob, sysconfig; p=sysconfig.get_paths().get("purelib",""); c=glob.glob(os.path.join(p,"nvidia","cuda_runtime","lib")); print(c[0] if c else "")' 2>/dev/null || true)"
if [[ -n "$CU12_LIB" && -d "$CU12_LIB" ]]; then
  export LD_LIBRARY_PATH="${CU12_LIB}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

export PYTHONPATH="${REPO_ROOT}${SGLANG_REPO_PYTHON:+:${SGLANG_REPO_PYTHON}}${PYTHONPATH:+:${PYTHONPATH}}"
export NEXRT_BUILD_DIR="${NEXRT_BUILD_DIR:-/tmp/dsv41-sm90a-build}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export SGLANG_RAGGED_VERIFY_MODE=static
export SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION=1
export SGLANG_ENABLE_NV_MEGA_PDDEC_RUNTIME_OPTIMIZATION=1
export DSV41_MAX_SEQ_LEN="${DSV41_MAX_SEQ_LEN:-$CONTEXT_LENGTH}"
export DSV41_MAX_OUT_TOKENS="${DSV41_MAX_OUT_TOKENS:-4096}"
export DSV41_RAIL_STRIPED_PD="$RAIL_STRIPED_PD"
export DSV41_TREE_MODE="${DSV41_TREE_MODE:-$TREE_MODE}"
export DSV41_TREE_WIDTH="${DSV41_TREE_WIDTH:-$TREE_WIDTH}"

IB_ARGS=()
if [[ -n "$IB_DEVICE" ]]; then
  IB_ARGS+=(--disaggregation-ib-device "$IB_DEVICE")
fi

OVERLAP_ARGS=()
if [[ "$ENABLE_OVERLAP" == "0" ]]; then
  OVERLAP_ARGS+=(--disable-overlap-schedule)
fi

exec "$SGLANG_PYTHON" -m nexrt.models.deepseek_v4_1_flash.launch_pd_decode \
  --model-path "$MODEL_PATH" --trust-remote-code \
  --tp-size 8 --ep-size 1 \
  --attention-backend dsv4 \
  --moe-runner-backend humming \
  --enable-decoder-swa-bounded-replay \
  --speculative-algorithm DSPARK \
  --speculative-num-draft-tokens "$VERIFY_WIDTH" \
  --speculative-dspark-block-size 5 \
  --disaggregation-mode decode \
  --disaggregation-transfer-backend "$TRANSFER_BACKEND" \
  "${IB_ARGS[@]}" \
  --context-length "$CONTEXT_LENGTH" \
  --max-total-tokens "$MAX_TOTAL_TOKENS" \
  --mem-fraction-static "$MEM_FRACTION" \
  --swa-full-tokens-ratio 1.0 \
  --max-running-requests "$MAX_BS" \
  --disable-radix-cache \
  "${OVERLAP_ARGS[@]}" \
  --watchdog-timeout 1800 \
  --host "$HOST" --port "$PORT"
