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

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
PYTHON="${PYTHON:-python3}"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
# Bypass HTTP proxies for SGLang's local loopback (--host 127.0.0.1) warmup probes.
export NO_PROXY="localhost,127.0.0.1${NO_PROXY:+,$NO_PROXY}"
export no_proxy="localhost,127.0.0.1${no_proxy:+,$no_proxy}"
NEXRT_DSV4_CKPT_DIR="${NEXRT_DSV4_CKPT_DIR:-${NEXRT_MODEL_DIR:-}}"
: "${NEXRT_DSV4_CKPT_DIR:?Set NEXRT_DSV4_CKPT_DIR (or NEXRT_MODEL_DIR) to the DeepSeek-V4-Flash-0731 checkpoint}"
: "${NEXRT_OUT:?Use one output directory per service run}"
m=${1:?Supply the fixed verify width (4 or 6)}
gemv=${2:?Supply the FP8 block GEMV setting (0 or 1)}
case "$m/$gemv" in 4/0|4/1|6/0|6/1) ;; *) exit 2 ;; esac
case "${3:-8k}" in
  8k) context=12288; total=65536 ;;
  long) context=262400; total=1064960 ;;
  *) echo "Expected 8k or long for the context profile" >&2; exit 2 ;;
esac
mkdir -p "$NEXRT_OUT"
export BS2_CACHE=hot BS2_EVENT_DIR="$NEXRT_OUT/events-m$m"
if [[ -e "$BS2_EVENT_DIR" ]]; then
  echo "Choose an unused output directory for this service" >&2
  exit 2
fi
if [[ "${NEXRT_EXPORT_WEIGHTS:-0}" == 1 ]]; then
  : "${NEXRT_IPC_DIR:?Set a fresh node-local IPC directory shared by both processes}"
  # CUDA IPC handles require the native allocator and a non-expandable allocation.
  export PYTORCH_ALLOC_CONF=backend:native,expandable_segments:False
  unset PYTORCH_CUDA_ALLOC_CONF
  (umask 077; mkdir "$NEXRT_IPC_DIR")
fi
export SGLANG_MOE_COPY_WEIGHT_VIEWS_BEFORE_H2D=1 SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
export OMP_NUM_THREADS=1
unset SGLANG_OPT_FP8_WO_A_GEMM
export SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION=1
export SGLANG_DSPARK_OPT_MARKOV_W2_TP_SHARD=1
export SGLANG_DSPARK_USE_GREEDY_DRAFT=1
export SGLANG_OPT_USE_TOPK_V2=1
export SGLANG_TOPK_V2_MODE=1
export SGLANG_OPT_FUSE_MHC_POST_PRE=1
export SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE=1
export SGLANG_OPT_DSV41_DSPARK_MID_FOLD=1
export SGLANG_OPT_DSV41_DSPARK_SKIP_PREFILLED_INPUTS=1
export SGLANG_OPT_DSV41_DSPARK_DRAFT_PREP_FORK=1
export SGLANG_OPT_DSV41_TARGET_VERIFY_METADATA_GLUE=1
export SGLANG_DSPARK_SIMULATE_FOLD=1
export SGLANG_DSPARK_OPT_INT8_MARKOV_WALK=0
export SGLANG_OPT_USE_TILELANG_INDEXER=0
export SGLANG_DSA_TOPK_FLASHINFER_DETERMINISTIC=0
export SGLANG_FLASHINFER_MOE_FUSED_FINALIZE=0
export SGLANG_OPT_USE_FLASHINFER_MHC=0
export SGLANG_SIMULATE_ACC_GREEDY=0
export SGLANG_DSPARK_USE_ONLINE_ESTIMATOR=0
export SGLANG_SIMULATE_UNIFORM_EXPERTS=0
export SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS=0
export SGLANG_DSPARK_DEFER_CONTEXT_KV=0
export SGLANG_ENABLE_FP8_BLOCK_GEMV="$gemv"
export SGLANG_SIMULATE_ACC_LEN=4 SGLANG_SIMULATE_ACC_METHOD=match-expected
export SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token SGLANG_RAGGED_VERIFY_MODE=static
export SGLANG_DSPARK_DEBUG_DUMP= SGLANG_WARMUP_TIMEOUT=1800
exec "$PYTHON" "$SCRIPT_DIR/sglang_server.py" --model-path "$NEXRT_DSV4_CKPT_DIR" \
  --trust-remote-code --tp-size 8 --host 127.0.0.1 --port 31885 --moe-runner-backend humming \
  --mem-fraction-static 0.80 --context-length "$context" --max-total-tokens "$total" \
  --swa-full-tokens-ratio 1.0 --chunked-prefill-size 32768 --max-prefill-tokens 32768 \
  --max-running-requests 4 --disable-radix-cache --cuda-graph-max-bs-decode 4 --cuda-graph-bs-decode 1 2 3 4 \
  --dsa-topk-backend sgl-kernel --speculative-algorithm DSPARK \
  --speculative-num-draft-tokens "$m" --speculative-dspark-block-size "$((m-1))" \
  --random-seed 42 --decode-log-interval 500 --scheduler-recv-interval 8
