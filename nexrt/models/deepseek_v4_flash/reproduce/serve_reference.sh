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
: "${NEXRT_FIXTURES:?Set the root for generated references}" "${NEXRT_DSV4_CKPT_DIR:?Set NEXRT_DSV4_CKPT_DIR (or NEXRT_MODEL_DIR) to the checkpoint path}"
b=${1:?Supply BS}; m=${2:?Supply M}
case "$m" in 4|6) ;; *) exit 2 ;; esac
tools=$(cd "$SCRIPT_DIR/../tools" && pwd)
extra=()
case "$b" in
  1) capture=sglang_dspark_capture; running=1; ctx=16384; total=16384; chunk=8192; frac=0.65 ;;
  2) capture=sglang_batch2_capture; running=2; ctx=262400; total=525312; chunk=16384; frac=0.85 ;;
  3|4) capture=sglang_batch2_capture; running=4; ctx=262400; total=300032; chunk=16384; frac=0.76 ;;
  *) exit 2 ;;
esac
# Aggregate KV capacity must fit all four requests at the captured co-batch boundary.
case "$b/$m/${3:-8k}" in
  */8k) ;;
  4/6/mid) ctx=131584; total=540672 ;;
  4/6/long) total=1064960 ;;
  4/6/mixed) total=491520 ;;
  *) echo "Long-context reference profiles are mid, long and mixed for BS4/M6" >&2; exit 2 ;;
esac
if (( b > 1 )); then extra+=(--disable-overlap-schedule); fi
export DSV4_DSPARK_CAPTURE_DIR="$NEXRT_FIXTURES/b$b/m$m"
mkdir -p "$(dirname "$DSV4_DSPARK_CAPTURE_DIR")"
mkdir "$DSV4_DSPARK_CAPTURE_DIR"
unset SGLANG_SIMULATE_ACC_LEN SGLANG_DSPARK_SIMULATE_FOLD
export SGLANG_MOE_COPY_WEIGHT_VIEWS_BEFORE_H2D=1 SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
export OMP_NUM_THREADS=1
export SGLANG_OPT_FUSE_MHC_POST_PRE=0 SGLANG_DSPARK_DEFER_CONTEXT_KV=0
export SGLANG_DSA_TOPK_FLASHINFER_DETERMINISTIC=1 SGLANG_DSA_TOPK_FLASHINFER_TIE_BREAK=small
exec "$PYTHON" "$tools/$capture.py" --model-path "$NEXRT_DSV4_CKPT_DIR" \
  --watchdog-timeout 1800 --dist-timeout 1800 --trust-remote-code --tp-size 8 \
  --host 127.0.0.1 --port 31884 --moe-runner-backend flashinfer_mxfp4 \
  --flashinfer-mxfp4-moe-precision fp8 --mem-fraction-static "$frac" \
  --context-length "$ctx" --max-total-tokens "$total" --swa-full-tokens-ratio 1.0 \
  --chunked-prefill-size "$chunk" --max-prefill-tokens "$chunk" --max-running-requests "$running" \
  --disable-radix-cache --disable-cuda-graph --dsa-topk-backend flashinfer \
  --speculative-algorithm DSPARK --speculative-num-draft-tokens "$m" \
  --speculative-dspark-block-size "$((m-1))" --disable-flashinfer-autotune "${extra[@]}"
