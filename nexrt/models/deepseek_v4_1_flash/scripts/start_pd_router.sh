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

# Launch SGLang's standard PD router routing Multi-P SGLang Prefill -> Single deepseek_v4_1_flash Decode.
# Example:
#   PREFILL_URLS="http://10.0.0.1:30000 http://10.0.0.2:30000" \
#   PREFILL_BOOTSTRAP_PORTS="8998 8998" \
#   DECODE_URL="http://10.0.0.9:30001" \
#   bash nexrt/models/deepseek_v4_1_flash/scripts/start_pd_router.sh
set -euo pipefail

SGLANG_PYTHON="${SGLANG_PYTHON:-python3}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
PREFILL_URLS="${PREFILL_URLS:?Set PREFILL_URLS, e.g. 'http://p0:30000 http://p1:30000'}"
PREFILL_BOOTSTRAP_PORTS="${PREFILL_BOOTSTRAP_PORTS:-}"
DECODE_URL="${DECODE_URL:?Set DECODE_URL, e.g. 'http://d0:30001'}"

# shellcheck disable=SC2206
P_ARR=($PREFILL_URLS)
CMD=("$SGLANG_PYTHON" -m sglang_router.launch_router --pd-disaggregation --host "$HOST" --port "$PORT")
if [[ -n "$PREFILL_BOOTSTRAP_PORTS" ]]; then
  # shellcheck disable=SC2206
  B_ARR=($PREFILL_BOOTSTRAP_PORTS)
  for i in "${!P_ARR[@]}"; do
    CMD+=(--prefill "${P_ARR[$i]}" "${B_ARR[$i]}")
  done
else
  for url in "${P_ARR[@]}"; do
    CMD+=(--prefill "$url")
  done
fi
CMD+=(--decode "$DECODE_URL")

echo "Launching PD Router: ${CMD[*]}"
exec "${CMD[@]}"
