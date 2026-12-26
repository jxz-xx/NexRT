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
TORCHRUN="${TORCHRUN:-torchrun}"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
: "${NEXRT_FIXTURES:?Set the per-shape reference root}" "${NEXRT_OUT:?Set the results directory}" "${NEXRT_IPC_DIR:?Set the live owner IPC directory}"
tools=$(cd "$SCRIPT_DIR/../tools" && pwd)
export OMP_NUM_THREADS=1 NCCL_GRAPH_MIXING_SUPPORT=0
for b in 1 2 3 4; do
  for m in 4 6; do
    ref="$NEXRT_FIXTURES/b$b/m$m"
    if (( b == 1 )); then
      args=("$tools/check_dspark.py" --fixture "$ref/dsv4-dspark-fixture-8192")
    else
      ctx=()
      for ((i=0; i<b; i++)); do ctx+=(8192); done
      args=("$tools/check_batch2.py" --contexts "${ctx[@]}" --reference "$ref")
    fi
    echo "Natural acceptance BS=$b M=$m"
    "$TORCHRUN" --standalone --nproc-per-node=8 "${args[@]}" --rows "$m" --check-cache-state --output "$NEXRT_OUT/final-natural-b${b}m${m}"
  done
done
