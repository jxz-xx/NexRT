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

"""Build sweep: compile and dlopen every CUDA translation unit in kernels/ (each dlopen proves the
ELF links with no unresolved symbols). Run on the target machine (nvcc + libcuda required):

  python3 -m nexrt.models.qwen3_5_35b_a3b.tests.build_sweep
"""

import ctypes
import sys
from pathlib import Path

from nexrt.models.qwen3_5_35b_a3b.kernel_build import build_kernel

ROOT = Path(__file__).resolve().parent.parent
# TUs using Hopper wgmma and the TMA descriptor driver API need the explicit sm_90a gencode and a
# libcuda link (bf16_blocks.FullAttnBf16, sgl_engine.SglDecodeEngine).
HOPPER = {"qwen3_5_35b_a3b_attn_fd2_wgmma_ctypes", "qwen3_5_35b_a3b_sgl_attn_gather_ctypes"}


def main():
    sources = sorted((ROOT / "kernels").rglob("*.cu"))
    failures = []
    for src in sources:
        name = src.stem
        try:
            so = build_kernel(src.parent, name, hopper=name in HOPPER, link_cuda=name in HOPPER)
            ctypes.CDLL(str(so))
        except Exception as err:  # noqa: BLE001  (report and continue the sweep)
            failures.append(src)
            print(f"FAIL {src.relative_to(ROOT)}: {err}", flush=True)
            continue
        print(f"ok   {src.relative_to(ROOT)}", flush=True)
    print(f"BUILD SWEEP: {len(sources)} TUs, {len(failures)} failures", flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
