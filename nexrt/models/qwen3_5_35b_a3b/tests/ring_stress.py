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

"""Load-order race test of the ring-streamed GDN front (kernels/common/bf16_ring_gemv.cuh): the
kernel runs STRESS_N times while a second stream floods DRAM with copies (so the bulk copies land
in a random order), and every output is compared bit for bit with a quiet reference run. One GPU,
random weights; no checkpoint needed.

  python3 -m nexrt.models.qwen3_5_35b_a3b.tests.ring_stress
"""

import ctypes
import os
import sys
from pathlib import Path

import torch

from nexrt.models.qwen3_5_35b_a3b.kernel_build import build_kernel

KDIR = Path(__file__).resolve().parent.parent / "kernels" / "linear_attn"
VP, CI = ctypes.c_void_p, ctypes.c_int


def p(t):
    return ctypes.c_void_p(t.data_ptr())


def main():
    torch.manual_seed(0)
    dev = torch.device("cuda", 0)
    bf, f32 = torch.bfloat16, torch.float32
    n = int(os.environ.get("STRESS_N", "3000"))
    x = (torch.randn(2048, device=dev) * 2).to(bf)
    gamma = (1.0 + 0.1 * torch.randn(2048, device=dev)).to(f32)
    qkvz_w = (torch.randn(6144, 2048, device=dev) * 0.03).to(bf)
    b_w = (torch.randn(16, 2048, device=dev) * 0.03).to(bf)
    a_w = (torch.randn(16, 2048, device=dev) * 0.03).to(bf)
    a_log_dt = torch.randn(32, device=dev).to(f32)
    conv_w = (torch.randn(4096, 4, device=dev) * 0.5).to(bf)
    state0 = torch.randn(4096, 4, device=dev).to(bf)
    hog_src = torch.empty(1 << 30, dtype=torch.uint8, device=dev)
    hog_dst = torch.empty(1 << 30, dtype=torch.uint8, device=dev)
    s_main, s_hog = torch.cuda.Stream(), torch.cuda.Stream()

    lib = ctypes.CDLL(str(build_kernel(KDIR, "qwen3_5_35b_a3b_bf16_linear_front_ctypes")))
    lib.Qwen35A3bBf16LinearFrontLaunch.argtypes = [VP] * 12 + [CI, VP]
    lib.Qwen35A3bBf16LinearFrontLaunch.restype = CI
    outs = [
        torch.empty(4096, dtype=bf, device=dev),
        torch.empty(2048, dtype=bf, device=dev),
        torch.empty(16, dtype=f32, device=dev),
        torch.empty(16, dtype=f32, device=dev),
    ]
    st = state0.clone()

    def launch(stream):
        st.copy_(state0)
        rc = lib.Qwen35A3bBf16LinearFrontLaunch(
            p(x),
            p(gamma),
            p(qkvz_w),
            p(b_w),
            p(a_w),
            p(a_log_dt),
            p(conv_w),
            p(st),
            *[p(o) for o in outs],
            0,
            ctypes.c_void_p(stream.cuda_stream),
        )
        assert rc == 0, rc

    with torch.cuda.stream(s_main):
        launch(s_main)
    torch.cuda.synchronize()
    ref = [o.clone() for o in outs] + [st.clone()]
    bad = 0
    for _ in range(n):
        with torch.cuda.stream(s_hog):
            hog_dst.copy_(hog_src)
        with torch.cuda.stream(s_main):
            launch(s_main)
            same = all(torch.equal(o, r) for o, r in zip(outs + [st], ref))
        bad += 0 if same else 1
    torch.cuda.synchronize()
    print(f"[ring stress] {bad} of {n} contended runs differ from the quiet reference", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
