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

"""Compare the SM90 wo_a decoder with PyTorch on a TP shard and all byte pairs."""
import ctypes as ct
import json
import os
import subprocess
from pathlib import Path

import torch
from safetensors import safe_open


def main():
    source = Path(__file__).resolve().with_suffix(".cu")
    build = Path(os.environ["NEXRT_BUILD_DIR"])
    build.mkdir(parents=True, exist_ok=True)
    so = build / "check_woa_expand.so"
    subprocess.run(["nvcc", "-std=c++20", "-O3", "-arch=sm_90a", "-shared", "-Xcompiler",
                    "-fPIC", str(source), "-o", str(so)], check=True)
    expand = ct.CDLL(str(so)).CheckExpand
    expand.argtypes = [ct.c_void_p] * 3 + [ct.c_int, ct.c_int, ct.c_bool, ct.c_void_p]
    root = Path(os.environ["NEXRT_DSV4_CKPT_DIR"])
    files = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]

    def load(suffix, rows):
        key = "layers.0.attn.wo_a." + suffix
        with safe_open(str(root / files[key]), framework="pt") as tensors:
            return tensors.get_slice(key)[:rows, :].cuda()

    def check(label, weight, scales, edges=False):
        s = scales.view(torch.float8_e8m0fnu).float()
        if not edges:
            s = s.repeat_interleave(128, 0).repeat_interleave(128, 1)
        ref = (weight.float() * s).bfloat16()
        out = torch.empty_like(ref)
        rc = expand(weight.data_ptr(), scales.data_ptr(), out.data_ptr(), *weight.shape,
                    edges, torch.cuda.current_stream().cuda_stream)
        assert rc == 0, rc
        mismatch = (out.view(torch.int16) != ref.view(torch.int16)).sum().item()
        print(f"{label}: {mismatch} bit mismatches in {weight.numel()} elements", flush=True)
        assert mismatch == 0

    check("layer 0 TP rank 0", load("weight", 1024), load("scale", 8))
    raw = torch.arange(256, device="cuda", dtype=torch.uint8)
    check("all E4M3 and E8M0 encodings", raw.repeat(256, 1).view(torch.float8_e4m3fn),
          raw[:, None], edges=True)


if __name__ == "__main__":
    main()
