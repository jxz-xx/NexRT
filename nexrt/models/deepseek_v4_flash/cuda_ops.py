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

"""Direct bindings for the fixed-width CUDA auxiliary, mHC and I/O kernels."""

import ctypes as ct
from functools import lru_cache

import torch
from .cuda_build import build_library
from .validation import require_current_device


@lru_cache(None)
def library(rows=8) -> ct.CDLL:
    lib = ct.CDLL(str(build_library("m8_ops.cu", rows=rows)))
    for name, pointers, integers in (
        ("Reset", 1, 0),
        ("Router", 4, 0),
        ("RouterBatched", 5, 1),
        ("MoeHummingFront", 16, 2),
        ("MoeHummingFrontAfterRouter", 16, 2),
        ("Quantize", 3, 2),
        ("HcProject", 4, 0),
        ("HcMerge", 12, 1),
        ("HcNorm", 4, 0),
        ("HcNormQuant", 6, 0),
        ("HcReduce", 18, 1),
        ("HcCombPost", 11, 0),
        ("HcReduceConfigure", 1, 0),
        ("HcDraftReduce", 18, 1),
        ("HcDraftReduceConfigure", 1, 0),
        ("HcDraftNormPartials", 6, 1),
        ("HcHeadProject", 3, 0),
        ("HcHeadScale", 2, 0),
        ("HcHeadMix", 5, 0),
        ("HcHeadNorm", 5, 0),
        ("HcPost", 5, 0),
        ("EmbedPeers", 4, 0),
        ("GatherLogitsBf16", 2, 0),
    ):
        fn = getattr(lib, name)
        fn.argtypes = [ct.c_void_p] * pointers + [ct.c_int] * integers + [ct.c_void_p]
        fn.restype = ct.c_int
    return lib


def launch(name: str, tensors: tuple[torch.Tensor | None, ...], *integers: int, rows: int = 8) -> None:
    device = next(t.device for t in tensors if t is not None)
    require_current_device(device)
    if any(
        t is not None and (t.device != device or not t.is_contiguous()) for t in tensors
    ):
        raise ValueError("auxiliary CUDA tensors must be contiguous on one device")
    if name == "Router" and len(tensors) == 3:
        tensors = (*tensors, None)
    args = [ct.c_void_p(t.data_ptr()) if t is not None else None for t in tensors]
    rc = getattr(library(rows), name)(
        *args, *integers, ct.c_void_p(torch.cuda.current_stream(device).cuda_stream)
    )
    if rc:
        raise RuntimeError(f"DSV4 {name} launch failed: cudaError={rc}")


def reset(status: torch.Tensor) -> None:
    launch("Reset", (status,))


def quantize(
    x: torch.Tensor, q: torch.Tensor, scales: torch.Tensor, k: int, rows: int
) -> None:
    launch("Quantize", (x, q, scales), k, rows)
