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

"""Two-stage routed/shared SM90 experts with a captured PDL dependency.

The module and wrapper names preserve the existing runtime interface.
"""

import ctypes as ct
from functools import lru_cache

import torch
from .cuda_build import build_library


class ExpertArgs(ct.Structure):
    _fields_ = [
        (name, ct.c_void_p)
        for name in (
            "w1",
            "w1s",
            "g1",
            "w2",
            "w2s",
            "g2",
            "sw1",
            "sw1s",
            "sw2",
            "sw2s",
            "x",
            "xs",
            "rx",
            "rxs",
            "gu",
            "sgu",
            "shidden",
            "hq",
            "shq",
            "shs",
            "hs",
            "sparts",
            "partial",
            "experts",
            "slots",
            "plan",
        )
    ]


@lru_cache(None)
def library(rows):
    lib = ct.CDLL(str(build_library("expert_mega.cu", rows=rows)))
    lib.ExpertConfigure.argtypes = [ct.POINTER(ct.c_int)]
    lib.ExpertConfigure.restype = ct.c_int
    lib.ExpertLaunch.argtypes = [ct.POINTER(ExpertArgs), ct.c_int, ct.c_void_p, ct.c_void_p]
    lib.ExpertLaunch.restype = ct.c_int
    lib.ExpertMapBytes.restype = ct.c_int
    lib.ExpertPrepareMaps.argtypes = [ct.POINTER(ExpertArgs), ct.c_void_p]
    lib.ExpertPrepareMaps.restype = ct.c_int
    if rows in (4, 6, 8):
        lib.ExpertPreparePairedMaps.argtypes = lib.ExpertPrepareMaps.argtypes
        lib.ExpertPreparePairedMaps.restype = ct.c_int
        lib.ExpertLaunchPaired.argtypes = lib.ExpertLaunch.argtypes
        lib.ExpertLaunchPaired.restype = ct.c_int
    return lib


class ExpertMega:
    def __init__(self, moe):
        self.device = moe.device
        self.lib = library(moe.rows)
        info = (ct.c_int * 4)()
        rc = self.lib.ExpertConfigure(info)
        if rc or info[0] <= 0:
            raise RuntimeError(f"SM90 expert configuration failed: {rc}, {list(info)}")
        self.capacity, self.registers, self.shared_bytes, size = info
        self.plan = torch.zeros(size, dtype=torch.int32, device=self.device)
        tensors = (
            moe.up.weight,
            moe.up.scales,
            moe.up.groups,
            moe.down.weight,
            moe.down.scales,
            moe.down.groups,
            moe.shared_up.weight,
            moe.shared_up.scales,
            moe.shared_down.weight,
            moe.shared_down.scales,
            moe.xq,
            moe.xs,
            moe.rxq,
            moe.rxs,
            moe.gate_up,
            moe.shared_gate_up,
            moe.shared_hidden,
            moe.hq,
            moe.shq,
            moe.shs,
            moe.hs,
            moe.shared_up.parts,
            moe.partial,
            moe.experts,
            moe.row_slots,
            self.plan,
        )
        self.args = ExpertArgs(*(tensor.data_ptr() if tensor is not None else None for tensor in tensors))

        # CUtensorMap requires 64-byte alignment. Capture copies the descriptors by value.
        self.map_storage = ct.create_string_buffer(self.lib.ExpertMapBytes() + 63)
        maps = ct.c_void_p((ct.addressof(self.map_storage) + 63) & ~63)
        prepare = self.lib.ExpertPrepareMaps
        self.launch = self.lib.ExpertLaunch
        if moe.rows in (4, 6, 8):
            prepare = self.lib.ExpertPreparePairedMaps
            self.launch = self.lib.ExpertLaunchPaired
        rc = prepare(ct.byref(self.args), maps)
        if rc:
            raise RuntimeError(f"SM90 Humming tensor-map setup failed: {rc}")
        self.maps = maps

    def __call__(self):
        rc = self.launch(
            ct.byref(self.args),
            self.capacity,
            torch.cuda.current_stream(self.device).cuda_stream,
            self.maps,
        )
        if rc:
            raise RuntimeError(f"SM90 unified expert launch failed: {rc}")
