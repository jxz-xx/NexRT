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

"""One cooperative, graph-owned DSpark Markov sequence with a TP8 LL mailbox."""

import ctypes as ct

from .cuda_build import storage_rows
import torch
import torch.distributed as dist
from .cuda_build import build_library
from .shared_setup import symmetric_buffer
from .validation import require_current_device, require_tensor


class MarkovM8:
    """One collectively created owner, used sequentially on one CUDA stream.

    Prefix resets preserve epochs. A sticky failure requires all eight ranks
    to rebuild this owner; resetting an individual request cannot repair it.
    """

    def __init__(self, w1, w2, process_group=None, *, rows=8, batch_size=1):
        if batch_size not in (1, 2, 3, 4) or (batch_size > 1 and rows not in (4, 6) and not (batch_size == 2 and rows == 8)):
            raise ValueError("Markov BS2 supports M4/M6 (or BS2 M8)")
        self.rows, self.batch_size = rows, batch_size
        self.storage_rows = storage_rows(batch_size * rows)
        self.device = w1.device
        require_current_device(self.device)
        self.group = dist.group.WORLD if process_group is None else process_group
        if dist.get_world_size(self.group) != 8:
            raise ValueError("DSpark Markov requires TP8")
        self.rank = dist.get_rank(self.group)
        require_tensor(w1, (129280, 256), torch.bfloat16, self.device, "Markov W1")
        require_tensor(w2, (16160, 256), torch.bfloat16, self.device, "Markov W2")
        if w1.data_ptr() % 16 or w2.data_ptr() % 16:
            raise ValueError("Markov weights require 16-byte alignment")
        self.w1, self.w2 = w1, w2
        self.path = build_library("markov_m8.cu", rows=rows, batch_size=batch_size)
        self.library = ct.CDLL(str(self.path))
        vp = ct.c_void_p
        self.library.Dsv4MarkovInfo.argtypes = [ct.c_int, ct.POINTER(ct.c_int)]
        self.library.Dsv4MarkovInfo.restype = ct.c_int
        self.library.Dsv4MarkovLaunch.argtypes = (
            [vp] * 10 + [ct.c_uint64, vp, vp, ct.c_int] + [vp] * 4
        )
        self.library.Dsv4MarkovLaunch.restype = ct.c_int
        if rows == 8:
            self.library.Dsv4MarkovTreeInfo.argtypes = [ct.POINTER(ct.c_int)]
            self.library.Dsv4MarkovTreeInfo.restype = ct.c_int
            self.library.Dsv4MarkovTreeLaunch.argtypes = (
                [vp] * 9
                + [ct.c_uint64, vp, vp, ct.c_int]
                + [vp] * 4
                + [ct.c_int, ct.c_float, vp]
            )
            self.library.Dsv4MarkovTreeLaunch.restype = ct.c_int
        self.resources = []
        for sampling in (0, 1):
            info = (ct.c_int * 7)()
            rc = self.library.Dsv4MarkovInfo(sampling, info)
            if rc or info[4] != 132 or info[5] != 1 or info[6] != 90:
                raise RuntimeError(
                    f"Markov requires a resident cooperative H200 grid: {rc}, {list(info)}"
                )
            if info[1] != 0 or info[3] != 1:
                raise RuntimeError(
                    f"Markov must have no local spills and one CTA/SM: {list(info)}"
                )
            self.resources.append(
                {
                    "sampling": bool(sampling),
                    "registers": info[0],
                    "local_bytes": info[1],
                    "shared_bytes": info[2],
                    "blocks_per_sm": info[3],
                    "sm_count": info[4],
                    "cooperative": bool(info[5]),
                }
            )
        if rows == 8:
            tinfo = (ct.c_int * 7)()
            rc = self.library.Dsv4MarkovTreeInfo(tinfo)
            if rc or tinfo[1] != 0 or tinfo[3] != 1 or tinfo[4] != 132 or tinfo[5] != 1:
                raise RuntimeError(
                    f"MarkovTree requires 0 local spills and 1 CTA/SM on H200: {rc}, {list(tinfo)}"
                )
            self.tree_resources = {
                "registers": tinfo[0],
                "local_bytes": tinfo[1],
                "shared_bytes": tinfo[2],
                "blocks_per_sm": tinfo[3],
            }
        self.partial = torch.empty((batch_size * (rows - 1), 132, 2), device=self.device, dtype=torch.float64)
        self.flags = torch.zeros((rows - 1, 132), device=self.device, dtype=torch.int32)
        self.ready = torch.zeros(rows - 1, device=self.device, dtype=torch.int32)
        self.epochs = torch.zeros(133 if rows == 8 else 132, device=self.device, dtype=torch.int32)
        self.failure = torch.zeros(1, device=self.device, dtype=torch.int32)
        inbox_words = 64 if rows == 8 else 48
        self.inbox, self.handle = symmetric_buffer(
            batch_size * inbox_words, self.device, self.group
        )
        self.multicast = int(self.handle.multicast_ptr or 0)
        if not self.multicast:
            raise RuntimeError("Markov requires NVLS multicast mapping")
        self.inbox.zero_()
        dist.barrier(group=self.group)

    def check_healthy(self):
        """Collective request setup, outside the captured decode graph."""
        dist.all_reduce(self.failure, op=dist.ReduceOp.MAX, group=self.group)
        if self.failure.item():
            raise RuntimeError("Markov mailbox failed; collectively rebuild DSparkM8")

    def __call__(self, base, ids, corrected, *, status, sampling=None, control=None):
        require_current_device(self.device)
        require_tensor(base, (self.storage_rows, 16160), torch.float32, self.device, "Markov base")
        require_tensor(ids, (self.storage_rows,), torch.int64, self.device, "Markov IDs")
        require_tensor(
            corrected, (self.batch_size * (self.rows - 1), 16160), torch.float32, self.device, "Markov logits"
        )
        require_tensor(status, (1,), torch.int32, self.device, "Markov round status")
        if sampling is not None:
            require_tensor(control, ((16,) if self.batch_size == 1 else (self.batch_size, 16)), torch.int64, self.device, "DSpark control")
            params, seed = sampling.params, sampling.seed
            require_tensor(
                params, ((5,) if self.batch_size == 1 else (self.batch_size, 5)), torch.float32, self.device, "Markov sampling parameters"
            )
            require_tensor(seed, (self.batch_size,), torch.int64, self.device, "Markov sampling seed")
        else:
            params = seed = None
        owned = (
            self.w1,
            self.w2,
            base,
            ids,
            corrected,
            self.partial,
            self.flags,
            self.ready,
            self.epochs,
            self.inbox,
        )
        rc = self.library.Dsv4MarkovLaunch(
            *(t.data_ptr() for t in owned),
            self.multicast,
            self.failure.data_ptr(),
            status.data_ptr(),
            self.rank,
            None if params is None else params.data_ptr(),
            None if seed is None else seed.data_ptr(),
            None if control is None else control.data_ptr(),
            torch.cuda.current_stream(self.device).cuda_stream,
        )
        if rc:
            raise RuntimeError(f"DSpark Markov CUDA launch failed: {rc}")

    def propose_tree(
        self,
        base,
        ids,
        *,
        features,
        confidence_weight,
        control,
        tree_meta,
        status,
        tree_mode=1,
        linear_thresh=0.42,
    ):
        if self.rows != 8:
            raise ValueError("Tree Markov requires rows=8")
        require_current_device(self.device)
        require_tensor(base, (self.storage_rows, 16160), torch.float32, self.device, "Markov base")
        require_tensor(ids, (self.storage_rows,), torch.int64, self.device, "Markov IDs")
        require_tensor(features, (self.storage_rows, 4096), torch.bfloat16, self.device, "Markov features")
        require_tensor(confidence_weight, (4352,), torch.float32, self.device, "confidence weight")
        require_tensor(
            control,
            ((16,) if self.batch_size == 1 else (self.batch_size, 16)),
            torch.int64,
            self.device,
            "DSpark control",
        )
        require_tensor(tree_meta, (self.batch_size, 4), torch.int32, self.device, "tree metadata")
        require_tensor(status, (1,), torch.int32, self.device, "Markov round status")
        owned = (
            self.w1,
            self.w2,
            base,
            ids,
            self.partial,
            self.flags,
            self.ready,
            self.epochs,
            self.inbox,
        )
        rc = self.library.Dsv4MarkovTreeLaunch(
            *(t.data_ptr() for t in owned),
            self.multicast,
            self.failure.data_ptr(),
            status.data_ptr(),
            self.rank,
            features.data_ptr(),
            confidence_weight.data_ptr(),
            control.data_ptr(),
            tree_meta.data_ptr(),
            int(tree_mode),
            float(linear_thresh),
            torch.cuda.current_stream(self.device).cuda_stream,
        )
        if rc:
            raise RuntimeError(f"DSpark MarkovTree CUDA launch failed: {rc}")
