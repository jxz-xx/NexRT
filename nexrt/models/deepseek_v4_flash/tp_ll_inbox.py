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

"""Qwen-style BF16 LL inbox: local expert fold, TP sum and optional mHC post.

This explicitly changes the rounding order from the per-expert FP32 NCCL
control. The unchanged full MoE oracle remains the accuracy authority.
"""

import ctypes
import hashlib

from .cuda_build import storage_rows
import torch
import torch.distributed as dist
from .cuda_build import build_library
from .shared_setup import symmetric_buffer
from .validation import require_current_device, require_tensor


class TpLlInbox:
    """Collectively constructed workspace for one graph/stream owner, TP8."""

    def __init__(self, device, process_group=None, *, attention=False, rows=8, published=False):
        if published and (not attention or rows not in (4, 6, 8, 12, 16, 18, 24)):
            raise ValueError("producer-published TP packets require M4 or M6 attention")
        self.rows = rows
        self.published = bool(published)
        self.storage_rows = storage_rows(rows)
        self.group = dist.group.WORLD if process_group is None else process_group
        if dist.get_world_size(self.group) != 8:
            raise ValueError("DSV4 LL inbox requires eight ranks")
        self.device = torch.device(device)
        require_current_device(self.device)
        self.rank = dist.get_rank(self.group)
        self.library_path = build_library("tp_ll_inbox.cu", rows=rows)
        self.library = ctypes.CDLL(str(self.library_path))
        self.attention = bool(attention)
        prefix = "Dsv4M8AttentionTpLlInbox" if self.attention else "Dsv4M8TpLlInbox"
        if published:
            prefix = "Dsv4M8PublishedTpLlInbox"
        self.launch = getattr(self.library, prefix + "Launch")
        vp = ctypes.c_void_p
        base = [
            vp,
            vp,
            ctypes.c_uint64,
            vp,
            ctypes.c_int,
            vp,
            vp,
            vp,
            vp,
            vp,
            vp,
            vp,
        ]
        # (..., stream, warm table, warm count).
        self.launch.argtypes = base + [vp, vp, ctypes.c_int]
        self.launch.restype = ctypes.c_int
        self.launch_sublayer = None
        self.attention_hc = None
        if not attention or published or rows > 6:
            sublayer_name = (
                "Dsv4M8PublishedSublayerInboxLaunch"
                if published and rows in (8, 12, 16, 18, 24)
                else "Dsv4M8SublayerInboxLaunch"
            )
            self.launch_sublayer = getattr(self.library, sublayer_name)
            self.launch_sublayer.argtypes = base + [vp, vp, vp, ctypes.c_int, vp]
            self.launch_sublayer.restype = ctypes.c_int
        self.launch_finalize = None
        if not self.attention:
            # The MoE exchange with the MoE finalize folded in (route weights
            # before the stream).
            self.launch_finalize = self.library.Dsv4M8TpLlInboxFinalizeLaunch
            self.launch_finalize.argtypes = base + [vp, vp, vp, ctypes.c_int]
            self.launch_finalize.restype = ctypes.c_int
        occupancy = getattr(self.library, prefix + "BlocksPerSm")
        occupancy.argtypes = [ctypes.c_int]
        occupancy.restype = ctypes.c_int
        blocks = [occupancy(0), occupancy(1)]
        grid = self.library.Dsv4M8TpLlInboxCtas()
        threads = self.library.Dsv4M8TpLlInboxThreads()
        prop = torch.cuda.get_device_properties(self.device)
        if (
            prop.major != 9
            or prop.minor != 0
            or min(blocks) * prop.multi_processor_count < grid
        ):
            raise RuntimeError("DSV4 LL inbox needs its entire grid resident on H200")
        self.inbox, self.handle = symmetric_buffer(
            2 * 8 * self.storage_rows * 2048, self.device, self.group
        )
        self.multicast = int(self.handle.multicast_ptr or 0)
        if not self.multicast:
            raise RuntimeError("DSV4 LL inbox requires an NVLS multicast mapping")
        self.inbox.zero_()
        self.counters = torch.zeros(grid, dtype=torch.int32, device=self.device)
        self.status = torch.zeros(1, dtype=torch.int32, device=self.device)
        self.resources = {
            "sm_count": prop.multi_processor_count,
            "blocks_per_sm": blocks,
            "grid": grid,
            "block": threads,
            "payload_bytes": rows * 4096 * 2,
            "packet_bytes_per_source": rows * 2048 * 8,
            "inbox_bytes": self.inbox.numel() * 8,
            "library_sha256": hashlib.sha256(
                self.library_path.read_bytes()
            ).hexdigest(),
        }
        dist.barrier(group=self.group)

    def enable_published(self):
        if not self.attention or self.rows not in (4, 6, 8, 12, 16, 18, 24):
            raise ValueError("producer-published TP packets require M4/M6/BS2-4 attention")
        if self.published:
            return
        vp = ctypes.c_void_p
        base = [vp, vp, ctypes.c_uint64, vp, ctypes.c_int, vp, vp, vp, vp, vp, vp, vp]
        self.launch = self.library.Dsv4M8PublishedTpLlInboxLaunch
        self.launch.argtypes = base + [vp, vp, ctypes.c_int]
        self.launch.restype = ctypes.c_int
        sublayer_name = (
            "Dsv4M8PublishedSublayerInboxLaunch"
            if self.rows in (8, 12, 16, 18, 24)
            else "Dsv4M8SublayerInboxLaunch"
        )
        self.launch_sublayer = getattr(self.library, sublayer_name)
        self.launch_sublayer.argtypes = base + [vp, vp, vp, ctypes.c_int, vp]
        self.launch_sublayer.restype = ctypes.c_int
        occupancy = self.library.Dsv4M8PublishedTpLlInboxBlocksPerSm
        occupancy.argtypes = [ctypes.c_int]
        occupancy.restype = ctypes.c_int
        blocks = [occupancy(0), occupancy(1)]
        if min(blocks) * self.resources["sm_count"] < self.resources["grid"]:
            raise RuntimeError("DSV4 LL inbox needs its entire grid resident on H200")
        self.resources["blocks_per_sm"] = blocks
        self.published = True

    def bind_attention_hc(self, hc):
        if not self.attention or self.launch_sublayer is None:
            raise ValueError("mHC binding requires a staged attention inbox")
        self.attention_hc = hc
        hc.join_in_inbox = True

    def __call__(
        self,
        partial,
        indices,
        output,
        status=None,
        *,
        residual=None,
        post=None,
        comb=None,
        residual_out=None,
        route=None,
        warm=(),
    ):
        """route: the MoE route weights [8, 6]; folds Dsv4MoeFinalize into the
        exchange (the partial slots are left as that kernel left them).

        warm: up to eight immutable device tensors (weights) that the kernels
        after this exchange read first; the exchange asks them into L2 while
        it waits on its peers. A cache hint only."""
        hc = self.attention_hc
        staged = (hc is not None and hc.inbox_pending and post is hc.post
                  and comb is hc.comb and residual_out is hc.residual_out)
        result = self._exchange(partial, indices, output, status, residual=residual,
                                post=post, comb=comb, residual_out=residual_out,
                                route=route, warm=warm, stage=hc.comb_stage if staged else None)
        if staged:
            hc.inbox_pending = False
        return result

    def _exchange(
        self,
        partial,
        indices,
        output,
        status=None,
        *,
        residual=None,
        post=None,
        comb=None,
        residual_out=None,
        route=None,
        warm=(),
        stage=None,
    ):
        status = self.status if status is None else status
        if route is not None:
            if self.attention:
                raise ValueError("the attention exchange has no MoE finalize")
            require_tensor(route, (self.storage_rows, 6), torch.float32, self.device, "route weights")
        require_current_device(self.device)
        if partial.data_ptr() % (4 if self.attention else 8) or output.data_ptr() % 4:
            raise ValueError("TP payloads need float2/BF16x2 aligned storage")
        require_tensor(
            partial,
            (self.storage_rows, 4096) if self.attention else (self.storage_rows, 7, 4096),
            torch.bfloat16 if self.attention else torch.float32,
            self.device,
            "TP partial",
        )
        require_tensor(output, (self.storage_rows, 4096), torch.bfloat16, self.device, "TP output")
        require_tensor(status, (1,), torch.int32, self.device, "TP status")
        if self.attention and (
            tuple(partial.shape) != (self.storage_rows, 4096)
            or partial.dtype != torch.bfloat16
            or partial.device != self.device
            or not partial.is_contiguous()
            or partial.data_ptr() % 4
        ):
            raise ValueError("Attention partial must be aligned BF16 [8,4096]")
        fused = (residual, post, comb, residual_out)
        if any(x is not None for x in fused) and not all(x is not None for x in fused):
            raise ValueError(
                "Fused mHC post requires residual, post, comb and residual_out"
            )
        if residual is not None:
            if residual.data_ptr() % 4 or residual_out.data_ptr() % 4:
                raise ValueError("fused residual buffers need BF16x2 alignment")
            for tensor, shape, dtype in (
                (residual, (self.storage_rows, 4, 4096), torch.bfloat16),
                (post, (self.storage_rows, 4), torch.float32),
                (comb, (self.storage_rows, 4, 4), torch.float32),
                (residual_out, (self.storage_rows, 4, 4096), torch.bfloat16),
            ):
                require_tensor(tensor, shape, dtype, self.device, "fused TP mHC tensor")
        args = (
            partial.data_ptr(),
            self.inbox.data_ptr(),
            self.multicast,
            self.counters.data_ptr(),
            self.rank,
            self.status.data_ptr(),
            status.data_ptr(),
            output.data_ptr(),
            *(x.data_ptr() if x is not None else None for x in fused),
        )
        regions = []
        for tensor in warm:
            if tensor.device != self.device or not tensor.is_contiguous():
                raise ValueError("warm tensors must be contiguous device tensors")
            # The bulk prefetch takes 16-byte aligned ranges: widen the
            # tensor's bytes to 16-byte bounds inside its storage.
            storage = tensor.untyped_storage()
            low, high = storage.data_ptr(), storage.data_ptr() + storage.nbytes()
            start = tensor.data_ptr()
            end = start + tensor.numel() * tensor.element_size()
            first = start // 16 * 16
            if first < low:
                first += 16
            last = (end + 15) // 16 * 16
            if last > high:
                last -= 16
            if last > first:
                regions += [first, last - first]
        if len(regions) > 16:
            raise ValueError("at most eight warm tensors")
        table = (ctypes.c_uint64 * max(1, len(regions)))(*regions)
        stream = torch.cuda.current_stream(self.device).cuda_stream
        if stage is not None:
            error = self.launch_sublayer(
                *args, route.data_ptr() if route is not None else None,
                stream, table, len(regions) // 2, stage.data_ptr()
            )
        elif route is None:
            error = self.launch(*args, stream, table, len(regions) // 2)
        else:
            error = self.launch_finalize(
                *args, route.data_ptr(), stream, table, len(regions) // 2
            )
        if error:
            raise RuntimeError(f"DSV4 LL inbox CUDA launch failed: {error}")
        return output if residual_out is None else residual_out
