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

"""Graph-owned four-stream mHC boundaries for DSV4-Flash M=8."""

from functools import partial

import ctypes as ct

from . import cuda_ops as ops
from .cuda_build import storage_rows
import torch
from .shared_setup import packed_tensor
from .validation import require_current_device, require_tensor

_FUSED_OK = {}
_SIDE = {}


def _side_stream(device: torch.device) -> torch.cuda.Stream:
    # Brief v45: one second stream a device for the reduce's jobs 0 and 33. Forked from and
    # joined back into the capturing stream by events: the step stays one captured graph.
    if device not in _SIDE:
        _SIDE[device] = torch.cuda.Stream(device)
    return _SIDE[device]


def fused_reduce_supported(*, draft: bool = False, rows=8, packed=False) -> bool:
    """Check residency for the selected projection and its row clusters."""
    key = (torch.cuda.current_device(), draft, rows, packed)
    if key not in _FUSED_OK:
        ok = ct.c_int(0)
        name = "HcDraftReduceConfigure" if draft else "HcReduceConfigure"
        if packed:
            name = "HcPackedConfigure"
        rc = getattr(ops.library(rows), name)(ct.byref(ok), None)
        if rc:
            raise RuntimeError(f"{name} failed: cudaError={rc}")
        _FUSED_OK[key] = bool(ok.value)
    return _FUSED_OK[key]


class HCM8:
    def __init__(
        self,
        fn: torch.Tensor,
        scale: torch.Tensor,
        base: torch.Tensor,
        norm: torch.Tensor,
        *,
        head: bool = False,
        standalone_norm: bool = False,
        rows: int = 8,
    ) -> None:
        self.rows = rows
        self.storage_rows = storage_rows(rows)
        self.launch = partial(ops.launch, rows=rows)
        self.device, self.head = fn.device, head
        self.standalone_norm = standalone_norm
        require_current_device(self.device)
        if self.device.type != "cuda" or torch.cuda.get_device_capability(
            self.device
        ) != (9, 0):
            raise ValueError("HCM8 requires H200 SM90")
        self.nmix = 4 if head else 24
        require_tensor(fn, (self.nmix, 16384), torch.float32, self.device, "hc_fn")
        require_tensor(
            scale, (1 if head else 3,), torch.float32, self.device, "hc_scale"
        )
        require_tensor(base, (self.nmix,), torch.float32, self.device, "hc_base")
        require_tensor(norm, (4096,), torch.bfloat16, self.device, "norm")
        self.fn, self.scale, self.base, self.norm = fn, scale, base, norm

        def empty(shape, dtype=torch.float32):
            return torch.zeros(shape, dtype=dtype, device=self.device)

        # Fixed K partitions; the non-head Project owns eight coefficient columns.
        self.chunk = 2048 if head else 256
        self.splits = 16384 // self.chunk
        self.parts = empty((self.splits, self.storage_rows, self.nmix))
        if not head:
            self.input_sqrsum = empty((self.storage_rows, self.splits))
            self.output_sqrsum = empty((self.storage_rows, 64))
        self.inv = empty((self.storage_rows,))
        self.mixes = empty((self.storage_rows, 24))
        self.pre = empty((self.storage_rows, 4))
        self.post = empty((self.storage_rows, 4))
        self.comb = empty((self.storage_rows, 4, 4))
        self.raw = empty((self.storage_rows, 4096), torch.bfloat16)
        self.normalized = empty((self.storage_rows, 4096), torch.bfloat16)
        self.residual_out = empty((self.storage_rows, 4, 4096), torch.bfloat16)
        # Arrival counters of the fused reduce; the kernel leaves them zero.
        self.sync = torch.zeros(16, dtype=torch.int32, device=self.device)
        self.fused = not head and fused_reduce_supported(draft=standalone_norm, rows=rows)
        if rows > 8 and not head and not self.fused:
            raise RuntimeError("wide mHC reduce requires a fully resident cluster grid")
        self.reduced = torch.cuda.Event()
        self.combined = torch.cuda.Event()
        self.pending = False
        self.project_weight = self.fn
        self.inbox_pending = False
        self.comb_stage = None
        self.join_in_inbox = False

    def pack_projection(self):
        """Pack the block's immutable projection once per shared checkpoint tensor."""
        if not self.fused or not fused_reduce_supported(
            rows=self.rows, packed=True
        ):
            return

        def pack():
            packed = torch.empty_like(self.fn)
            self.launch("HcPackWeights", (self.fn, packed))
            return packed

        self.project_weight = packed_tensor(self.fn, "hc_project_tf32", pack)
        self.comb_stage = torch.empty_like(self.comb)

    def _comb_post(self):
        self.launch(
            "HcCombPost",
            (self.parts, self.input_sqrsum, self.scale, self.base, self.pre,
             self.post, self.comb, self.mixes, self.inv, self.raw, self.output_sqrsum),
        )

    def sublayer_exchange(self, inbox):
        if self.inbox_pending and inbox.launch_sublayer is not None:
            self.inbox_pending = False
            return partial(inbox._exchange, stage=self.comb_stage)
        self._finish_join()
        return inbox

    def join(self) -> None:
        # AttentionBS2 calls join immediately before its bound exchange. The
        # inbox consumes this stage once, when it sees this owner's outputs.
        if self.inbox_pending and self.join_in_inbox:
            return
        self._finish_join()

    def _finish_join(self) -> None:
        if self.inbox_pending:
            self._comb_post()
            self.inbox_pending = False
        if self.pending:
            torch.cuda.current_stream(self.device).wait_event(self.combined)
            self.pending = False

    def reduce(
        self, residual: torch.Tensor, *, quantized=None, defer_join=False
    ) -> torch.Tensor:
        """Return the normalized mHC input. With defer_join, the sublayer exchange
        finishes the staged mixing matrix, or join() makes post and comb ready
        on the caller's stream before a standalone consumer reads them."""
        require_tensor(residual, (self.storage_rows, 4, 4096), torch.bfloat16, self.device, "residual")
        if quantized is not None:
            if not isinstance(quantized, (tuple, list)) or len(quantized) != 2:
                raise ValueError("quantized mHC requires (FP8 output, scales)")
            if self.head:
                raise ValueError("head mHC does not produce FP8 output")
            require_tensor(
                quantized[0], (self.storage_rows, 4096), torch.float8_e4m3fn, self.device, "mHC FP8"
            )
            require_tensor(
                quantized[1], (self.storage_rows, 128), torch.uint8, self.device, "mHC scales"
            )
            owned = (
                residual,
                self.fn,
                self.project_weight,
                self.scale,
                self.base,
                self.norm,
                self.parts,
                self.input_sqrsum,
                self.output_sqrsum,
                self.inv,
                self.mixes,
                self.pre,
                self.post,
                self.comb,
                self.raw,
                self.normalized,
                self.residual_out,
            )
            if self.comb_stage is not None:
                owned += (self.comb_stage,)
            for i, out in enumerate(quantized):
                lo, hi = (
                    out.data_ptr(),
                    out.data_ptr() + out.numel() * out.element_size(),
                )
                for value in owned + (quantized[1 - i],):
                    if (
                        lo < value.data_ptr() + value.numel() * value.element_size()
                        and value.data_ptr() < hi
                    ):
                        raise ValueError(
                            "mHC quantized outputs must not alias input/state or each other"
                        )
        if self.head:
            self.launch("HcHeadProject", (residual, self.fn, self.parts))
            self.launch("HcHeadScale", (residual, self.inv))
            self.launch(
                "HcHeadMix", (self.parts, self.inv, self.scale, self.base, self.pre)
            )
            self.launch(
                "HcHeadNorm",
                (residual, self.pre, self.norm, self.raw, self.normalized),
            )
            return self.normalized
        if self.fused:
            q, scales = (None, None) if quantized is None else quantized
            packed = self.project_weight is not self.fn
            name = "HcDraftReduce" if self.standalone_norm else "HcReduce"
            self.inbox_pending = defer_join and self.comb_stage is not None
            flags = int(quantized is not None) | (int(self.inbox_pending) << 1)
            if packed and self.standalone_norm:
                flags |= 4
            self.launch(
                "HcPackedReduce" if packed else name,
                (
                    residual,
                    self.project_weight,
                    self.parts,
                    self.input_sqrsum,
                    self.scale,
                    self.base,
                    self.pre,
                    self.post,
                    self.comb_stage if self.inbox_pending else self.comb,
                    self.mixes,
                    self.inv,
                    self.raw,
                    self.output_sqrsum,
                    self.norm,
                    self.normalized,
                    q,
                    scales,
                    self.sync,
                ),
                flags,
            )
            if self.inbox_pending:
                return self.normalized
            if self.rows in (4, 6, 8, 12, 16, 18, 24):
                # Brief v45: jobs 0 and 33 after the reduce completes, beside the main chain.
                self.reduced.record(torch.cuda.current_stream(self.device))
                side = _side_stream(self.device)
                with torch.cuda.stream(side):
                    side.wait_event(self.reduced)
                    self._comb_post()
                    self.combined.record(side)
                self.pending = True
                if not defer_join:
                    self.join()
            return self.normalized
        self.launch("HcProject", (residual, self.fn, self.parts, self.input_sqrsum))
        self.launch(
            "HcMerge",
            (
                self.parts,
                self.input_sqrsum,
                self.scale,
                self.base,
                residual,
                self.pre,
                self.post,
                self.comb,
                self.mixes,
                self.inv,
                self.raw,
                self.output_sqrsum,
            ),
            int(self.standalone_norm),
        )
        tensors = (self.raw, self.output_sqrsum, self.norm, self.normalized)
        if self.standalone_norm:
            self.launch(
                "HcDraftNormPartials",
                tensors + ((None, None) if quantized is None else tuple(quantized)),
                int(quantized is not None),
            )
        elif quantized is None:
            self.launch("HcNorm", tensors)
        else:
            self.launch("HcNormQuant", tensors + tuple(quantized))
        return self.normalized

    def expand(self, output: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        if self.head:
            raise ValueError("head mHC only reduces residual streams")
        require_tensor(output, (self.storage_rows, 4096), torch.bfloat16, self.device, "output")
        require_tensor(residual, (self.storage_rows, 4, 4096), torch.bfloat16, self.device, "residual")
        if residual.data_ptr() == self.residual_out.data_ptr():
            raise ValueError(
                "hc_post requires a distinct input residual and output buffer"
            )
        self._finish_join()
        self.launch(
            "HcPost", (output, residual, self.post, self.comb, self.residual_out)
        )
        return self.residual_out
