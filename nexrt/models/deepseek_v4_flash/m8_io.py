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

"""Embedding, SGLang-compatible logits and greedy verification, M4/M6 TP8."""

import ctypes as ct
from functools import lru_cache, partial

from .cuda_build import storage_rows
import torch
import torch.distributed as dist
from .cuda_build import build_library
from . import cuda_ops as ops
from .m8_hc import HCM8
from .projection import Projection
from .validation import require_current_device, require_tensor


@lru_cache(None)
def library(rows=8, batch_size=1):
    lib = ct.CDLL(str(build_library("io_m8.cu", rows=rows, batch_size=batch_size)))
    lib.Greedy.argtypes = [ct.c_void_p] * 6 + [ct.c_int, ct.c_void_p]
    lib.Greedy.restype = ct.c_int
    lib.GreedyBatch.argtypes = [ct.c_void_p] * 7 + [ct.c_int, ct.c_void_p]
    lib.GreedyBatch.restype = ct.c_int
    lib.Prefix.argtypes = [ct.c_void_p] * 7
    lib.Prefix.restype = ct.c_int
    if rows == 8:
        lib.TreePrefix.argtypes = [ct.c_void_p] * 8
        lib.TreePrefix.restype = ct.c_int
    return lib


def load_global_weights(checkpoint, device, rank):
    if not 0 <= rank < 8:
        raise ValueError("Flash head rank must be in [0,8)")
    names = (
        "embed.weight",
        "head.weight",
        "hc_head_fn",
        "hc_head_scale",
        "hc_head_base",
        "norm.weight",
    )
    weights = {
        name: checkpoint.get(
            name,
            device,
            rows=slice(rank * 16160, (rank + 1) * 16160)
            if name == "head.weight"
            else None,
        )
        for name in names
    }
    weights["embedding_shards"] = checkpoint.embedding_shards
    return weights


class EmbeddingM8:
    def __init__(self, weight, *, shards, rows=8):
        self.rows = rows
        self.storage_rows = storage_rows(rows)
        self.launch = partial(ops.launch, rows=rows)
        self.device = weight.device
        require_current_device(self.device)
        self.shards = shards
        require_tensor(shards, (8,), torch.int64, self.device, "embedding peer pointers")
        require_tensor(weight, (16160, 4096), torch.bfloat16, self.device, "embedding")
        if weight.data_ptr() % 2:
            raise ValueError("BF16 embedding must be aligned")
        self.weight = weight
        self.residual = torch.empty(
            (self.storage_rows, 4, 4096), device=self.device, dtype=torch.bfloat16
        )
        self.status = torch.zeros(1, device=self.device, dtype=torch.int32)

    def __call__(self, ids):
        require_tensor(ids, (self.storage_rows,), torch.int64, self.device, "ids")
        ops.reset(self.status)
        self.launch("EmbedPeers", (self.shards, ids, self.residual, self.status))
        return self.residual


class HeadM8:
    def __init__(self, weights, process_group=None, *, rows=8):
        self.rows = rows
        self.storage_rows = storage_rows(rows)
        self.launch = partial(ops.launch, rows=rows)
        self.device = weights["head.weight"].device
        require_current_device(self.device)
        if not dist.is_initialized() or dist.get_world_size(process_group) != 8:
            raise ValueError("Flash head requires an initialized TP8 group")
        require_tensor(
            weights["head.weight"], (16160, 4096), torch.bfloat16, self.device, "head"
        )
        self.projection = Projection(weights["head.weight"], rows=rows, row_major_head=True)
        self.hc = HCM8(
            *(
                weights[k]
                for k in ("hc_head_fn", "hc_head_scale", "hc_head_base", "norm.weight")
            ),
            head=True,
            rows=rows,
        )
        self.group = process_group
        self.local_logits = torch.empty(
            (self.storage_rows, 16160), device=self.device, dtype=torch.float32
        )
        self.rank_logits = torch.empty(
            (8 * rows, 16160), device=self.device, dtype=torch.float32
        )
        self.logits = torch.empty((self.storage_rows, 129280), device=self.device, dtype=torch.float32)

    def __call__(self, residual):
        self.projection(self.hc.reduce(residual), None, self.local_logits)
        dist.all_gather_into_tensor(
            self.rank_logits, self.local_logits[: self.rows], group=self.group
        )
        # SGLang's default BF16 lm_head rounds before promoting logits to FP32.
        self.launch("GatherLogitsBf16", (self.rank_logits, self.logits))
        return self.logits


def _disjoint(left, right):
    lo, hi = left.data_ptr(), left.data_ptr() + left.numel() * left.element_size()
    if (
        lo < right.data_ptr() + right.numel() * right.element_size()
        and right.data_ptr() < hi
    ):
        raise ValueError("greedy inputs, status and writable outputs must be disjoint")


class GreedyVerifyM8:
    """temperature=0 argmax and linear-prefix decision; no cache commit or EOS stop.

    Input IDs are [anchor, proposal1, ..., proposal(M-1)]. Row j predicts the following token.
    count is matching draft tokens + one correction/bonus, hence 1..M on success.
    emitted[:count] are the output tokens, bonus is emitted[count-1].
    status bits: 1 invalid embedding ID, 2 nonfinite logits, 4 invalid decision
    IDs, 8 a block/communication status failed. Invalid rounds emit count=0.
    The caller resets status before each invocation (EmbeddingM8 does so).
    """

    def __init__(
        self,
        device,
        extra_statuses=(),
        *,
        synchronize_status=False,
        process_group=None,
        rows=8,
    ):
        self.device = torch.device(device)
        require_current_device(self.device)
        self.synchronize_status, self.group = synchronize_status, process_group
        if synchronize_status and (
            not dist.is_initialized() or dist.get_world_size(process_group) != 8
        ):
            raise ValueError("synchronized target sampling requires TP8")
        self.extra_statuses = tuple(extra_statuses)
        for status in self.extra_statuses:
            require_tensor(status, (1,), torch.int32, self.device, "extra status")
        self.status_ptrs = torch.tensor(
            [s.data_ptr() for s in self.extra_statuses],
            dtype=torch.int64,
            device=self.device,
        )
        self.values = torch.empty((8, 64), device=self.device, dtype=torch.float32)
        self.indices = torch.empty((8, 64), device=self.device, dtype=torch.int32)
        self.sampled = torch.empty((8,), device=self.device, dtype=torch.int64)
        self.count = torch.empty((1,), device=self.device, dtype=torch.int32)
        self.bonus = torch.empty((1,), device=self.device, dtype=torch.int64)
        self.emitted = torch.empty((8,), device=self.device, dtype=torch.int64)
        self.tree_meta = None
        self.lib = library(rows)

    def decide(self, ids, status):
        require_current_device(self.device)
        require_tensor(ids, (8,), torch.int64, self.device, "verify ids")
        require_tensor(status, (1,), torch.int32, self.device, "verify status")
        for output in (self.count, self.bonus, self.emitted):
            _disjoint(ids, output)
            _disjoint(status, output)
        _disjoint(status, ids)
        _disjoint(status, self.sampled)
        if self.tree_meta is not None:
            rc = self.lib.TreePrefix(
                *(
                    ct.c_void_p(t.data_ptr())
                    for t in (
                        ids,
                        self.sampled,
                        status,
                        self.count,
                        self.bonus,
                        self.emitted,
                        self.tree_meta,
                    )
                ),
                ct.c_void_p(torch.cuda.current_stream(self.device).cuda_stream),
            )
        else:
            rc = self.lib.Prefix(
                *(
                    ct.c_void_p(t.data_ptr())
                    for t in (
                        ids,
                        self.sampled,
                        status,
                        self.count,
                        self.bonus,
                        self.emitted,
                    )
                ),
                ct.c_void_p(torch.cuda.current_stream(self.device).cuda_stream),
            )
        if rc:
            raise RuntimeError(f"Flash prefix decision failed: CUDA error {rc}")
        return self.count

    def __call__(self, logits, ids, status):
        require_current_device(self.device)
        require_tensor(logits, (8, 129280), torch.float32, self.device, "logits")
        require_tensor(ids, (8,), torch.int64, self.device, "verify ids")
        require_tensor(status, (1,), torch.int32, self.device, "verify status")
        for output in (
            self.sampled,
            self.count,
            self.bonus,
            self.emitted,
            self.values,
            self.indices,
            self.status_ptrs,
        ):
            _disjoint(ids, output)
            _disjoint(status, output)
        _disjoint(status, ids)
        _disjoint(status, logits)
        for extra in self.extra_statuses:
            _disjoint(status, extra)
        rc = self.lib.Greedy(
            *(
                ct.c_void_p(t.data_ptr())
                for t in (
                    logits,
                    self.values,
                    self.indices,
                    self.sampled,
                    self.status_ptrs,
                    status,
                )
            ),
            len(self.extra_statuses),
            ct.c_void_p(torch.cuda.current_stream(self.device).cuda_stream),
        )
        if rc:
            raise RuntimeError(f"Flash greedy sampling failed: CUDA error {rc}")
        if self.synchronize_status:
            # Propagate any nonzero rank status before publishing decisions. MAX
            # retains an error mask; it is not an OR of every rank's error bits.
            dist.all_reduce(status, op=dist.ReduceOp.MAX, group=self.group)
        return self.decide(ids, status)
