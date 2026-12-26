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

"""Two independent prefix decisions after one batched vocabulary scan."""
import ctypes as ct

from .cuda_build import storage_rows
import torch
import torch.distributed as dist
from .m8_io import library, _disjoint
from .validation import require_current_device, require_tensor


class GreedyVerifyBS2:
    def __init__(self, device, extra_statuses=(), *, process_group=None, rows, batch_size=2):
        if rows not in (4, 6) and not (batch_size == 2 and rows == 8):
            raise ValueError('BS2 verify requires M4/M6 (or BS2 M8)')
        self.rows, self.storage_rows = rows, storage_rows(batch_size * rows)
        self.device, self.group = torch.device(device), process_group
        self.extra_statuses = tuple(extra_statuses)
        for status in self.extra_statuses:
            require_tensor(status, (1,), torch.int32, self.device, 'extra status')
        self.status_ptrs = torch.tensor([s.data_ptr() for s in self.extra_statuses],
                                       dtype=torch.int64, device=self.device)
        def empty(shape, dtype):
            return torch.empty(shape, device=self.device, dtype=dtype)
        self.values = empty((self.storage_rows, 64), torch.float32)
        self.indices = empty((self.storage_rows, 64), torch.int32)
        self.sampled = empty((self.storage_rows,), torch.int64)
        self.count = empty((batch_size,), torch.int32)
        self.bonus = empty((batch_size,), torch.int64)
        self.emitted = empty((batch_size, rows), torch.int64)
        self.tree_meta = None
        self.lib = library(rows, batch_size=batch_size)

    def _call(self, name, tensors, *scalars):
        rc = getattr(self.lib, name)(*(t.data_ptr() for t in tensors), *scalars,
                          torch.cuda.current_stream(self.device).cuda_stream)
        if rc:
            raise RuntimeError(f'BS2 {name}: CUDA error {rc}')

    def __call__(self, logits, ids, status):
        require_current_device(self.device)
        require_tensor(logits, (self.storage_rows, 129280), torch.float32, self.device, 'logits')
        require_tensor(ids, (self.storage_rows,), torch.int64, self.device, 'verify ids')
        require_tensor(status, (1,), torch.int32, self.device, 'status')
        for output in (self.sampled, self.count, self.bonus, self.emitted,
                       self.values, self.indices, self.status_ptrs):
            _disjoint(ids, output)
            _disjoint(status, output)
            _disjoint(logits, output)
        _disjoint(status, ids)
        _disjoint(status, logits)
        for extra in self.extra_statuses:
            _disjoint(status, extra)
        self._call('GreedyBatch', (logits, self.values, self.indices, self.sampled,
                             self.status_ptrs, status, ids), len(self.extra_statuses))
        dist.all_reduce(status, op=dist.ReduceOp.MAX, group=self.group)
        if self.tree_meta is not None:
            self._call('TreePrefix', (ids, self.sampled, status, self.count, self.bonus, self.emitted, self.tree_meta))
        else:
            self._call('Prefix', (ids, self.sampled, status, self.count, self.bonus, self.emitted))
        return self.count
