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

"""Setup-only immutable packing and disjoint NVLS allocation for graph families.

No global torch allocator replacement. Outside the explicit context, existing
single-graph owners keep their native symmetric allocations and packing.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm

_CURRENT = ContextVar("dsv4_shared_setup", default=None)
_OVERFLOW = ContextVar("dsv4_symmetric_overflow", default=False)


@contextmanager
def symmetric_overflow():
    """Allow the current graph family's collective construction to add slabs."""
    token = _OVERFLOW.set(True)
    try:
        yield
    finally:
        _OVERFLOW.reset(token)


class SharedCheckpoint:
    """Keep immutable checkpoint tensors alive while constructing related owners."""

    def __init__(self, checkpoint):
        self.checkpoint, self.cache = checkpoint, {}

    def __getattr__(self, name):
        operation = getattr(self.checkpoint, name)
        if name not in ("get", "common", "moe"):
            return operation

        def cached(*args, **kwargs):
            key = (name, repr(args), repr(sorted(kwargs.items())))
            if key not in self.cache:
                self.cache[key] = operation(*args, **kwargs)
            return self.cache[key]

        return cached


def packed_tensor(source, tag, make):
    owner = _CURRENT.get()
    if owner is None:
        return make()
    key = (id(source), tag)
    if key not in owner.packed:
        # Hold the source as well: pointer/id reuse must not alias another weight.
        owner.packed[key] = (source, make())
    return owner.packed[key][1]


def symmetric_buffer(count, device, group):
    owner = _CURRENT.get()
    if owner is None:
        tensor = symm.empty(count, dtype=torch.int64, device=device)
        return tensor, symm.rendezvous(tensor, group.group_name)
    return owner.allocate(count, device, group)


class SharedSetup:
    """One collective construction context; slices stay alive with their handles."""

    def __init__(self, device, group=None, *, capacity_bytes=544 * 1024 * 1024):
        self.device = torch.device(device)
        self.group = dist.group.WORLD if group is None else group
        if capacity_bytes <= 0 or capacity_bytes % 256:
            raise ValueError("symmetric arena capacity must be positive and 256B aligned")
        self.used, self.layout, self.packed = 0, [], {}
        self.slabs = []
        self.total_allocated_words = 0
        self.token = None
        self._add_slab(capacity_bytes // 8)

    def _add_slab(self, words):
        self.storage = symm.empty(words, dtype=torch.int64, device=self.device)
        self.handle = symm.rendezvous(self.storage, self.group.group_name)
        if not self.handle.multicast_ptr:
            raise RuntimeError("shared DSpark requires an NVLS multicast arena")
        self.slabs.append((self.storage, self.handle))
        self.layout.append(("slab", words))
        self.total_allocated_words += words
        self.slab_used = 0

    def allocate(self, count, device, group):
        if torch.device(device) != self.device or group is not self.group or count <= 0:
            raise ValueError("symmetric arena allocation device/group/count mismatch")
        start = (self.slab_used + 31) // 32 * 32
        stop = start + count
        if stop > self.storage.numel():
            if not _OVERFLOW.get():
                raise RuntimeError("shared DSpark symmetric arena exhausted")
            # Bound unused reservation when an existing 1536 MiB arena spills.
            words = max(min(self.storage.numel(), 512 * 1024**2 // 8), (count + 31) // 32 * 32)
            self._add_slab(words)
            start, stop = 0, count
        tensor = self.storage[start:stop]
        handle = SimpleNamespace(
            multicast_ptr=int(self.handle.multicast_ptr) + start * 8,
            owner=self,
        )
        self.used += stop - self.slab_used
        self.slab_used = stop
        self.layout.append((start, count))
        return tensor, handle

    def __enter__(self):
        if _CURRENT.get() is not None or self.token is not None:
            raise RuntimeError("shared setup contexts cannot nest or reenter")
        self.token = _CURRENT.set(self)
        return self

    def __exit__(self, kind, value, traceback):
        _CURRENT.reset(self.token)
        self.token = None
        if kind is None:
            layouts = [None] * dist.get_world_size(self.group)
            dist.all_gather_object(layouts, self.layout, group=self.group)
            if any(layout != self.layout for layout in layouts):
                raise RuntimeError("NVLS arena layout differs across ranks")
        # Owners retain the packed tensors. The construction cache need not hold
        # their original checkpoint tensors after all related models are built.
        self.packed.clear()
