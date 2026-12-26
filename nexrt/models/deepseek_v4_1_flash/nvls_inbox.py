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

"""NVLS multicast symmetric memory arena and NVLink peer-pointer tables for TP=8 on H200."""

from __future__ import annotations

import ctypes
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm


def enable_p2p_access() -> None:
    """Enable direct NVLink P2P access between all visible GPUs in the process."""
    # In multi-process TP=8, symm.rendezvous / cudaIpc handles peer mapping automatically.
    pass


class NvlsArena:
    """Single collective NVLS multicast slab carved into 256B-aligned inbox buffers.

    One `symm.rendezvous` call sets up multicast + unicast peer mappings for all
    inboxes (attention, MoE, Engram, verify, Markov) with zero overhead.
    """

    def __init__(self, device: torch.device, group=None, capacity_bytes: int = 256 * 1024 * 1024):
        self.device = torch.device(device)
        self.group = dist.group.WORLD if group is None else group
        self.world_size = dist.get_world_size(self.group)
        self.rank = dist.get_rank(self.group)
        assert self.world_size == 8, f"NvlsArena requires TP=8, got {self.world_size}"
        assert capacity_bytes % 256 == 0
        self.storage = symm.empty(capacity_bytes // 8, dtype=torch.int64, device=self.device)
        self.storage.zero_()
        self.handle = symm.rendezvous(self.storage, self.group.group_name)
        self.multicast_base = int(self.handle.multicast_ptr or 0)
        if not self.multicast_base:
            raise RuntimeError("H200 NVLS multicast mapping unavailable on symmetric arena")
        self.used_words = 0

    def alloc_u64(self, num_u64: int) -> tuple[torch.Tensor, int]:
        """Allocate `num_u64` 8-byte words aligned to 256B; return (local_tensor, multicast_ptr)."""
        start = ((self.used_words + 31) // 32) * 32
        stop = start + num_u64
        if stop > self.storage.numel():
            raise RuntimeError(
                f"NvlsArena exhausted: requested {stop * 8} B > {self.storage.numel() * 8} B"
            )
        self.used_words = stop
        t = self.storage[start:stop]
        t.zero_()
        mc_ptr = self.multicast_base + start * 8
        return t, mc_ptr


def alloc_peer_mapped_tensor(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
    group=None,
) -> tuple[torch.Tensor, torch.Tensor, object]:
    """Allocate a TP-sharded tensor backed by symmetric memory so every rank gets direct NVLink VAs.

    Returns:
      local_tensor: tensor of `shape` and `dtype` on `device`
      peer_ptrs: int64[8] device tensor of `uintptr_t` pointing to each rank's shard
      handle: symmetric-memory handle (MUST stay alive while `peer_ptrs` is used!)
    """
    group = dist.group.WORLD if group is None else group
    world_size = dist.get_world_size(group)
    assert world_size == 8, f"Expected TP=8, got {world_size}"
    local = symm.empty(shape, dtype=dtype, device=device)
    handle = symm.rendezvous(local, group.group_name)
    ptrs = [int(p) for p in handle.buffer_ptrs]
    assert len(ptrs) == 8 and all(p != 0 for p in ptrs), f"Invalid peer buffer_ptrs: {ptrs}"
    peer_ptrs = torch.tensor(ptrs, dtype=torch.int64, device=device)
    return local, peer_ptrs, handle


class _CudaIpcMemHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_byte * 64)]


class IpcPeerBuffer:
    """Dedicated cudaMalloc buffer shared across TP=8 via cudaIpc (by-value handle!)."""

    def __init__(self, nbytes: int, device: torch.device, group=None):
        self.group = dist.group.WORLD if group is None else group
        self.world_size = dist.get_world_size(self.group)
        self.rank = dist.get_rank(self.group)
        self.device = torch.device(device)
        self.nbytes = int(nbytes)
        assert self.world_size == 8

        self.cudart = ctypes.CDLL("libcudart.so")
        self.cudart.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        self.cudart.cudaMalloc.restype = ctypes.c_int
        self.cudart.cudaFree.argtypes = [ctypes.c_void_p]
        self.cudart.cudaFree.restype = ctypes.c_int
        self.cudart.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        self.cudart.cudaMemcpy.restype = ctypes.c_int
        self.cudart.cudaMemset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
        self.cudart.cudaMemset.restype = ctypes.c_int
        self.cudart.cudaIpcGetMemHandle.argtypes = [ctypes.POINTER(_CudaIpcMemHandle), ctypes.c_void_p]
        self.cudart.cudaIpcGetMemHandle.restype = ctypes.c_int
        self.cudart.cudaIpcOpenMemHandle.argtypes = [
            ctypes.POINTER(ctypes.c_void_p), _CudaIpcMemHandle, ctypes.c_uint
        ]
        self.cudart.cudaIpcOpenMemHandle.restype = ctypes.c_int
        self.cudart.cudaIpcCloseMemHandle.argtypes = [ctypes.c_void_p]
        self.cudart.cudaIpcCloseMemHandle.restype = ctypes.c_int

        self.local_ptr = ctypes.c_void_p()
        rc = self.cudart.cudaMalloc(ctypes.byref(self.local_ptr), self.nbytes)
        if rc != 0:
            raise RuntimeError(f"cudaMalloc({self.nbytes}) failed with rc={rc}")
        self.cudart.cudaMemset(self.local_ptr, 0, self.nbytes)
        torch.cuda.synchronize(self.device)

        h = _CudaIpcMemHandle()
        rc = self.cudart.cudaIpcGetMemHandle(ctypes.byref(h), self.local_ptr)
        if rc != 0:
            raise RuntimeError(f"cudaIpcGetMemHandle failed with rc={rc}")
        local_bytes = bytes(h)
        all_handles = [None] * self.world_size
        dist.all_gather_object(all_handles, local_bytes, group=self.group)

        ptrs = []
        self.opened: list[ctypes.c_void_p] = []
        for r in range(self.world_size):
            if r == self.rank:
                ptrs.append(int(self.local_ptr.value))
            else:
                rh = _CudaIpcMemHandle.from_buffer_copy(all_handles[r])
                p_out = ctypes.c_void_p()
                rc = self.cudart.cudaIpcOpenMemHandle(
                    ctypes.byref(p_out), rh, ctypes.c_uint(1)  # cudaIpcMemLazyEnablePeerAccess
                )
                if rc != 0:
                    raise RuntimeError(f"cudaIpcOpenMemHandle(rank={r}) failed with rc={rc}")
                ptrs.append(int(p_out.value))
                self.opened.append(p_out)
        self.peer_ptrs = torch.tensor(ptrs, dtype=torch.int64, device=self.device)

    def copy_from_cpu(self, cpu_tensor: torch.Tensor) -> None:
        t = cpu_tensor.contiguous()
        nb = t.numel() * t.element_size()
        assert nb <= self.nbytes, (nb, self.nbytes)
        # cudaMemcpyHostToDevice = 1
        rc = self.cudart.cudaMemcpy(self.local_ptr, ctypes.c_void_p(t.data_ptr()), nb, 1)
        if rc != 0:
            raise RuntimeError(f"cudaMemcpy(H2D, {nb}B) failed with rc={rc}")


def alloc_ipc_peer_mapped_tensor(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
    group=None,
) -> tuple[IpcPeerBuffer, torch.Tensor, IpcPeerBuffer]:
    """Allocate a dedicated cudaMalloc buffer shared across TP=8 via cudaIpc."""
    nbytes = int(torch.empty(0, dtype=dtype).element_size())
    for s in shape:
        nbytes *= int(s)
    buf = IpcPeerBuffer(nbytes, device, group)
    return buf, buf.peer_ptrs, buf
