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

"""Co-located Zero-Copy CUDA IPC Exporter & Importer for SGLang H200 DeepSeek-V4.1-Flash-1017.

In Co-located deployment (SGLang Prefill + dsv41_flash Decode on the same 8xH200 node):
  - SGLang H200 holds ~74.5 GiB/GPU of model weights:
      * 2x Engram tables (L1, L14, TP8 sharded via CUDA VMM POSIX_FD): 23.60 GiB/GPU
      * Non-Engram weights (Humming routed MXFP4 experts + BF16 wo_a + FP8 attn + embed/head/Markov): ~50.9 GiB/GPU
  - Standalone `dsv41_flash` holds ~60.2 GiB/GPU (36.6 GiB WGMMA-packed experts/attn + 23.6 GiB Engram).
  - This module exports SGLang's 23.60 GiB/GPU Engram tables via zero-copy CUDA VMM POSIX_FD
    (`cuMemExportToShareableHandle` / `SCM_RIGHTS`) AND SGLang's live V4.1 KV/state pools
    (40 target SWA, 3 draft SWA, 4 compressed KV, 4 MXFP4 Indexer K, 3 Ratio-2 CompressStatePool)
    via zero-copy CUDA IPC (`cuIpcGetMemHandle` / `cuIpcOpenMemHandle`).
  - `dsv41_flash` maps SGLang's Engram shards zero-copy (saving 23.60 GiB/GPU = 188.8 GiB/node!)
    and only loads its own 36.6 GiB/GPU non-Engram weights, fitting co-resident with SGLang on a
    single 8xH200 (141 GiB/GPU) with >20 GiB/GPU headroom for KV + decode scratch.
"""

from __future__ import annotations

import array
import ctypes as c
import json
import os
import socket
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from . import config as C
from .sglang_bridge import SglangV41PrefillState

_DRIVER = c.CDLL("libcuda.so.1")
_DTYPE_MAP = {
    "torch.uint8": torch.uint8,
    "torch.int8": torch.int8,
    "torch.int32": torch.int32,
    "torch.int64": torch.int64,
    "torch.float32": torch.float32,
    "torch.bfloat16": torch.bfloat16,
    "torch.float8_e4m3fn": torch.float8_e4m3fn,
    "torch.float8_e8m0fnu": torch.uint8,
}

_CU_MEM_HANDLE_TYPE_POSIX_FD = 1
_CU_MEM_LOCATION_TYPE_DEVICE = 1
_CU_MEM_ACCESS_PROT_READWRITE = 3
_ACTIVE_VMM_SERVERS: list["_VmmFdServer"] = []


class _CUmemLocation(c.Structure):
    _fields_ = [("type", c.c_int), ("id", c.c_int)]


class _CUmemAccessDesc(c.Structure):
    _fields_ = [("location", _CUmemLocation), ("flags", c.c_int)]


class _VmmFdServer:
    """Serves CUDA VMM POSIX file descriptors to co-located processes over a Unix domain socket."""

    def __init__(self, sock_path: Path, fds: list[int]):
        self.sock_path = Path(sock_path)
        self.fds = list(fds)
        self.sock_path.unlink(missing_ok=True)
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._sock.bind(str(self.sock_path))
        os.chmod(self.sock_path, 0o600)
        self._sock.listen(32)
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        anc = [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", self.fds))]
        while True:
            try:
                conn, _ = self._sock.accept()
            except OSError:
                break
            try:
                conn.settimeout(10.0)
                conn.sendmsg([b"VMM0"], anc)
                try:
                    conn.recv(1)
                except OSError:
                    pass
            finally:
                conn.close()


def export_tensor_ipc(tensor: torch.Tensor) -> dict[str, Any]:
    """Export one contiguous CUDA tensor via cuIpcGetMemHandle (requires native non-expandable allocator)."""
    t = tensor.detach()
    assert t.is_cuda and t.is_contiguous(), (t.device, t.shape, t.stride())
    ptr = int(t.data_ptr())
    base = c.c_uint64()
    size = c.c_size_t()
    handle = (c.c_char * 64)()
    rc1 = _DRIVER.cuMemGetAddressRange_v2(c.byref(base), c.byref(size), c.c_uint64(ptr))
    if rc1 != 0:
        raise RuntimeError(f"cuMemGetAddressRange_v2 failed: rc={rc1}")
    rc2 = _DRIVER.cuIpcGetMemHandle(c.byref(handle), base)
    if rc2 != 0:
        raise RuntimeError(
            f"cuIpcGetMemHandle failed: rc={rc2} "
            "(ensure PYTORCH_ALLOC_CONF=backend:native,expandable_segments:False)"
        )
    return {
        "shape": list(t.shape),
        "dtype": str(t.dtype),
        "nbytes": int(t.nbytes),
        "offset": int(ptr - base.value),
        "base": int(base.value),
        "handle": bytes(handle).hex(),
        "pid": os.getpid(),
    }


class _CudaIpcMemHandle(c.Structure):
    _fields_ = [("reserved", c.c_byte * 64)]


class IpcTensorBank:
    """Opens and caches CUDA IPC & CUDA VMM base allocations once per unique handle, returning Tensor views."""

    def __init__(self, device: torch.device):
        self.device = torch.device(device)
        self._opened_bases: dict[str, int] = {}
        self._vmm_mapped: dict[tuple[int, int], tuple[int, int]] = {}  # (peer_rank, fd_idx) -> (va, size)
        self._cudart = c.CDLL("libcudart.so")
        self._cudart.cudaIpcOpenMemHandle.argtypes = [c.POINTER(c.c_void_p), _CudaIpcMemHandle, c.c_uint]
        self._cudart.cudaIpcOpenMemHandle.restype = c.c_int
        self._cudart.cudaIpcCloseMemHandle.argtypes = [c.c_void_p]
        self._cudart.cudaIpcCloseMemHandle.restype = c.c_int

        self._drv = c.CDLL("libcuda.so.1")
        self._drv.cuMemImportFromShareableHandle.argtypes = [c.POINTER(c.c_uint64), c.c_void_p, c.c_int]
        self._drv.cuMemImportFromShareableHandle.restype = c.c_int
        self._drv.cuMemAddressReserve.argtypes = [
            c.POINTER(c.c_uint64), c.c_size_t, c.c_size_t, c.c_uint64, c.c_uint64
        ]
        self._drv.cuMemAddressReserve.restype = c.c_int
        self._drv.cuMemMap.argtypes = [c.c_uint64, c.c_size_t, c.c_size_t, c.c_uint64, c.c_uint64]
        self._drv.cuMemMap.restype = c.c_int
        self._drv.cuMemSetAccess.argtypes = [c.c_uint64, c.c_size_t, c.POINTER(_CUmemAccessDesc), c.c_size_t]
        self._drv.cuMemSetAccess.restype = c.c_int
        self._drv.cuMemRelease.argtypes = [c.c_uint64]
        self._drv.cuMemRelease.restype = c.c_int
        self._drv.cuMemUnmap.argtypes = [c.c_uint64, c.c_size_t]
        self._drv.cuMemUnmap.restype = c.c_int
        self._drv.cuMemAddressFree.argtypes = [c.c_uint64, c.c_size_t]
        self._drv.cuMemAddressFree.restype = c.c_int

    def open_view(self, desc: dict[str, Any]) -> torch.Tensor:
        h_hex = desc["handle"]
        base_va = self._opened_bases.get(h_hex)
        if base_va is None:
            raw = bytes.fromhex(h_hex)
            buf = _CudaIpcMemHandle.from_buffer_copy(raw)
            ptr_out = c.c_void_p()
            rc = self._cudart.cudaIpcOpenMemHandle(c.byref(ptr_out), buf, c.c_uint(1))
            if rc != 0:
                raise RuntimeError(f"cudaIpcOpenMemHandle failed: rc={rc}")
            base_va = int(ptr_out.value)
            self._opened_bases[h_hex] = base_va

        va = base_va + int(desc["offset"])
        dtype = _DTYPE_MAP[desc["dtype"]]
        shape = tuple(int(x) for x in desc["shape"])

        class _CudaArrayView:
            def __init__(self, ptr: int, shape_: tuple[int, ...], typestr: str):
                self.__cuda_array_interface__ = {
                    "shape": shape_,
                    "typestr": typestr,
                    "data": (ptr, False),
                    "version": 3,
                }

        # Wrap via raw uint8 view then reinterpret to exact dtype & shape (works for BF16/FP8 too!)
        u8 = torch.as_tensor(
            _CudaArrayView(va, (int(desc["nbytes"]),), "|u1"), device=self.device
        )
        return u8.view(dtype).reshape(shape)

    def _map_vmm_fd(self, fd: int, size: int) -> int:
        imp_h = c.c_uint64()
        rc = self._drv.cuMemImportFromShareableHandle(
            c.byref(imp_h), c.c_void_p(fd), c.c_int(_CU_MEM_HANDLE_TYPE_POSIX_FD)
        )
        if rc != 0:
            raise RuntimeError(f"cuMemImportFromShareableHandle(POSIX_FD) failed: rc={rc}")
        va = c.c_uint64()
        align = 2 * 1024 * 1024
        rc = self._drv.cuMemAddressReserve(c.byref(va), c.c_size_t(size), c.c_size_t(align), 0, 0)
        if rc != 0:
            self._drv.cuMemRelease(imp_h)
            raise RuntimeError(f"cuMemAddressReserve({size}) failed: rc={rc}")
        rc = self._drv.cuMemMap(va, c.c_size_t(size), 0, imp_h, 0)
        if rc != 0:
            self._drv.cuMemAddressFree(va, c.c_size_t(size))
            self._drv.cuMemRelease(imp_h)
            raise RuntimeError(f"cuMemMap({size}) failed: rc={rc}")
        desc = _CUmemAccessDesc(
            _CUmemLocation(_CU_MEM_LOCATION_TYPE_DEVICE, int(self.device.index)),
            _CU_MEM_ACCESS_PROT_READWRITE,
        )
        rc = self._drv.cuMemSetAccess(va, c.c_size_t(size), c.byref(desc), 1)
        self._drv.cuMemRelease(imp_h)
        if rc != 0:
            self._drv.cuMemUnmap(va, c.c_size_t(size))
            self._drv.cuMemAddressFree(va, c.c_size_t(size))
            raise RuntimeError(f"cuMemSetAccess(dev={self.device.index}) failed: rc={rc}")
        return int(va.value)

    def _ensure_peer_vmm_mapped(self, peer_rank: int, sock_path: str, sizes_by_idx: list[int]) -> None:
        if all((peer_rank, i) in self._vmm_mapped for i in range(len(sizes_by_idx))):
            return
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(30.0)
        s.connect(sock_path)
        fds = array.array("i")
        try:
            msg, ancdata, _, _ = s.recvmsg(16, socket.CMSG_SPACE(len(sizes_by_idx) * fds.itemsize))
            assert msg == b"VMM0", f"unexpected VMM handshake: {msg!r}"
            for cmsg_level, cmsg_type, cmsg_data in ancdata:
                if cmsg_level == socket.SOL_SOCKET and cmsg_type == socket.SCM_RIGHTS:
                    fds.frombytes(cmsg_data[: len(cmsg_data) - (len(cmsg_data) % fds.itemsize)])
            assert len(fds) == len(sizes_by_idx), (len(fds), len(sizes_by_idx))
            for idx, fd in enumerate(fds):
                try:
                    if (peer_rank, idx) not in self._vmm_mapped:
                        va = self._map_vmm_fd(int(fd), int(sizes_by_idx[idx]))
                        self._vmm_mapped[(peer_rank, idx)] = (va, int(sizes_by_idx[idx]))
                finally:
                    os.close(int(fd))
        finally:
            s.close()

    def import_vmm_engram_peers(
        self, ipc_dir: Path, layer_id: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Map all 8 TP ranks' SGLang Engram VMM shards zero-copy into this GPU's VA space.

        Returns `(embed_w_peers[8], embed_s_peers[8], shard_starts[8])` int64 device tensors.
        """
        w_ptrs: list[int] = []
        s_ptrs: list[int] = []
        starts: list[int] = []
        lid_key = str(layer_id)
        for p in range(C.TP_SIZE):
            meta = json.loads((ipc_dir / f"r{p}.json").read_text())
            vmm_map = meta.get("engram_vmm") or {}
            if lid_key not in vmm_map:
                raise RuntimeError(f"r{p}.json missing engram_vmm[{lid_key!r}]")
            info = vmm_map[lid_key]
            # Order all VMM allocations on this peer by fd_idx so one connect maps all layers
            ordered = sorted(vmm_map.values(), key=lambda x: int(x["fd_idx"]))
            sizes_by_idx = [int(x["size"]) for x in ordered]
            self._ensure_peer_vmm_mapped(p, meta["engram_vmm_sock"], sizes_by_idx)
            va, _ = self._vmm_mapped[(p, int(info["fd_idx"]))]
            rows = int(info["rows"])
            row_bytes = int(info["row_bytes"])
            assert row_bytes == C.ENGRAM_HEAD_DIM, (row_bytes, C.ENGRAM_HEAD_DIM)
            w_ptrs.append(va)
            s_ptrs.append(va + rows * row_bytes)
            starts.append(int(info["row_start"]))
        ew_peers = torch.tensor(w_ptrs, dtype=torch.int64, device=self.device)
        es_peers = torch.tensor(s_ptrs, dtype=torch.int64, device=self.device)
        shard_starts = torch.tensor(starts, dtype=torch.int64, device=self.device)
        return ew_peers, es_peers, shard_starts

    def close(self) -> None:
        for base_va in self._opened_bases.values():
            self._cudart.cudaIpcCloseMemHandle(c.c_void_p(base_va))
        self._opened_bases.clear()
        for va, size in self._vmm_mapped.values():
            self._drv.cuMemUnmap(c.c_uint64(va), c.c_size_t(size))
            self._drv.cuMemAddressFree(c.c_uint64(va), c.c_size_t(size))
        self._vmm_mapped.clear()


def export_sglang_v41_worker_ipc(worker: Any, ipc_dir: Path) -> Path:
    """Export live SGLang H200 V4.1 KV pools + Engram tables + shared weights to `ipc_dir/r{rank}.json`.

    Called inside SGLang's `DSparkWorkerV2.init_attention_backends` when `DSV41_COLOC_IPC_DIR` is set.
    """
    ipc_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    rank = dist.get_rank() if dist.is_initialized() else 0
    torch.cuda.synchronize()

    runner = worker.model_runner
    pool = runner.token_to_kv_pool
    draft_runner = (
        worker._kv_injector.draft_model_runner
        if hasattr(worker, "_kv_injector") and hasattr(worker._kv_injector, "draft_model_runner")
        else worker.draft_model_runner
    )
    draft_pool = draft_runner.token_to_kv_pool
    target_model = runner.model
    draft_model = worker.draft_model

    # 1. Live KV / SWA / Indexer / Ratio-2 state pools + req_to_token table
    src_layers = (2, 8, 14, 20)
    ratios = (2, 2, 2, 1)
    target_swa = [export_tensor_ipc(pool.get_swa_raw_buffer(l)) for l in range(C.LAYERS)]
    draft_swa = [export_tensor_ipc(draft_pool.get_swa_raw_buffer(s)) for s in range(C.DRAFT_LAYERS)]
    comp_kv = [export_tensor_ipc(pool.get_extra_key_buffer(l)) for l in src_layers]
    index_k = [export_tensor_ipc(pool.get_index_k_with_scale_buffer(l)) for l in src_layers]
    r2_states = [
        export_tensor_ipc(pool.get_attention_compress_states(l).kv_score_buffer.kv_score)
        for l in (2, 8, 14)
    ]
    req_to_token_desc = export_tensor_ipc(runner.req_to_token_pool.req_to_token)
    full_to_swa = getattr(pool, "full_to_swa_index_mapping", None)
    full_to_swa_desc = export_tensor_ipc(full_to_swa) if full_to_swa is not None else None

    # 2. High-footprint shared weights (Engram 23.60 GiB/GPU via VMM POSIX_FD + embed/head/Markov via IPC)
    shared_weights: dict[str, Any] = {}
    for name, tensor in (
        ("embed.weight", target_model.model.embed_tokens.weight),
        ("head.weight", target_model.lm_head.weight),
    ):
        try:
            shared_weights[name] = export_tensor_ipc(tensor)
        except Exception as e:
            print(f"[IPC r{rank}] skip legacy IPC for {name}: {e}", flush=True)
    if getattr(draft_model, "markov_head", None) is not None:
        for name, tensor in (
            ("markov_w1", draft_model.markov_head.markov_w1.weight),
            ("markov_w2", draft_model.markov_head.markov_w2.weight),
        ):
            try:
                shared_weights[name] = export_tensor_ipc(tensor)
            except Exception as e:
                print(f"[IPC r{rank}] skip legacy IPC for {name}: {e}", flush=True)

    engram_vmm: dict[str, Any] = {}
    engram_vmm_fds: list[int] = []
    engram_vmm_sock: str | None = None
    for lid in C.ENGRAM_LAYERS:
        eng_mod = getattr(target_model.model.layers[lid], "engram", None)
        emb = getattr(eng_mod, "embed", None) if eng_mod is not None else None
        if emb is None:
            continue
        peer = getattr(emb, "peer", None)
        if peer is not None and getattr(peer, "handle", None) is not None:
            from sglang.srt.utils.cuda_vmm_utils import _get_cuda_driver, check_drv

            drv = _get_cuda_driver()
            posix_t = drv.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
            fd = int(
                check_drv(
                    drv.cuMemExportToShareableHandle(peer.handle, posix_t, 0),
                    f"cuMemExportToShareableHandle(engram L{lid})",
                )
            )
            engram_vmm_fds.append(fd)
            engram_vmm[str(lid)] = {
                "fd_idx": len(engram_vmm_fds) - 1,
                "row_start": int(emb.row_start),
                "rows": int(emb.rows),
                "size": int(peer.size),
                "row_bytes": int(emb.row_bytes),
                "n_scales": int(emb.dim // 32),
            }
        elif getattr(emb, "weight", None) is not None and emb.weight.is_cuda:
            shared_weights[f"engram.{lid}.weight"] = export_tensor_ipc(emb.weight)
            sc = getattr(emb, "scale", None)
            if sc is not None and sc.is_cuda:
                shared_weights[f"engram.{lid}.scale"] = export_tensor_ipc(sc)

    if engram_vmm_fds:
        sock_path = ipc_dir / f"vmm_r{rank}.sock"
        _ACTIVE_VMM_SERVERS.append(_VmmFdServer(sock_path, engram_vmm_fds))
        engram_vmm_sock = str(sock_path)

    payload = {
        "rank": rank,
        "pid": os.getpid(),
        "kv_pools": {
            "target_swa_bufs": target_swa,
            "target_swa_page_size": int(pool.get_swa_key_page_size()),
            "target_swa_page_bytes": int(pool.get_swa_raw_buffer(0).shape[1]),
            "target_swa_ring_stride": (
                int(pool.request_window.spec.capacity)
                if getattr(pool, "request_window", None) is not None
                else 0
            ),
            "draft_swa_bufs": draft_swa,
            "draft_swa_page_size": int(draft_pool.get_swa_key_page_size()),
            "draft_swa_page_bytes": int(draft_pool.get_swa_raw_buffer(0).shape[1]),
            "draft_swa_ring_stride": int(getattr(draft_pool, "swa_req_ring_size", None) or 0),
            "comp_kv_bufs": comp_kv,
            "comp_kv_page_sizes": [int(pool.get_extra_key_page_size(l)) for l in src_layers],
            "comp_kv_page_bytes": [int(pool.get_extra_key_buffer(l).shape[1]) for l in src_layers],
            "index_k_bufs": index_k,
            "index_k_page_sizes": [int(pool.get_index_k_page_size(r)) for r in ratios],
            "ratio2_state_bufs": r2_states,
            "ratio2_ring_size": int(pool.get_attention_compress_states(2).ring_size),
            "req_to_token": req_to_token_desc,
            "full_to_swa_index_mapping": full_to_swa_desc,
        },
        "shared_weights": shared_weights,
        "engram_vmm": engram_vmm,
        "engram_vmm_sock": engram_vmm_sock,
    }
    out = ipc_dir / f"r{rank}.json"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload))
    tmp.replace(out)
    return out


def open_sglang_v41_kv_ipc(
    bank: IpcTensorBank, ipc_json: Path
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Open exported SGLang V4.1 KV pools + shared weights in the co-located dsv41_flash process."""
    meta = json.loads(ipc_json.read_text())
    kv = meta["kv_pools"]
    opened_kv = {
        "target_swa_bufs": [bank.open_view(d) for d in kv["target_swa_bufs"]],
        "target_swa_page_size": kv["target_swa_page_size"],
        "target_swa_page_bytes": kv["target_swa_page_bytes"],
        "target_swa_ring_stride": kv["target_swa_ring_stride"],
        "draft_swa_bufs": [bank.open_view(d) for d in kv["draft_swa_bufs"]],
        "draft_swa_page_size": kv["draft_swa_page_size"],
        "draft_swa_page_bytes": kv["draft_swa_page_bytes"],
        "draft_swa_ring_stride": kv["draft_swa_ring_stride"],
        "comp_kv_bufs": [bank.open_view(d) for d in kv["comp_kv_bufs"]],
        "comp_kv_page_sizes": kv["comp_kv_page_sizes"],
        "comp_kv_page_bytes": kv["comp_kv_page_bytes"],
        "index_k_bufs": [bank.open_view(d) for d in kv["index_k_bufs"]],
        "index_k_page_sizes": kv["index_k_page_sizes"],
        "ratio2_state_bufs": [bank.open_view(d) for d in kv["ratio2_state_bufs"]],
        "ratio2_ring_size": kv["ratio2_ring_size"],
        "req_to_token": bank.open_view(kv["req_to_token"]) if kv.get("req_to_token") else None,
        "full_to_swa_index_mapping": (
            bank.open_view(kv["full_to_swa_index_mapping"])
            if kv.get("full_to_swa_index_mapping")
            else None
        ),
    }
    opened_weights = {k: bank.open_view(d) for k, d in meta["shared_weights"].items()}
    return opened_kv, opened_weights
