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

"""Co-located SGLang Prefill -> dsv41_flash Decode Bridge & Dynamic BS<=4 Multi-Bucket Scheduler.

Provides three production building blocks for single-node 8xH200 Co-located serving:
  1. `KvBridgeV41`: SM90 GPU kernels that ingest live SGLang H200 KVLayout.V4
     (584 B/tok: 448 FP8 nope + 64 BF16 rope + 7 UE8M0 scales), MXFP4 Indexer K
     (68 B/tok), and Ratio-2 CompressStatePool into dsv41_flash's native BF16 SWA rings
     and compact NVFP4 (288 B/tok) compressed KV pools, plus deterministic Engram 3-token
     history reconstruction from the last 3 prompt token IDs.
  2. `SglangV41IpcWeightExporter` / `import_shared_nonrouted_weights`: Zero-copy CUDA IPC
     sharing of Engram tables (23.60 GiB/GPU) and non-routed parameters (~2.5 GiB/GPU)
     between co-located SGLang Prefill and dsv41_flash Decode workers so total co-located
     HBM footprint stays ~47.6 GiB / 141 GiB/GPU (>90 GiB free for KV cache).
  3. `DynamicDecodeBatcher`: Manages a shared 4-slot NVFP4/BF16 KV pool across pre-captured
     0-host-node BS=1, 2, 3, 4 CUDA Graphs, supporting dynamic request admission and EOS
     retirement with zero wasted padding compute.
"""

from __future__ import annotations

import ctypes
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from . import config as C
from .cuda_build import build_so
from .engine import DSparkV41Engine, _check_rc
from .weights import ModelWeights

VP = ctypes.c_void_p
I32 = ctypes.c_int
U32 = ctypes.c_uint32
U64 = ctypes.c_uint64
SIZE_T = ctypes.c_size_t


class KvBridgeKernels:
    """Typed ctypes handle for `kv_bridge_v41.cu` (compiled once, batch-independent)."""

    def __init__(self):
        self.lib = build_so("kv_bridge_v41.cu", rows=1, batch_size=1)
        self.lib.IngestSglangV4SwaToRing.argtypes = [
            VP, I32, I32, I32, VP, I32, I32, I32, I32, I32, VP, VP
        ]
        self.lib.IngestSglangV4SwaToRing.restype = I32

        self.lib.IngestSglangV4CompToNvfp4.argtypes = [
            VP, I32, I32, VP, I32, I32, I32, I32, I32, VP, VP, VP
        ]
        self.lib.IngestSglangV4CompToNvfp4.restype = I32

        self.lib.IngestSglangV4IndexerK.argtypes = [
            VP, I32, VP, I32, I32, I32, I32, VP, VP, VP
        ]
        self.lib.IngestSglangV4IndexerK.restype = I32

        self.lib.IngestSglangRatio2Pending.argtypes = [
            VP, I32, I32, I32, VP, VP, VP
        ]
        self.lib.IngestSglangRatio2Pending.restype = I32

        self.lib.NvlsAllGatherStripeWave.argtypes = [
            VP, U64, SIZE_T, VP, VP, SIZE_T, SIZE_T, VP, U64, VP, U64, U32, VP, VP, VP
        ]
        self.lib.NvlsAllGatherStripeWave.restype = I32


@dataclass
class SglangV41PrefillState:
    """Exact live tensor views of one SGLang H200 DeepSeek-V4.1-Flash-1017 KV/state snapshot.

    Works identically for:
      - In-process co-located SGLang Prefill (`token_to_kv_pool` + `draft_token_to_kv_pool`)
      - Cross-process CUDA IPC co-located SGLang Prefill (opened IPC buffers)
      - PD-disaggregated Decode landing buffers received over Mooncake / NIXL RDMA!
    """
    # 40 target SWA KVLayout.V4 buffers: list of uint8[num_pages, swa_page_bytes]
    target_swa_bufs: list[torch.Tensor]
    target_swa_page_size: int
    target_swa_page_bytes: int
    # Either ring-addressed (bounded replay: loc = req_pool_idx * ring_stride + pos % ring_stride)
    # OR paged-addressed (target_swa_locs: int32[seq_len] on GPU)
    target_swa_locs: torch.Tensor | None = None
    target_req_pool_idx: int = 0
    target_swa_ring_stride: int = 0

    # 3 draft SWA KVLayout.V4 buffers: list of uint8[num_pages, draft_page_bytes]
    draft_swa_bufs: list[torch.Tensor] | None = None
    draft_swa_page_size: int = 1
    draft_swa_page_bytes: int = 584
    draft_swa_locs: torch.Tensor | None = None
    draft_req_pool_idx: int = 0
    draft_swa_ring_stride: int = 0

    # 4 compressed KVLayout.V4 buffers in order [L2(r=2), L8(r=2), L14(r=2), L20(r=1)]
    comp_kv_bufs: list[torch.Tensor] | None = None
    comp_kv_page_sizes: list[int] | None = None     # [full_ps//2, full_ps//2, full_ps//2, full_ps]
    comp_kv_page_bytes: list[int] | None = None
    comp_locs: list[torch.Tensor | None] | None = None  # optional int32[num_comp_slots] per src

    # 4 MXFP4 Indexer K buffers in order [L2(r=2), L8(r=2), L14(r=2), L20(r=1)]
    # Each buffer is uint8[num_index_pages, idx_page_size * 68]
    index_k_bufs: list[torch.Tensor] | None = None
    index_k_page_sizes: list[int] | None = None

    # 3 Ratio-2 CompressStatePool buffers [L2, L8, L14], each float32[size, 1024]
    ratio2_state_bufs: list[torch.Tensor] | None = None
    ratio2_state_loc: int = -1  # req_pool_idx * ring_size + ((seq_len - 1) % ring_size) when seq_len%2==1


class KvBridgeV41:
    """High-speed SM90 bridge from SGLang H200 Prefill state into a `DSparkV41Engine` slot."""

    def __init__(self, device: torch.device, engram_meta: dict[str, Any] | None = None):
        self.device = torch.device(device)
        self.k = KvBridgeKernels()
        self.engram_meta = engram_meta
        self._token_map_cpu: torch.Tensor | None = (
            engram_meta["token_map"].cpu() if engram_meta is not None else None
        )
        self._pad_c: int = int(engram_meta["pad_compressed_id"]) if engram_meta is not None else 0

    def compute_engram_history(self, last_prompt_tokens: list[int]) -> list[int]:
        """Compute exact rolling 3-token compressed Engram history from prompt tail (zero GPU state!)."""
        if self._token_map_cpu is None:
            return [0, 0, 0]
        hist = [self._pad_c, self._pad_c, self._pad_c]
        tail = last_prompt_tokens[-3:]
        for i, tok in enumerate(tail):
            hist[3 - len(tail) + i] = int(self._token_map_cpu[int(tok)])
        return hist

    def ingest_slot(
        self,
        engine: DSparkV41Engine,
        dst_slot: int,
        state: SglangV41PrefillState,
        seq_len: int,
        anchor_token: int,
        last_prompt_tokens: list[int],
        *,
        max_new_tokens: int = 512,
        ignore_eos: bool = False,
        fixed_al: int = 0,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Ingest one complete SGLang H200 Prefill request into `engine` at `dst_slot`."""
        assert 0 <= dst_slot < engine.bs
        assert seq_len <= engine.max_seq_len
        st = torch.cuda.current_stream(self.device) if stream is None else stream
        sp = st.cuda_stream
        t_layer_stride = engine.target_rings.stride(0) // (C.SPEC_WINDOW_SLOTS * C.HEAD_DIM)
        d_layer_stride = engine.draft_rings.stride(0) // (C.SPEC_WINDOW_SLOTS * C.HEAD_DIM)
        p_layer_stride = engine.pending_kv.stride(0) // C.HEAD_DIM

        with torch.cuda.stream(st):
            # 1. Target 40-layer SWA KVLayout.V4 -> BF16 ring (last min(seq_len, 128) tokens)
            t_ptrs = torch.tensor(
                [int(b.data_ptr()) for b in state.target_swa_bufs],
                dtype=torch.uint64,
                device=self.device,
            )
            t_ptrs.record_stream(st)
            if state.target_swa_locs is not None:
                state.target_swa_locs.record_stream(st)
            _check_rc(
                self.k.lib.IngestSglangV4SwaToRing(
                    t_ptrs.data_ptr(),
                    len(state.target_swa_bufs),
                    state.target_swa_page_size,
                    state.target_swa_page_bytes,
                    state.target_swa_locs.data_ptr() if state.target_swa_locs is not None else 0,
                    state.target_req_pool_idx,
                    state.target_swa_ring_stride,
                    seq_len,
                    dst_slot,
                    t_layer_stride,
                    engine.target_rings.data_ptr(),
                    sp,
                ),
                "IngestSglangV4SwaToRing(target)",
            )

            # 2. Draft 3-layer SWA KVLayout.V4 -> BF16 draft_rings
            if state.draft_swa_bufs is not None and engine.has_draft:
                d_ptrs = torch.tensor(
                    [int(b.data_ptr()) for b in state.draft_swa_bufs],
                    dtype=torch.uint64,
                    device=self.device,
                )
                d_ptrs.record_stream(st)
                if state.draft_swa_locs is not None:
                    state.draft_swa_locs.record_stream(st)
                _check_rc(
                    self.k.lib.IngestSglangV4SwaToRing(
                        d_ptrs.data_ptr(),
                        len(state.draft_swa_bufs),
                        state.draft_swa_page_size,
                        state.draft_swa_page_bytes,
                        state.draft_swa_locs.data_ptr() if state.draft_swa_locs is not None else 0,
                        state.draft_req_pool_idx,
                        state.draft_swa_ring_stride,
                        seq_len,
                        dst_slot,
                        d_layer_stride,
                        engine.draft_rings.data_ptr(),
                        sp,
                    ),
                    "IngestSglangV4SwaToRing(draft)",
                )

            # 3. 4 Compressed KV pools (L2,L8,L14 r=2; L20 r=1): KVLayout.V4 (584 B) -> NVFP4 (288 B)
            ratios = (2, 2, 2, 1)
            if state.comp_kv_bufs is not None:
                assert state.comp_kv_page_sizes is not None and state.comp_kv_page_bytes is not None
                for src_idx, ratio in enumerate(ratios):
                    n_comp = seq_len // ratio
                    if n_comp <= 0:
                        continue
                    loc_t = state.comp_locs[src_idx] if state.comp_locs is not None else None
                    if loc_t is not None:
                        loc_t.record_stream(st)
                    _check_rc(
                        self.k.lib.IngestSglangV4CompToNvfp4(
                            state.comp_kv_bufs[src_idx].data_ptr(),
                            state.comp_kv_page_sizes[src_idx],
                            state.comp_kv_page_bytes[src_idx],
                            loc_t.data_ptr() if loc_t is not None else 0,
                            0,
                            n_comp,
                            dst_slot,
                            engine.bs,
                            engine.max_comp_cap,
                            engine.ckv_data[src_idx].data_ptr(),
                            engine.ckv_scale[src_idx].data_ptr(),
                            sp,
                        ),
                        f"IngestSglangV4CompToNvfp4(src={src_idx})",
                    )

            # 4. 4 MXFP4 Indexer K pools (68 B/slot, exact bit-identical gather)
            if state.index_k_bufs is not None:
                assert state.index_k_page_sizes is not None
                for src_idx, ratio in enumerate(ratios):
                    n_comp = seq_len // ratio
                    if n_comp <= 0:
                        continue
                    loc_t = state.comp_locs[src_idx] if state.comp_locs is not None else None
                    if loc_t is not None:
                        loc_t.record_stream(st)
                    _check_rc(
                        self.k.lib.IngestSglangV4IndexerK(
                            state.index_k_bufs[src_idx].data_ptr(),
                            state.index_k_page_sizes[src_idx],
                            loc_t.data_ptr() if loc_t is not None else 0,
                            0,
                            n_comp,
                            dst_slot,
                            engine.max_comp_cap,
                            engine.ik_data[src_idx].data_ptr(),
                            engine.ik_scale[src_idx].data_ptr(),
                            sp,
                        ),
                        f"IngestSglangV4IndexerK(src={src_idx})",
                    )

            # 5. 3 Ratio-2 pending compressor states (only non-empty when seq_len % 2 == 1)
            if state.ratio2_state_bufs is not None and (seq_len % 2 == 1) and state.ratio2_state_loc >= 0:
                s_ptrs = torch.tensor(
                    [int(b.data_ptr()) for b in state.ratio2_state_bufs],
                    dtype=torch.uint64,
                    device=self.device,
                )
                st_loc = state.ratio2_state_loc
            else:
                s_ptrs = torch.zeros((3,), dtype=torch.uint64, device=self.device)
                st_loc = -1
            s_ptrs.record_stream(st)
            _check_rc(
                self.k.lib.IngestSglangRatio2Pending(
                    s_ptrs.data_ptr(),
                    st_loc,
                    dst_slot,
                    p_layer_stride,
                    engine.pending_kv.data_ptr(),
                    engine.pending_sc.data_ptr(),
                    sp,
                ),
                "IngestSglangRatio2Pending",
            )

            # 6. Engram 3-token history + ctrl + initial verify_ids [anchor, NOISE, ..., NOISE]
            hist = self.compute_engram_history(last_prompt_tokens)
            engine.engram_history[dst_slot].copy_(
                torch.tensor(hist, dtype=torch.int32, device=self.device), non_blocking=True
            )
            ctrl_row = torch.zeros((16,), dtype=torch.int32, device=self.device)
            ctrl_row[0] = seq_len
            ctrl_row[1] = anchor_token
            ctrl_row[2] = 0
            ctrl_row[3] = max_new_tokens
            ctrl_row[4] = 0
            ctrl_row[5] = 0
            ctrl_row[6] = 0
            ctrl_row[7] = fixed_al
            ctrl_row[8] = C.EOS_ID
            ctrl_row[9] = 1 if ignore_eos else 0
            ctrl_row[10] = engine.max_seq_len
            ctrl_row[11] = anchor_token
            ctrl_row[12] = engine.max_out_tokens
            ctrl_row[14] = seq_len
            engine.ctrl[dst_slot].copy_(ctrl_row, non_blocking=True)
            engine.seq_lens[dst_slot] = seq_len
            vid_row = [anchor_token] + [C.DSPARK_NOISE_ID] * (engine.M - 1)
            engine.verify_ids[dst_slot * engine.M : (dst_slot + 1) * engine.M].copy_(
                torch.tensor(vid_row, dtype=torch.int64, device=self.device), non_blocking=True
            )
            if getattr(engine, "tree_mode", False):
                engine.reset_tree_slot(dst_slot, stream=st)

    def ingest_slot_striped(
        self,
        engine: DSparkV41Engine,
        dst_slot: int,
        state: SglangV41PrefillState,
        seq_len: int,
        anchor_token: int,
        last_prompt_tokens: list[int],
        broadcaster: Any,
        *,
        max_new_tokens: int = 512,
        ignore_eos: bool = False,
        fixed_al: int = 0,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Rail-Striped 1/8 RDMA ingest + hardware NVSwitch4 `multimem.st` AllGather!

        Each TP8 rank r in 0..7 converts ONLY its owned contiguous 1/8 page stripe
        `[r * ceil(P/8), min(P, (r+1) * ceil(P/8)))` of the 4 compressed KV pools (V4 584B ->
        NVFP4 288B) and 4 MXFP4 Indexer K pools (68B), then broadcasts all 8 compact stripes
        simultaneously over NVSwitch4 via `broadcaster.allgather_striped_tensor`.
        Non-striped tiny states (SWA rings, Ratio-2 pending, Engram history, ctrl) arrive
        identically on all 8 ranks and are ingested locally in lockstep.
        """
        assert 0 <= dst_slot < engine.bs
        assert seq_len <= engine.max_seq_len
        st = torch.cuda.current_stream(self.device) if stream is None else stream
        sp = st.cuda_stream
        rank = int(broadcaster.rank)
        t_layer_stride = engine.target_rings.stride(0) // (C.SPEC_WINDOW_SLOTS * C.HEAD_DIM)
        d_layer_stride = engine.draft_rings.stride(0) // (C.SPEC_WINDOW_SLOTS * C.HEAD_DIM)
        p_layer_stride = engine.pending_kv.stride(0) // C.HEAD_DIM

        with torch.cuda.stream(st):
            # 1. Target 40-layer SWA KVLayout.V4 -> BF16 ring (replicated across ranks)
            t_ptrs = torch.tensor(
                [int(b.data_ptr()) for b in state.target_swa_bufs],
                dtype=torch.uint64,
                device=self.device,
            )
            t_ptrs.record_stream(st)
            if state.target_swa_locs is not None:
                state.target_swa_locs.record_stream(st)
            _check_rc(
                self.k.lib.IngestSglangV4SwaToRing(
                    t_ptrs.data_ptr(),
                    len(state.target_swa_bufs),
                    state.target_swa_page_size,
                    state.target_swa_page_bytes,
                    state.target_swa_locs.data_ptr() if state.target_swa_locs is not None else 0,
                    state.target_req_pool_idx,
                    state.target_swa_ring_stride,
                    seq_len,
                    dst_slot,
                    t_layer_stride,
                    engine.target_rings.data_ptr(),
                    sp,
                ),
                "IngestSglangV4SwaToRing(target,striped)",
            )

            # 2. Draft 3-layer SWA KVLayout.V4 -> BF16 draft_rings
            if state.draft_swa_bufs is not None and engine.has_draft:
                d_ptrs = torch.tensor(
                    [int(b.data_ptr()) for b in state.draft_swa_bufs],
                    dtype=torch.uint64,
                    device=self.device,
                )
                d_ptrs.record_stream(st)
                if state.draft_swa_locs is not None:
                    state.draft_swa_locs.record_stream(st)
                _check_rc(
                    self.k.lib.IngestSglangV4SwaToRing(
                        d_ptrs.data_ptr(),
                        len(state.draft_swa_bufs),
                        state.draft_swa_page_size,
                        state.draft_swa_page_bytes,
                        state.draft_swa_locs.data_ptr() if state.draft_swa_locs is not None else 0,
                        state.draft_req_pool_idx,
                        state.draft_swa_ring_stride,
                        seq_len,
                        dst_slot,
                        d_layer_stride,
                        engine.draft_rings.data_ptr(),
                        sp,
                    ),
                    "IngestSglangV4SwaToRing(draft,striped)",
                )

            # 3 & 4. Rail-Striped 1/8 Compressed KV (V4 -> NVFP4) + Indexer K + NVSwitch4 AllGather!
            ratios = (2, 2, 2, 1)
            if state.comp_kv_bufs is not None:
                assert state.comp_kv_page_sizes is not None and state.comp_kv_page_bytes is not None
                full_ps = int(state.comp_kv_page_sizes[3])
                total_pages = (seq_len + full_ps - 1) // full_ps
                pages_per_rank = (total_pages + 7) // 8
                for src_idx, ratio in enumerate(ratios):
                    n_comp = seq_len // ratio
                    if n_comp <= 0:
                        continue
                    slots_per_page = int(state.comp_kv_page_sizes[src_idx])
                    slots_per_rank = pages_per_rank * slots_per_page
                    assert slots_per_rank % 4 == 0, (
                        f"Rail-striped NVLS requires slots_per_rank%4==0, got {slots_per_rank}"
                    )
                    n_aligned = slots_per_rank * 8
                    assert n_aligned <= engine.max_comp_cap, (
                        f"Rail-striped aligned slots {n_aligned} > max_comp_cap {engine.max_comp_cap}"
                    )
                    start_s = rank * slots_per_rank
                    end_s = min(n_comp, start_s + slots_per_rank)
                    cnt_s = max(0, end_s - start_s)

                    if cnt_s > 0:
                        loc_t = state.comp_locs[src_idx] if state.comp_locs is not None else None
                        if loc_t is not None:
                            loc_slice = loc_t[start_s:end_s]
                        else:
                            loc_slice = torch.arange(
                                start_s, end_s, dtype=torch.int32, device=self.device
                            )
                        loc_slice.record_stream(st)
                        _check_rc(
                            self.k.lib.IngestSglangV4CompToNvfp4(
                                state.comp_kv_bufs[src_idx].data_ptr(),
                                state.comp_kv_page_sizes[src_idx],
                                state.comp_kv_page_bytes[src_idx],
                                loc_slice.data_ptr(),
                                start_s,
                                cnt_s,
                                dst_slot,
                                engine.bs,
                                engine.max_comp_cap,
                                engine.ckv_data[src_idx].data_ptr(),
                                engine.ckv_scale[src_idx].data_ptr(),
                                sp,
                            ),
                            f"IngestSglangV4CompToNvfp4(striped,src={src_idx})",
                        )
                        if state.index_k_bufs is not None:
                            assert state.index_k_page_sizes is not None
                            _check_rc(
                                self.k.lib.IngestSglangV4IndexerK(
                                    state.index_k_bufs[src_idx].data_ptr(),
                                    state.index_k_page_sizes[src_idx],
                                    loc_slice.data_ptr(),
                                    start_s,
                                    cnt_s,
                                    dst_slot,
                                    engine.max_comp_cap,
                                    engine.ik_data[src_idx].data_ptr(),
                                    engine.ik_scale[src_idx].data_ptr(),
                                    sp,
                                ),
                                f"IngestSglangV4IndexerK(striped,src={src_idx})",
                            )

                    # Hardware NVSwitch4 multimem AllGather across all 8 GPUs (all ranks participate!)
                    broadcaster.allgather_striped_tensor(
                        engine.ckv_data[src_idx, dst_slot], n_aligned * 256, st
                    )
                    broadcaster.allgather_striped_tensor(
                        engine.ckv_scale[src_idx, dst_slot], n_aligned * 32, st
                    )
                    if state.index_k_bufs is not None:
                        broadcaster.allgather_striped_tensor(
                            engine.ik_data[src_idx, dst_slot], n_aligned * 64, st
                        )
                        broadcaster.allgather_striped_tensor(
                            engine.ik_scale[src_idx, dst_slot], n_aligned * 4, st
                        )

            # 5. 3 Ratio-2 pending compressor states (only non-empty when seq_len % 2 == 1)
            if state.ratio2_state_bufs is not None and (seq_len % 2 == 1) and state.ratio2_state_loc >= 0:
                s_ptrs = torch.tensor(
                    [int(b.data_ptr()) for b in state.ratio2_state_bufs],
                    dtype=torch.uint64,
                    device=self.device,
                )
                st_loc = state.ratio2_state_loc
            else:
                s_ptrs = torch.zeros((3,), dtype=torch.uint64, device=self.device)
                st_loc = -1
            s_ptrs.record_stream(st)
            _check_rc(
                self.k.lib.IngestSglangRatio2Pending(
                    s_ptrs.data_ptr(),
                    st_loc,
                    dst_slot,
                    p_layer_stride,
                    engine.pending_kv.data_ptr(),
                    engine.pending_sc.data_ptr(),
                    sp,
                ),
                "IngestSglangRatio2Pending(striped)",
            )

            # 6. Engram 3-token history + ctrl + initial verify_ids
            hist = self.compute_engram_history(last_prompt_tokens)
            engine.engram_history[dst_slot].copy_(
                torch.tensor(hist, dtype=torch.int32, device=self.device), non_blocking=True
            )
            ctrl_row = torch.zeros((16,), dtype=torch.int32, device=self.device)
            ctrl_row[0] = seq_len
            ctrl_row[1] = anchor_token
            ctrl_row[2] = 0
            ctrl_row[3] = max_new_tokens
            ctrl_row[4] = 0
            ctrl_row[5] = 0
            ctrl_row[6] = 0
            ctrl_row[7] = fixed_al
            ctrl_row[8] = C.EOS_ID
            ctrl_row[9] = 1 if ignore_eos else 0
            ctrl_row[10] = engine.max_seq_len
            ctrl_row[11] = anchor_token
            ctrl_row[12] = engine.max_out_tokens
            ctrl_row[14] = seq_len
            engine.ctrl[dst_slot].copy_(ctrl_row, non_blocking=True)
            engine.seq_lens[dst_slot] = seq_len
            vid_row = [anchor_token] + [C.DSPARK_NOISE_ID] * (engine.M - 1)
            engine.verify_ids[dst_slot * engine.M : (dst_slot + 1) * engine.M].copy_(
                torch.tensor(vid_row, dtype=torch.int64, device=self.device), non_blocking=True
            )
            if getattr(engine, "tree_mode", False):
                engine.reset_tree_slot(dst_slot, stream=st)


def extract_sglang_v41_prefill_state(
    target_pool: Any,
    draft_pool: Any | None,
    req_pool_idx: int,
    seq_len: int,
    req_to_token_row: torch.Tensor | None = None,
) -> SglangV41PrefillState:
    """Build `SglangV41PrefillState` directly from live SGLang `DeepSeekV4TokenToKVPool` objects.

    Supports both `--enable-decoder-swa-bounded-replay` (RequestWindow ring) and paged SWA pools.
    """
    target_swa_bufs = [target_pool.get_swa_raw_buffer(l) for l in range(C.LAYERS)]
    t_ps = int(target_pool.get_swa_key_page_size())
    t_pb = int(target_swa_bufs[0].shape[1])

    if getattr(target_pool, "request_window", None) is not None:
        t_locs = None
        t_ring_stride = int(target_pool.request_window.spec.capacity)
    elif getattr(target_pool, "swa_req_ring_size", None) is not None:
        t_locs = None
        t_ring_stride = int(target_pool.swa_req_ring_size)
    else:
        assert req_to_token_row is not None
        full_locs = req_to_token_row[:seq_len].to(torch.int32)
        t_locs = target_pool.full_to_swa_index_mapping[full_locs.long()].to(torch.int32)
        t_ring_stride = 0

    draft_swa_bufs = None
    d_ps, d_pb, d_locs, d_ring_stride = 1, 584, None, 0
    if draft_pool is not None:
        draft_swa_bufs = [draft_pool.get_swa_raw_buffer(s) for s in range(C.DRAFT_LAYERS)]
        d_ps = int(draft_pool.get_swa_key_page_size())
        d_pb = int(draft_swa_bufs[0].shape[1])
        if getattr(draft_pool, "swa_req_ring_size", None) is not None:
            d_ring_stride = int(draft_pool.swa_req_ring_size)
            d_locs = None
        elif getattr(draft_pool, "full_to_swa_index_mapping", None) is not None and req_to_token_row is not None:
            full_locs = req_to_token_row[:seq_len].to(torch.int32)
            d_locs = draft_pool.full_to_swa_index_mapping[full_locs.long()].to(torch.int32)
        else:
            d_locs = t_locs

    src_layers = (2, 8, 14, 20)
    ratios = (2, 2, 2, 1)
    comp_kv_bufs = [target_pool.get_extra_key_buffer(l) for l in src_layers]
    comp_kv_page_sizes = [int(target_pool.get_extra_key_page_size(l)) for l in src_layers]
    comp_kv_page_bytes = [int(b.shape[1]) for b in comp_kv_bufs]

    index_k_bufs = [target_pool.get_index_k_with_scale_buffer(l) for l in src_layers]
    index_k_page_sizes = [int(target_pool.get_index_k_page_size(r)) for r in ratios]

    comp_locs: list[torch.Tensor | None] = []
    if req_to_token_row is not None:
        for r in ratios:
            n_comp = seq_len // r
            full_pos = torch.arange(0, n_comp * r, r, device=req_to_token_row.device)
            comp_locs.append((req_to_token_row[full_pos] // r).to(torch.int32).contiguous())
    else:
        comp_locs = [None, None, None, None]

    r2_state_bufs = [
        target_pool.get_attention_compress_states(l).kv_score_buffer.kv_score
        for l in (2, 8, 14)
    ]
    r2_pool0 = target_pool.get_attention_compress_states(2)
    r2_loc = (
        req_pool_idx * int(r2_pool0.ring_size) + ((seq_len - 1) % int(r2_pool0.ring_size))
        if (seq_len % 2 == 1)
        else -1
    )

    return SglangV41PrefillState(
        target_swa_bufs=target_swa_bufs,
        target_swa_page_size=t_ps,
        target_swa_page_bytes=t_pb,
        target_swa_locs=t_locs,
        target_req_pool_idx=req_pool_idx,
        target_swa_ring_stride=t_ring_stride,
        draft_swa_bufs=draft_swa_bufs,
        draft_swa_page_size=d_ps,
        draft_swa_page_bytes=d_pb,
        draft_swa_locs=d_locs,
        draft_req_pool_idx=req_pool_idx,
        draft_swa_ring_stride=d_ring_stride,
        comp_kv_bufs=comp_kv_bufs,
        comp_kv_page_sizes=comp_kv_page_sizes,
        comp_kv_page_bytes=comp_kv_page_bytes,
        comp_locs=comp_locs,
        index_k_bufs=index_k_bufs,
        index_k_page_sizes=index_k_page_sizes,
        ratio2_state_bufs=r2_state_bufs,
        ratio2_state_loc=r2_loc,
    )


def pack_sglang_v4_from_bf16(kv_bf16: torch.Tensor, page_size: int) -> tuple[torch.Tensor, int]:
    """Reference packer: BF16 [N, 512] -> SGLang H200 KVLayout.V4 uint8[num_pages, page_bytes].

    Used for unit tests and synthetic PD landing verification (matches `dsv4_main_kv_store.py`).
    """
    assert kv_bf16.ndim == 2 and kv_bf16.shape[1] == 512
    N = kv_bf16.shape[0]
    dev = kv_bf16.device
    num_pages = max(1, (N + page_size - 1) // page_size)
    raw_bytes = page_size * 584
    page_bytes = ((raw_bytes + 575) // 576) * 576
    buf = torch.zeros((num_pages, page_bytes), dtype=torch.uint8, device=dev)

    nope = kv_bf16[:, :448].float().view(N, 7, 64)
    amax = nope.abs().amax(dim=-1).clamp(min=1e-30)  # [N, 7]
    # UE8M0 ceil power-of-two scale (448.0 max for E4M3)
    raw_scale = amax / 448.0
    exp = torch.ceil(torch.log2(raw_scale)).clamp(-126, 127)
    e8 = (exp + 127).to(torch.uint8)  # [N, 7]
    scale_f = torch.exp2(e8.float() - 127.0).unsqueeze(-1)
    q_nope = (nope / scale_f).to(torch.float8_e4m3fn).view(torch.uint8).reshape(N, 448)
    rope_u8 = kv_bf16[:, 448:].contiguous().view(torch.uint8).reshape(N, 128)

    for i in range(N):
        p = i // page_size
        off = i % page_size
        buf[p, off * 576 : off * 576 + 448] = q_nope[i]
        buf[p, off * 576 + 448 : off * 576 + 576] = rope_u8[i]
        buf[p, page_size * 576 + off * 8 : page_size * 576 + off * 8 + 7] = e8[i]
    return buf, page_bytes


def pack_sglang_v4_indexer_k(ik_data: torch.Tensor, ik_scale: torch.Tensor, page_size: int) -> torch.Tensor:
    """Pack [N, 64] uint8 payload + [N, 4] uint8 scales into SGLang Indexer K [num_pages, page_size*68]."""
    N = ik_data.shape[0]
    dev = ik_data.device
    num_pages = max(1, (N + page_size - 1) // page_size)
    buf = torch.zeros((num_pages, page_size * 68), dtype=torch.uint8, device=dev)
    for i in range(N):
        p = i // page_size
        off = i % page_size
        buf[p, off * 64 : (off + 1) * 64] = ik_data[i]
        buf[p, page_size * 64 + off * 4 : page_size * 64 + (off + 1) * 4] = ik_scale[i]
    return buf


class DynamicDecodeBatcher:
    """Shared-KV-pool BS=1..4 CUDA Graph switcher for Co-located and PD-disaggregated Decode.

    Allocates ONE unified `max_bs=4` NVFP4/BF16 KV pool shared zero-copy across pre-captured
    BS=1, 2, 3, 4 0-host-node CUDA Graphs. Supports dynamic slot admission, round stepping on
    the exact active bucket `BS = len(active_slots)`, and zero-waste EOS compaction!
    """

    def __init__(
        self,
        weights: ModelWeights,
        verify_width: int = 6,
        max_seq_len: int = 16384,
        max_out_tokens: int = 1024,
        max_bs: int = 4,
        group=None,
        rail_striped: bool = False,
        tree_mode: bool = False,
        tree_width: int | None = None,
    ):
        assert 1 <= max_bs <= 4
        self.weights = weights
        self.device = weights.device
        self.rank = weights.rank
        self.max_bs = max_bs
        self.M = verify_width  # External wire stride (e.g., 6 matching SGLang speculative_num_draft_tokens)
        self.tree_mode = bool(tree_mode)
        self.tree_width = int(tree_width if tree_width is not None else verify_width)
        if self.tree_mode:
            assert self.tree_width in (4, 6, 8), f"tree_width must be in (4, 6, 8), got {self.tree_width}"
        # Round KV capacity up to 2048 (= 8 ranks x 256-tok page) so rail-striped 1/8 NVLS
        # broadcast slices always fit cleanly inside [0..max_comp_cap) with 0 overflow.
        kv_comp_cap = ((max_seq_len + 2047) // 2048) * 2048
        self.max_seq_len = kv_comp_cap
        self.rail_striped = bool(rail_striped)

        # Single shared big KV pool across all BS=1..max_bs graphs (zero KV duplication!)
        self.shared_kv = {
            "target_rings": torch.zeros(
                (C.LAYERS, max_bs, C.SPEC_WINDOW_SLOTS, C.HEAD_DIM),
                dtype=torch.bfloat16,
                device=self.device,
            ),
            "ckv_data": torch.zeros((4, max_bs, kv_comp_cap, 256), dtype=torch.uint8, device=self.device),
            "ckv_scale": torch.zeros((4, max_bs, kv_comp_cap, 32), dtype=torch.uint8, device=self.device),
            "ik_data": torch.zeros((4, max_bs, kv_comp_cap, 64), dtype=torch.uint8, device=self.device),
            "ik_scale": torch.zeros((4, max_bs, kv_comp_cap, 4), dtype=torch.uint8, device=self.device),
        }
        self.engines: dict[int, DSparkV41Engine] = {}
        for bs in range(1, max_bs + 1):
            # In tree_mode with tree_width=8, BS=1..3 use N=8 (<=24 rows) and BS=4 uses N=6 (24 rows,
            # optimal for MoE-heavy BS=4 and strictly within kRows<=24).
            eng_m = (
                self.tree_width
                if (self.tree_mode and bs * self.tree_width <= 24)
                else verify_width
            )
            eng = DSparkV41Engine(
                weights,
                batch_size=bs,
                verify_width=eng_m,
                max_seq_len=kv_comp_cap,
                max_out_tokens=max_out_tokens,
                group=group,
                shared_kv_state=self.shared_kv,
                tree_mode=self.tree_mode,
            )
            eng.capture_graph()
            self.engines[bs] = eng

        self.bridge = KvBridgeV41(self.device, weights.engram_meta)
        self.broadcaster = None
        if self.rail_striped:
            from .pd_disagg import NvlsStripedKvBroadcaster

            self.broadcaster = NvlsStripedKvBroadcaster(self.device, group=group)

        self.active_reqs: list[str] = []  # ordered list of active req_ids mapped to slots [0..active_bs-1]
        self._cur_bs: int = 0
        self._gen_counts: dict[str, int] = {}
        # Pre-allocated pinned host buffers for single-sync async D2H readback in step_round_for_rids
        self._ctrl_pin = torch.empty((max_bs, 6), dtype=torch.int32, pin_memory=True)
        self._status_pin = torch.empty((1,), dtype=torch.int32, pin_memory=True)
        self._out_pin = torch.empty((max_bs, max_out_tokens), dtype=torch.int64, pin_memory=True)
        self._ev_start = torch.cuda.Event(enable_timing=True)
        self._ev_end = torch.cuda.Event(enable_timing=True)
        self.last_gpu_graph_ms: float = 0.0

        # 4-slot static ping-pong GPU output ring for 0-sync overlap scheduling (step_round_for_rids_async):
        # isolates SGLang copy_stream D2H reads from the next GPU CUDA Graph replay with 0 WAR stalls!
        self._async_ring_size = 4
        self._async_ring_idx = 0
        self._async_toks_ring = [
            torch.empty((max_bs * verify_width,), dtype=torch.int64, device=self.device)
            for _ in range(self._async_ring_size)
        ]
        self._async_acc_ring = [
            torch.empty((max_bs,), dtype=torch.int32, device=self.device)
            for _ in range(self._async_ring_size)
        ]
        self._async_bonus_ring = [
            torch.empty((max_bs,), dtype=torch.int64, device=self.device)
            for _ in range(self._async_ring_size)
        ]
        self._async_seq_ring = [
            torch.empty((max_bs,), dtype=torch.int64, device=self.device)
            for _ in range(self._async_ring_size)
        ]
        self._async_status_pin_ring = [
            torch.empty((1,), dtype=torch.int32, pin_memory=True)
            for _ in range(self._async_ring_size)
        ]
        self._async_ev_start_ring = [
            torch.cuda.Event(enable_timing=True) for _ in range(self._async_ring_size)
        ]
        self._async_ev_end_ring = [
            torch.cuda.Event(enable_timing=True) for _ in range(self._async_ring_size)
        ]
        self._async_ev_armed = [False] * self._async_ring_size

    @property
    def active_bs(self) -> int:
        return len(self.active_reqs)

    @staticmethod
    def _copy_slot_spec_state(
        src_eng: DSparkV41Engine, src_i: int, dst_eng: DSparkV41Engine, dst_i: int
    ) -> None:
        """Copy verify_ids + tree metadata for one request slot across buckets (even if M differs!).

        Exploits Best-First topological order:
          - If src_eng.M >= dst_eng.M (e.g. N=8 -> N=6): the first dst_eng.M nodes are ALREADY
            a 100% exact valid Best-First tree of size dst_eng.M!
          - If src_eng.M < dst_eng.M (e.g. N=6 -> N=8): copies 0..src_eng.M-1 and pads the
            tail slots with harmless root-child NOISE nodes for that single transition round.
        """
        sm = src_eng.M
        dm = dst_eng.M
        k = min(sm, dm)
        s0 = src_i * sm
        d0 = dst_i * dm
        dst_eng.verify_ids[d0 : d0 + k].copy_(src_eng.verify_ids[s0 : s0 + k], non_blocking=True)
        if dst_eng.tree_mode and src_eng.tree_mode:
            dst_eng.tree_parents[d0 : d0 + k].copy_(src_eng.tree_parents[s0 : s0 + k], non_blocking=True)
            dst_eng.tree_depth[d0 : d0 + k].copy_(src_eng.tree_depth[s0 : s0 + k], non_blocking=True)
            dst_eng.tree_anc[d0 : d0 + k].copy_(src_eng.tree_anc[s0 : s0 + k], non_blocking=True)
            dst_eng.tree_mask[d0 : d0 + k].copy_(src_eng.tree_mask[s0 : s0 + k], non_blocking=True)
        if dm > sm:
            dst_eng.verify_ids[d0 + k : d0 + dm].copy_(dst_eng._pad_tree_vid[k:dm], non_blocking=True)
            if dst_eng.tree_mode:
                dst_eng.tree_parents[d0 + k : d0 + dm].copy_(
                    dst_eng._pad_tree_parents[k:dm], non_blocking=True
                )
                dst_eng.tree_depth[d0 + k : d0 + dm].copy_(
                    dst_eng._pad_tree_depth[k:dm], non_blocking=True
                )
                dst_eng.tree_anc[d0 + k : d0 + dm].copy_(
                    dst_eng._pad_tree_anc[k:dm], non_blocking=True
                )
                dst_eng.tree_mask[d0 + k : d0 + dm].copy_(
                    dst_eng._pad_tree_mask[k:dm], non_blocking=True
                )

    def _sync_bucket_state(self, src_bs: int, dst_bs: int, n_copy: int) -> None:
        """Copy compact control + draft_rings + pending_kv/sc + tree state (<1.8 MB, <1 us) on BS switch."""
        if src_bs == dst_bs or src_bs == 0 or n_copy == 0:
            return
        se = self.engines[src_bs]
        de = self.engines[dst_bs]
        dst_st = de._graph_stream
        if se._graph_stream is not None and dst_st is not None:
            dst_st.wait_stream(se._graph_stream)
        with torch.cuda.stream(dst_st):
            de.ctrl[:n_copy].copy_(se.ctrl[:n_copy], non_blocking=True)
            de.seq_lens[:n_copy].copy_(se.seq_lens[:n_copy], non_blocking=True)
            if se.M == de.M:
                n_rows = n_copy * se.M
                de.verify_ids[:n_rows].copy_(se.verify_ids[:n_rows], non_blocking=True)
                if de.tree_mode and se.tree_mode:
                    de.tree_parents[:n_rows].copy_(se.tree_parents[:n_rows], non_blocking=True)
                    de.tree_depth[:n_rows].copy_(se.tree_depth[:n_rows], non_blocking=True)
                    de.tree_anc[:n_rows].copy_(se.tree_anc[:n_rows], non_blocking=True)
                    de.tree_mask[:n_rows].copy_(se.tree_mask[:n_rows], non_blocking=True)
            else:
                for i in range(n_copy):
                    self._copy_slot_spec_state(se, i, de, i)
            de.engram_history[:n_copy].copy_(se.engram_history[:n_copy], non_blocking=True)
            de.output_tokens[:n_copy].copy_(se.output_tokens[:n_copy], non_blocking=True)
            de.pending_kv[:, :n_copy].copy_(se.pending_kv[:, :n_copy], non_blocking=True)
            de.pending_sc[:, :n_copy].copy_(se.pending_sc[:, :n_copy], non_blocking=True)
            de.draft_rings[:, :n_copy].copy_(se.draft_rings[:, :n_copy], non_blocking=True)

    def admit_request(
        self,
        req_id: str,
        state: SglangV41PrefillState,
        seq_len: int,
        anchor_token: int,
        last_prompt_tokens: list[int],
        *,
        max_new_tokens: int = 512,
        ignore_eos: bool = False,
        fixed_al: int = 0,
    ) -> int:
        """Admit a newly prefilled request into the next active slot and switch BS bucket cleanly."""
        assert self.active_bs < self.max_bs, "Decode batch full (max_bs=4)"
        old_bs = self.active_bs
        new_slot = old_bs
        new_bs = old_bs + 1
        if old_bs > 0:
            self._sync_bucket_state(old_bs, new_bs, old_bs)
        eng = self.engines[new_bs]
        dst_st = eng._graph_stream
        if dst_st is not None:
            dst_st.wait_stream(torch.cuda.current_stream(self.device))
        if self.broadcaster is not None:
            self.bridge.ingest_slot_striped(
                eng,
                new_slot,
                state,
                seq_len,
                anchor_token,
                last_prompt_tokens,
                self.broadcaster,
                max_new_tokens=max_new_tokens,
                ignore_eos=ignore_eos,
                fixed_al=fixed_al,
                stream=dst_st,
            )
        else:
            self.bridge.ingest_slot(
                eng,
                new_slot,
                state,
                seq_len,
                anchor_token,
                last_prompt_tokens,
                max_new_tokens=max_new_tokens,
                ignore_eos=ignore_eos,
                fixed_al=fixed_al,
                stream=dst_st,
            )
        self.active_reqs.append(req_id)
        self._gen_counts[req_id] = 0
        self._cur_bs = new_bs
        return new_slot

    def step_round(self) -> None:
        """Execute ONE 0-host-node CUDA Graph round at the exact active batch size."""
        assert self.active_bs > 0
        self.engines[self.active_bs].replay_round()

    def _compact_to_indices(self, keep_indices: list[int], ctrl_cpu: torch.Tensor) -> None:
        """Compact active slots down to `keep_indices` in place and switch BS bucket."""
        eng = self.engines[self.active_bs]
        new_bs = len(keep_indices)
        if new_bs > 0:
            dst_eng = self.engines[new_bs]
            dst_st = dst_eng._graph_stream
            if eng._graph_stream is not None and dst_st is not None:
                dst_st.wait_stream(eng._graph_stream)
            with torch.cuda.stream(dst_st):
                for new_i, old_i in enumerate(keep_indices):
                    if new_i != old_i:
                        self.shared_kv["target_rings"][:, new_i].copy_(
                            self.shared_kv["target_rings"][:, old_i], non_blocking=True
                        )
                        seq_l = int(ctrl_cpu[old_i, 0])
                        for src_idx, ratio in enumerate((2, 2, 2, 1)):
                            nc = min(self.max_seq_len, (seq_l // ratio) + 1)
                            self.shared_kv["ckv_data"][src_idx, new_i, :nc].copy_(
                                self.shared_kv["ckv_data"][src_idx, old_i, :nc], non_blocking=True
                            )
                            self.shared_kv["ckv_scale"][src_idx, new_i, :nc].copy_(
                                self.shared_kv["ckv_scale"][src_idx, old_i, :nc], non_blocking=True
                            )
                            self.shared_kv["ik_data"][src_idx, new_i, :nc].copy_(
                                self.shared_kv["ik_data"][src_idx, old_i, :nc], non_blocking=True
                            )
                            self.shared_kv["ik_scale"][src_idx, new_i, :nc].copy_(
                                self.shared_kv["ik_scale"][src_idx, old_i, :nc], non_blocking=True
                            )
                    dst_eng.ctrl[new_i].copy_(eng.ctrl[old_i], non_blocking=True)
                    dst_eng.seq_lens[new_i].copy_(eng.seq_lens[old_i], non_blocking=True)
                    self._copy_slot_spec_state(eng, old_i, dst_eng, new_i)
                    dst_eng.engram_history[new_i].copy_(eng.engram_history[old_i], non_blocking=True)
                    dst_eng.output_tokens[new_i].copy_(eng.output_tokens[old_i], non_blocking=True)
                    dst_eng.pending_kv[:, new_i].copy_(eng.pending_kv[:, old_i], non_blocking=True)
                    dst_eng.pending_sc[:, new_i].copy_(eng.pending_sc[:, old_i], non_blocking=True)
                    dst_eng.draft_rings[:, new_i].copy_(eng.draft_rings[:, old_i], non_blocking=True)
        self.active_reqs = [self.active_reqs[i] for i in keep_indices]
        self._cur_bs = new_bs

    def sync_active_reqs(self, keep_rids: set[str]) -> list[str]:
        """Drop any active req_ids no longer present in the external scheduler batch."""
        if self.active_bs == 0:
            return []
        keep_indices = [i for i, rid in enumerate(self.active_reqs) if rid in keep_rids]
        if len(keep_indices) == len(self.active_reqs):
            return []
        dropped = [rid for rid in self.active_reqs if rid not in keep_rids]
        for rid in dropped:
            self._gen_counts.pop(rid, None)
        eng = self.engines[self.active_bs]
        if eng._graph_stream is not None:
            eng._graph_stream.synchronize()
        ctrl_cpu = eng.ctrl.cpu()
        self._compact_to_indices(keep_indices, ctrl_cpu)
        return dropped

    def step_round_for_rids(
        self, ordered_rids: list[str]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run one 0-host-node CUDA Graph round and return SGLang-shaped outputs in `ordered_rids` order.

        Uses single-sync pinned async D2H readback (only active slice, zero pre-sync, zero H2D!).
        Returns CPU `(next_token_ids [bs*M], accept_lens [bs], bonus_tokens_gpu [bs], new_seq_lens_gpu [bs])`.
        """
        bs = self.active_bs
        assert bs == len(ordered_rids) > 0
        eng = self.engines[bs]
        stream = eng._graph_stream
        assert stream is not None

        # Determine minimal output_tokens window [lo, hi) needed for this round's emitted tokens
        pre_gen = [self._gen_counts.get(rid, 0) for rid in self.active_reqs]
        lo = min(pre_gen)
        hi = min(eng.max_out_tokens, max(pre_gen) + self.M)

        with torch.cuda.stream(stream):
            self._ev_start.record(stream)
            eng.replay_round(stream)
            self._ev_end.record(stream)
            # Single batched async D2H into pinned memory (only ~200 B instead of 64 KB + 4 syncs!)
            self._status_pin.copy_(eng.status, non_blocking=True)
            self._ctrl_pin[:bs].copy_(eng.ctrl[:bs, :6], non_blocking=True)
            if hi > lo:
                self._out_pin[:bs, lo:hi].copy_(eng.output_tokens[:bs, lo:hi], non_blocking=True)
            # Keep bonus_gpu & new_seq_gpu directly on GPU when rid order matches active_reqs!
            same_order = ordered_rids == self.active_reqs
            if same_order:
                bonus_gpu = eng.ctrl[:bs, 1].to(torch.int64)
                new_seq_gpu = eng.ctrl[:bs, 0].to(torch.int64)
        stream.synchronize()
        self.last_gpu_graph_ms = float(self._ev_start.elapsed_time(self._ev_end))

        st_val = int(self._status_pin[0])
        if st_val != 0:
            raise RuntimeError(f"dsv41_flash CUDA graph round failed with NVLS status={st_val}")

        out_flat = torch.zeros((bs * self.M,), dtype=torch.int64)
        acc_lens = torch.zeros((bs,), dtype=torch.int32)
        if same_order:
            for slot in range(bs):
                al = int(self._ctrl_pin[slot, 5])
                new_gen = int(self._ctrl_pin[slot, 2])
                old_gen = pre_gen[slot]
                n_emitted = max(0, min(self.M, new_gen - old_gen))
                if n_emitted == 0:
                    out_flat[slot * self.M] = int(self._ctrl_pin[slot, 1])
                    acc_lens[slot] = 1
                else:
                    out_flat[slot * self.M : slot * self.M + n_emitted].copy_(
                        self._out_pin[slot, old_gen : old_gen + n_emitted]
                    )
                    acc_lens[slot] = max(1, min(al, n_emitted))
                self._gen_counts[self.active_reqs[slot]] = new_gen
            return out_flat, acc_lens, bonus_gpu, new_seq_gpu

        slot_by_rid = {rid: idx for idx, rid in enumerate(self.active_reqs)}
        bonus_list: list[int] = []
        seq_list: list[int] = []
        for i, rid in enumerate(ordered_rids):
            slot = slot_by_rid[rid]
            al = int(self._ctrl_pin[slot, 5])
            new_gen = int(self._ctrl_pin[slot, 2])
            old_gen = pre_gen[slot]
            n_emitted = max(0, min(self.M, new_gen - old_gen))
            if n_emitted == 0:
                out_flat[i * self.M] = int(self._ctrl_pin[slot, 1])
                acc_lens[i] = 1
            else:
                out_flat[i * self.M : i * self.M + n_emitted].copy_(
                    self._out_pin[slot, old_gen : old_gen + n_emitted]
                )
                acc_lens[i] = max(1, min(al, n_emitted))
            self._gen_counts[rid] = new_gen
            bonus_list.append(int(self._ctrl_pin[slot, 1]))
            seq_list.append(int(self._ctrl_pin[slot, 0]))

        bonus_gpu = torch.tensor(bonus_list, dtype=torch.int64, device=self.device)
        new_seq_gpu = torch.tensor(seq_list, dtype=torch.int64, device=self.device)
        return out_flat, acc_lens, bonus_gpu, new_seq_gpu

    def step_round_for_rids_async(
        self, ordered_rids: list[str]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Zero-CPU-sync overlap CUDA Graph round returning GPU tensors from a 4-slot static ring.

        Designed for SGLang's `event_loop_overlap_disagg_decode`:
          - Launches `eng.replay_round(eng._graph_stream)` on our high-priority (`-1`) stream.
          - Copies `[bs*M]` emitted tokens, `[bs]` accept_lens, `[bs]` bonus_tokens, `[bs]` new_seq_lens
            into a disjoint 4-slot GPU ping-pong ring so SGLang's `copy_stream` can D2H-read round `t`
            while round `t+1` runs back-to-back on GPU with 0 CPU synchronization and 0 WAR stalls!
          - Checks NVLS status & updates `last_gpu_graph_ms` asynchronously from 2 rounds ago (`query()`).
        """
        bs = self.active_bs
        assert bs == len(ordered_rids) > 0
        eng = self.engines[bs]
        graph_stream = eng._graph_stream
        assert graph_stream is not None
        caller_stream = torch.cuda.current_stream(self.device)

        chk_slot = (self._async_ring_idx - 2) & (self._async_ring_size - 1)
        if self._async_ev_armed[chk_slot] and self._async_ev_end_ring[chk_slot].query():
            st_val = int(self._async_status_pin_ring[chk_slot][0])
            if st_val != 0:
                raise RuntimeError(
                    f"dsv41_flash CUDA graph round failed with NVLS status={st_val}"
                )
            self.last_gpu_graph_ms = float(
                self._async_ev_start_ring[chk_slot].elapsed_time(
                    self._async_ev_end_ring[chk_slot]
                )
            )
            self._async_ev_armed[chk_slot] = False

        slot = self._async_ring_idx & (self._async_ring_size - 1)
        self._async_ring_idx += 1

        # Wait on caller_stream (SGLang forward_stream) so prior admission/compaction is visible.
        graph_stream.wait_stream(caller_stream)
        same_order = ordered_rids == self.active_reqs
        with torch.cuda.stream(graph_stream):
            self._async_ev_start_ring[slot].record(graph_stream)
            eng.replay_round(graph_stream)
            self._async_ev_end_ring[slot].record(graph_stream)
            self._async_status_pin_ring[slot].copy_(eng.status, non_blocking=True)
            self._async_ev_armed[slot] = True

            out_toks = self._async_toks_ring[slot][: bs * self.M]
            acc_lens = self._async_acc_ring[slot][:bs]
            bonus_gpu = self._async_bonus_ring[slot][:bs]
            new_seq_gpu = self._async_seq_ring[slot][:bs]
            if same_order:
                if eng.M == self.M:
                    out_toks.copy_(eng.target_pred_out, non_blocking=True)
                else:
                    out_toks.view(bs, self.M).copy_(
                        eng.target_pred_out.view(bs, eng.M)[:, : self.M], non_blocking=True
                    )
                acc_lens.copy_(eng.ctrl[:bs, 5], non_blocking=True)
                bonus_gpu.copy_(eng.ctrl[:bs, 1], non_blocking=True)
                new_seq_gpu.copy_(eng.ctrl[:bs, 0], non_blocking=True)
            else:
                slot_by_rid = {rid: idx for idx, rid in enumerate(self.active_reqs)}
                perm = torch.tensor(
                    [slot_by_rid[rid] for rid in ordered_rids],
                    dtype=torch.int64,
                    device=self.device,
                )
                perm.record_stream(graph_stream)
                out_toks.view(bs, self.M).copy_(
                    eng.target_pred_out.view(bs, eng.M)[:, : self.M].index_select(0, perm),
                    non_blocking=True,
                )
                acc_lens.copy_(eng.ctrl[:bs, 5].index_select(0, perm), non_blocking=True)
                bonus_gpu.copy_(eng.ctrl[:bs, 1].index_select(0, perm), non_blocking=True)
                new_seq_gpu.copy_(eng.ctrl[:bs, 0].index_select(0, perm), non_blocking=True)

        # Stream-order caller_stream (forward_stream) after graph_stream with ZERO host sync!
        caller_stream.wait_stream(graph_stream)
        return out_toks, acc_lens, bonus_gpu, new_seq_gpu

    def retire_finished(self) -> dict[str, list[int]]:
        """Check EOS/budget completion, return finished outputs, and compact active slots down."""
        if self.active_bs == 0:
            return {}
        eng = self.engines[self.active_bs]
        torch.cuda.synchronize(self.device)
        ctrl_cpu = eng.ctrl.cpu()
        finished: dict[str, list[int]] = {}
        keep_indices: list[int] = []
        for idx, rid in enumerate(self.active_reqs):
            done = int(ctrl_cpu[idx, 4])
            if done:
                gen = int(ctrl_cpu[idx, 2])
                finished[rid] = eng.output_tokens[idx, :gen].cpu().tolist()
            else:
                keep_indices.append(idx)

        if not finished:
            return {}

        for rid in finished:
            self._gen_counts.pop(rid, None)
        self._compact_to_indices(keep_indices, ctrl_cpu)
        return finished
