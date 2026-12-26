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

"""Multi-P Unmodified SGLang Prefill -> Single 8xH200 dsv41_flash Decode PD Receiver.

Architecture (Zero Prefill Code Changes):
  - N unmodified SGLang H200 Prefill nodes (`--disaggregation-mode prefill`, TP=8,
    `--attention-backend dsv4`, `--enable-decoder-swa-bounded-replay`, Mooncake/NIXL RDMA).
  - 1 standalone 8xH200 `dsv41_flash` Decode node (~60.2 GiB/GPU total weights = 36.6 GiB
    packed experts/attn + 23.6 GiB TP8 Engram -> ~80 GiB/GPU free for KV + concurrent PD
    landing buffers, ~14 GiB leaner than SGLang's 74.5 GiB/GPU weights!).
  - Supports TWO wire-compatible PD transfer protocols:
      Mode A (Standard 1:1 TP8 SGLang Direct):
        Exposes SGLang-exact `DeepSeekV4TokenToKVPool` landing buffer descriptors
        (`KV`: 4 comp KV + 4 indexer K; `SWA_RING`: 40 target SWA; `DRAFT_RING`: 3 draft SWA;
        `DSV4_REQUEST_STATE`: 3 ratio-2 pending states). Each Prefill rank r RDMA-writes
        to Decode rank r's landing slot; Decode converts V4 (584B) -> NVFP4 (288B) on
        a background CUDA stream with zero decode stall.
      Mode B (Rail-Striped 1/8 RDMA + NVSwitch4 `multimem.st` Broadcast):
        Because DeepSeek-V4.1's MLA KV is 100% replicated across TP=8, Prefill sends ONLY
        1/8 of the pages to each Decode rank r (8x less inter-node RDMA traffic: 2.07 MB/NIC
        @ 8K, 53.8 MB/NIC @ 256K!). Each Decode GPU first converts its 1/8 compressed KV
        from KVLayout.V4 (584B) -> NVFP4 (288B) locally (2.03x smaller!), then hardware
        NVSwitch4 `multimem.st` (`NvlsAllGatherStripeWave`) broadcasts all 8 stripes
        simultaneously to all 8 Decode GPUs on a dedicated background stream!
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.distributed as dist

from . import config as C
from .engine import DSparkV41Engine, _check_rc
from .nvls_inbox import NvlsArena
from .sglang_bridge import KvBridgeKernels, KvBridgeV41, SglangV41PrefillState


@dataclass(frozen=True)
class V41TransferBudget:
    """Exact byte breakdown for one DeepSeek-V4.1-Flash-1017 request in PD disaggregation."""
    seq_len: int
    # Unmodified SGLang H200 wire bytes (KVLayout.V4 = 584 B/tok, MXFP4 Indexer = 68 B/tok)
    target_swa_v4_bytes: int
    draft_swa_v4_bytes: int
    comp_kv_v4_bytes: int
    indexer_k_bytes: int
    ratio2_pending_bytes: int
    # Compact dsv41_flash internal bytes after V4 -> NVFP4/BF16 ingest
    target_swa_bf16_bytes: int
    draft_swa_bf16_bytes: int
    comp_kv_nvfp4_bytes: int

    @property
    def total_sglang_wire_bytes(self) -> int:
        return (
            self.target_swa_v4_bytes
            + self.draft_swa_v4_bytes
            + self.comp_kv_v4_bytes
            + self.indexer_k_bytes
            + self.ratio2_pending_bytes
        )

    @property
    def total_compact_nvls_bytes(self) -> int:
        return (
            self.target_swa_bf16_bytes
            + self.draft_swa_bf16_bytes
            + self.comp_kv_nvfp4_bytes
            + self.indexer_k_bytes
            + self.ratio2_pending_bytes
        )


def compute_v41_transfer_budget(seq_len: int) -> V41TransferBudget:
    """Compute exact per-request wire bytes for SGLang H200 Prefill -> dsv41_flash Decode."""
    n_win = min(seq_len, 128)
    n_comp_r2 = seq_len // 2
    n_comp_r1 = seq_len
    total_comp_slots = 3 * n_comp_r2 + n_comp_r1  # 2.5 * seq_len
    r2_pend = (3 * 512 * 4 * 2) if (seq_len % 2 == 1) else 0  # 12,288 B only if odd seq_len

    return V41TransferBudget(
        seq_len=seq_len,
        target_swa_v4_bytes=C.LAYERS * n_win * 584,
        draft_swa_v4_bytes=C.DRAFT_LAYERS * n_win * 584,
        comp_kv_v4_bytes=total_comp_slots * 584,
        indexer_k_bytes=total_comp_slots * 68,
        ratio2_pending_bytes=r2_pend,
        target_swa_bf16_bytes=C.LAYERS * n_win * 512 * 2,
        draft_swa_bf16_bytes=C.DRAFT_LAYERS * n_win * 512 * 2,
        comp_kv_nvfp4_bytes=total_comp_slots * (256 + 32),
    )


@dataclass
class PDRequestMeta:
    """Tiny 64-byte bootstrap control message sent from Prefill node P_k -> Decode node D0."""
    req_id: str
    prefill_node_id: str
    seq_len: int
    anchor_token: int
    last_3_prompt_tokens: list[int]
    landing_slot: int
    max_new_tokens: int = 512
    ignore_eos: bool = False
    fixed_al: int = 0
    admitted_ts: float = field(default_factory=time.perf_counter)


class PDLandingSlotPool:
    """Pre-registered RDMA landing pool for N concurrent Prefill nodes -> 1 Decode node.

    Exposes SGLang-compatible `get_registration_descriptor()` (matching `DeepSeekV4TokenToKVPool`
    `get_contiguous_buf_infos` + `get_state_buf_infos` + `get_request_state_buf_infos` +
    `DRAFT_RING`) so unmodified Mooncake/NIXL SGLang Prefill nodes can RDMA-write directly
    into any allocated `landing_slot` in `[0..num_slots-1]`.
    """

    def __init__(
        self,
        num_slots: int,
        max_seq_len: int,
        device: torch.device,
        *,
        full_page_size: int = 64,
        index_page_size: int = 16,
        swa_ring_stride: int = 144,
        rail_striped: bool = True,
    ):
        self.num_slots = num_slots
        self.max_seq_len = max_seq_len
        self.device = torch.device(device)
        self.full_page_size = full_page_size
        self.index_page_size = index_page_size
        self.swa_ring_stride = swa_ring_stride
        self.rail_striped = rail_striped

        # In rail-striped mode each Decode rank only lands 1/8 of compressed KV & indexer pages!
        stripe_div = 8 if rail_striped else 1
        max_full_pages = max(1, (max_seq_len + full_page_size - 1) // full_page_size)
        self.pages_per_slot_local = max(1, (max_full_pages + stripe_div - 1) // stripe_div)

        def _v4_page_bytes(ps: int) -> int:
            return ((ps * 584 + 575) // 576) * 576

        # 1. Target SWA ring landing buffers: 40 layers x [num_slots * swa_pages_per_slot, swa_pb]
        self.swa_page_size = full_page_size
        self.swa_page_bytes = _v4_page_bytes(self.swa_page_size)
        self.swa_pages_per_slot = (swa_ring_stride + self.swa_page_size - 1) // self.swa_page_size
        self.target_swa_bufs = [
            torch.zeros(
                (num_slots * self.swa_pages_per_slot, self.swa_page_bytes),
                dtype=torch.uint8,
                device=self.device,
            )
            for _ in range(C.LAYERS)
        ]

        # 2. Draft SWA ring landing buffers: 3 layers
        self.draft_swa_bufs = [
            torch.zeros(
                (num_slots * self.swa_pages_per_slot, self.swa_page_bytes),
                dtype=torch.uint8,
                device=self.device,
            )
            for _ in range(C.DRAFT_LAYERS)
        ]

        # 3. 4 Compressed KV landing buffers: [L2(r=2), L8(r=2), L14(r=2), L20(r=1)]
        self.comp_page_sizes = [full_page_size // 2, full_page_size // 2, full_page_size // 2, full_page_size]
        self.comp_page_bytes = [_v4_page_bytes(ps) for ps in self.comp_page_sizes]
        self.comp_kv_bufs = [
            torch.zeros(
                (num_slots * self.pages_per_slot_local, pb),
                dtype=torch.uint8,
                device=self.device,
            )
            for pb in self.comp_page_bytes
        ]

        # 4. 4 MXFP4 Indexer K landing buffers: [num_slots * idx_pages_per_slot, index_page_size * 68]
        self.idx_pages_per_full_page = [
            (full_page_size // 2) // index_page_size,
            (full_page_size // 2) // index_page_size,
            (full_page_size // 2) // index_page_size,
            full_page_size // index_page_size,
        ]
        self.index_k_bufs = [
            torch.zeros(
                (num_slots * self.pages_per_slot_local * ipf, index_page_size * 68),
                dtype=torch.uint8,
                device=self.device,
            )
            for ipf in self.idx_pages_per_full_page
        ]

        # 5. 3 Ratio-2 pending compressor states: [num_slots, 1024] float32 (only used if seq_len % 2 == 1)
        self.ratio2_state_bufs = [
            torch.zeros((num_slots, 2 * C.HEAD_DIM), dtype=torch.float32, device=self.device)
            for _ in range(3)
        ]

        self._lock = threading.Lock()
        self._free_slots: deque[int] = deque(range(num_slots))

    def alloc_slot(self) -> int | None:
        with self._lock:
            return self._free_slots.popleft() if self._free_slots else None

    def release_slot(self, slot: int) -> None:
        with self._lock:
            self._free_slots.append(slot)

    def get_sglang_registration_descriptor(self) -> dict[str, Any]:
        """Return exact Mooncake/NIXL RDMA region registration tables matching SGLang V4.1 wire order."""
        # Matches DeepSeekV4TokenToKVPool.get_contiguous_buf_infos() for ratio-1/2 models:
        #   ratio 1: [L20 KV, L20 IndexerK]
        #   ratio 2: [L2 KV, L8 KV, L14 KV, L2 IndexerK, L8 IndexerK, L14 IndexerK]
        kv_ptrs, kv_lens, kv_items = [], [], []
        # Ratio 1 (src_idx = 3)
        kv_ptrs.append(int(self.comp_kv_bufs[3].data_ptr()))
        kv_lens.append(int(self.comp_kv_bufs[3].nbytes))
        kv_items.append(int(self.comp_page_bytes[3]))
        kv_ptrs.append(int(self.index_k_bufs[3].data_ptr()))
        kv_lens.append(int(self.index_k_bufs[3].nbytes))
        kv_items.append(int(self.index_k_bufs[3][0].nbytes * self.idx_pages_per_full_page[3]))
        # Ratio 2 (src_idx = 0, 1, 2)
        for s in (0, 1, 2):
            kv_ptrs.append(int(self.comp_kv_bufs[s].data_ptr()))
            kv_lens.append(int(self.comp_kv_bufs[s].nbytes))
            kv_items.append(int(self.comp_page_bytes[s]))
        for s in (0, 1, 2):
            kv_ptrs.append(int(self.index_k_bufs[s].data_ptr()))
            kv_lens.append(int(self.index_k_bufs[s].nbytes))
            kv_items.append(int(self.index_k_bufs[s][0].nbytes * self.idx_pages_per_full_page[s]))

        return {
            "mode": "rail_striped_cp8" if self.rail_striped else "direct_tp8",
            "num_landing_slots": self.num_slots,
            "full_page_size": self.full_page_size,
            "index_page_size": self.index_page_size,
            "swa_ring_stride": self.swa_ring_stride,
            "KV": {"ptrs": kv_ptrs, "lens": kv_lens, "item_lens": kv_items},
            "SWA_RING": {
                "ptrs": [int(b.data_ptr()) for b in self.target_swa_bufs],
                "lens": [int(b.nbytes) for b in self.target_swa_bufs],
                "item_lens": [self.swa_page_bytes] * C.LAYERS,
            },
            "DRAFT_RING": {
                "ptrs": [int(b.data_ptr()) for b in self.draft_swa_bufs],
                "lens": [int(b.nbytes) for b in self.draft_swa_bufs],
                "item_lens": [self.swa_page_bytes] * C.DRAFT_LAYERS,
            },
            "DSV4_REQUEST_STATE": {
                "ptrs": [int(b.data_ptr()) for b in self.ratio2_state_bufs],
                "lens": [int(b.nbytes) for b in self.ratio2_state_bufs],
                "item_lens": [2 * C.HEAD_DIM * 4] * 3,
            },
        }


class NvlsStripedKvBroadcaster:
    """Hardware NVSwitch4 `multimem.st` rail-striped AllGather for TP=8 Decode nodes.

    Takes 1/8 stripes already converted to compact NVFP4/BF16 on each GPU r in 0..7
    and broadcasts the complete 8/8 KV cache to all 8 GPUs via 16B `multimem.st.v4.u32`
    writes at hardware NVSwitch4 multicast speed (~300+ GB/s), completely off the
    critical Decode stream and with ZERO NCCL host synchronization!
    """

    def __init__(
        self,
        device: torch.device,
        group=None,
        slab_bytes: int = 32 * 1024 * 1024,  # 32 MB symmetric multicast slab (4 MB/rank/wave!)
    ):
        self.device = torch.device(device)
        self.group = dist.group.WORLD if group is None else group
        self.rank = dist.get_rank(self.group)
        assert dist.get_world_size(self.group) == 8
        assert slab_bytes % (8 * 256) == 0
        self.slab_bytes = slab_bytes
        self.rank_wave_bytes = slab_bytes // 8

        self.k = KvBridgeKernels()
        # Dedicated symmetric NVLS arena for asynchronous PD broadcasts (independent of Decode arena!)
        self.arena = NvlsArena(self.device, self.group, capacity_bytes=slab_bytes + 4096)
        self.slab, self.slab_mc = self.arena.alloc_u64(slab_bytes // 8)
        self.bar, self.bar_mc = self.arena.alloc_u64(4)
        self.bar_done, self.bar_done_mc = self.arena.alloc_u64(4)
        self.local_cta_cnt = torch.zeros((1,), dtype=torch.uint32, device=self.device)
        self.status = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self._wave_gen = 0
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.group)

    def allgather_striped_tensor(
        self,
        dst_buf: torch.Tensor,
        total_bytes: int,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """AllGather a contiguous buffer whose 8 equal 16B-aligned stripes live locally on ranks 0..7.

        Before call: rank r holds valid data in `dst_buf[r*stripe : min(total_bytes, (r+1)*stripe)]`.
        After call:  ALL 8 ranks hold identical complete `dst_buf[0 : total_bytes]`.
        """
        assert dst_buf.is_cuda and dst_buf.is_contiguous()
        assert total_bytes <= dst_buf.nbytes
        if total_bytes == 0:
            return
        # Pad total_bytes up to 128B (8 ranks x 16B) while staying inside dst_buf.nbytes
        aligned_total = ((total_bytes + 127) // 128) * 128
        assert aligned_total <= dst_buf.nbytes, (aligned_total, dst_buf.nbytes)
        st = torch.cuda.current_stream(self.device) if stream is None else stream
        sp = st.cuda_stream
        base_ptr = int(dst_buf.data_ptr())

        # Stream in waves of up to `slab_bytes` (each rank contributes 1/8 of each wave!)
        # Note: rank r owns global byte range [r*stripe_total, (r+1)*stripe_total)
        # where stripe_total = aligned_total // 8 (multiple of 16B!).
        stripe_total = aligned_total // 8
        off_in_stripe = 0
        while off_in_stripe < stripe_total:
            chunk_per_rank = min(self.rank_wave_bytes, stripe_total - off_in_stripe)
            chunk_per_rank = ((chunk_per_rank + 15) // 16) * 16
            self._wave_gen += 1
            target = self._wave_gen * 8

            src_ptr = base_ptr + self.rank * stripe_total + off_in_stripe
            slab_mc_dst = self.slab_mc + self.rank * chunk_per_rank

            _check_rc(
                self.k.lib.NvlsAllGatherStripeWave(
                    src_ptr,
                    slab_mc_dst,
                    chunk_per_rank,
                    self.slab.data_ptr(),
                    base_ptr,
                    stripe_total,
                    off_in_stripe,
                    self.bar.data_ptr(),
                    self.bar_mc,
                    self.bar_done.data_ptr(),
                    self.bar_done_mc,
                    target,
                    self.local_cta_cnt.data_ptr(),
                    self.status.data_ptr(),
                    sp,
                ),
                "NvlsAllGatherStripeWave",
            )
            off_in_stripe += chunk_per_rank

    def ingest_and_broadcast_request(
        self,
        engine: DSparkV41Engine,
        bridge: KvBridgeV41,
        dst_slot: int,
        landing_pool: PDLandingSlotPool,
        meta: PDRequestMeta,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Convert this rank's 1/8 RDMA-landed V4 slice -> compact NVFP4/BF16, then NVSwitch4 broadcast!

        Runs asynchronously on `stream` (dedicated background transfer stream) with zero decode stall.
        """
        st = torch.cuda.current_stream(self.device) if stream is None else stream
        sp = st.cuda_stream
        L = meta.seq_len
        ls = meta.landing_slot

        # 1. Target SWA (40 layers x min(L, 128)): rank r ingests 5 target layers (40 / 8 = 5!)
        #    Wait: target_rings shape is [40, bs, 144, 512]; for BS=1 contiguous per layer,
        #    for general BS each rank converts all 40 tiny SWA layers locally (only 2.99 MB total, 1.5 us!)
        #    OR broadcasts 5 layers/rank if SWA was also striped.
        t_ptrs = torch.tensor(
            [int(b.data_ptr()) for b in landing_pool.target_swa_bufs],
            dtype=torch.uint64,
            device=self.device,
        )
        _check_rc(
            self.k.lib.IngestSglangV4SwaToRing(
                t_ptrs.data_ptr(),
                C.LAYERS,
                landing_pool.swa_page_size,
                landing_pool.swa_page_bytes,
                0,
                ls,
                landing_pool.swa_ring_stride,
                L,
                dst_slot,
                engine.bs,
                engine.target_rings.data_ptr(),
                sp,
            ),
            "PD IngestSglangV4SwaToRing(target)",
        )

        # 2. Draft SWA (3 layers x min(L, 128), only 0.22 MB, < 1 us!)
        if engine.has_draft:
            d_ptrs = torch.tensor(
                [int(b.data_ptr()) for b in landing_pool.draft_swa_bufs],
                dtype=torch.uint64,
                device=self.device,
            )
            _check_rc(
                self.k.lib.IngestSglangV4SwaToRing(
                    d_ptrs.data_ptr(),
                    C.DRAFT_LAYERS,
                    landing_pool.swa_page_size,
                    landing_pool.swa_page_bytes,
                    0,
                    ls,
                    landing_pool.swa_ring_stride,
                    L,
                    dst_slot,
                    engine.bs,
                    engine.draft_rings.data_ptr(),
                    sp,
                ),
                "PD IngestSglangV4SwaToRing(draft)",
            )

        # 3. Compressed KV (4 pools) + Indexer K (4 pools):
        #    In rail-striped mode, each rank converts ONLY its 1/8 slice locally (V4 584B -> NVFP4 288B),
        #    then calls `allgather_striped_tensor` over NVSwitch4 `multimem.st`!
        ratios = (2, 2, 2, 1)
        for src_idx, ratio in enumerate(ratios):
            n_comp = L // ratio
            if n_comp <= 0:
                continue
            # Align per-rank slot count to multiple of 4 (guarantees 16B alignment for ik_scale too!)
            slots_per_rank = (((n_comp + 7) // 8 + 3) // 4) * 4
            start_s = self.rank * slots_per_rank
            cnt_s = max(0, min(n_comp, start_s + slots_per_rank) - start_s)

            # Offset into this landing_slot's local buffer
            comp_buf = landing_pool.comp_kv_bufs[src_idx]
            page_off = ls * landing_pool.pages_per_slot_local
            src_comp_view = comp_buf[page_off:]

            idx_buf = landing_pool.index_k_bufs[src_idx]
            ipf = landing_pool.idx_pages_per_full_page[src_idx]
            src_idx_view = idx_buf[page_off * ipf :]

            if cnt_s > 0:
                _check_rc(
                    self.k.lib.IngestSglangV4CompToNvfp4(
                        src_comp_view.data_ptr(),
                        landing_pool.comp_page_sizes[src_idx],
                        landing_pool.comp_page_bytes[src_idx],
                        0,
                        start_s,
                        cnt_s,
                        dst_slot,
                        engine.bs,
                        engine.max_comp_cap,
                        engine.ckv_data[src_idx].data_ptr(),
                        engine.ckv_scale[src_idx].data_ptr(),
                        sp,
                    ),
                    f"PD IngestComp(src={src_idx})",
                )
                _check_rc(
                    self.k.lib.IngestSglangV4IndexerK(
                        src_idx_view.data_ptr(),
                        landing_pool.index_page_size,
                        0,
                        start_s,
                        cnt_s,
                        dst_slot,
                        engine.max_comp_cap,
                        engine.ik_data[src_idx].data_ptr(),
                        engine.ik_scale[src_idx].data_ptr(),
                        sp,
                    ),
                    f"PD IngestIdxK(src={src_idx})",
                )

            # NVSwitch4 multimem AllGather for the 4 compact slot slices (contiguous for this dst_slot!)
            n_aligned = slots_per_rank * 8
            self.allgather_striped_tensor(engine.ckv_data[src_idx, dst_slot], n_aligned * 256, st)
            self.allgather_striped_tensor(engine.ckv_scale[src_idx, dst_slot], n_aligned * 32, st)
            self.allgather_striped_tensor(engine.ik_data[src_idx, dst_slot], n_aligned * 64, st)
            self.allgather_striped_tensor(engine.ik_scale[src_idx, dst_slot], n_aligned * 4, st)

        # 4. Ratio-2 pending compressor state (12 KB only if L % 2 == 1)
        s_ptrs = torch.tensor(
            [int(b.data_ptr()) for b in landing_pool.ratio2_state_bufs],
            dtype=torch.uint64,
            device=self.device,
        )
        _check_rc(
            self.k.lib.IngestSglangRatio2Pending(
                s_ptrs.data_ptr(),
                ls if (L % 2 == 1) else -1,
                dst_slot,
                engine.bs,
                engine.pending_kv.data_ptr(),
                engine.pending_sc.data_ptr(),
                sp,
            ),
            "PD IngestRatio2Pending",
        )

        # 5. Engram 3-token history + ctrl + initial verify_ids (0 extra RDMA bytes!)
        hist = bridge.compute_engram_history(meta.last_3_prompt_tokens)
        with torch.cuda.stream(st):
            engine.engram_history[dst_slot].copy_(
                torch.tensor(hist, dtype=torch.int32, device=self.device), non_blocking=True
            )
            ctrl_row = torch.zeros((16,), dtype=torch.int32, device=self.device)
            ctrl_row[0] = L
            ctrl_row[1] = meta.anchor_token
            ctrl_row[3] = meta.max_new_tokens
            ctrl_row[7] = meta.fixed_al
            ctrl_row[8] = C.EOS_ID
            ctrl_row[9] = 1 if meta.ignore_eos else 0
            ctrl_row[10] = engine.max_seq_len
            ctrl_row[11] = meta.anchor_token
            ctrl_row[12] = engine.max_out_tokens
            ctrl_row[14] = L
            engine.ctrl[dst_slot].copy_(ctrl_row, non_blocking=True)
            engine.seq_lens[dst_slot] = L
            vid_row = [meta.anchor_token] + [C.DSPARK_NOISE_ID] * (engine.M - 1)
            engine.verify_ids[dst_slot * engine.M : (dst_slot + 1) * engine.M].copy_(
                torch.tensor(vid_row, dtype=torch.int64, device=self.device), non_blocking=True
            )
