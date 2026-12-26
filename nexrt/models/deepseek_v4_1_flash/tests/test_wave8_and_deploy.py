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

"""Wave V41-8 + Co-located Bridge + PD NVSwitch4 Broadcast TP=8 Verification & Microbench."""

from __future__ import annotations

import json
import os
import statistics
import time
from pathlib import Path

import torch
import torch.distributed as dist

from nexrt.models.deepseek_v4_1_flash import config as C
from nexrt.models.deepseek_v4_1_flash.engine import DSparkV41Engine, KernelSuite, _check_rc
from nexrt.models.deepseek_v4_1_flash.nvls_inbox import NvlsArena
from nexrt.models.deepseek_v4_1_flash.pd_disagg import (
    NvlsStripedKvBroadcaster,
    PDLandingSlotPool,
    PDRequestMeta,
    compute_v41_transfer_budget,
)
from nexrt.models.deepseek_v4_1_flash.sglang_bridge import (
    KvBridgeV41,
    SglangV41PrefillState,
    pack_sglang_v4_from_bf16,
    pack_sglang_v4_indexer_k,
)


def test_cp8_indexer_exact_parity(rank: int, device: torch.device) -> None:
    """Verify IndexScoreAndSelectCp8 matches single-rank IndexScoreAndSelect bit-for-bit at 256K!"""
    bs, M = 4, 6
    R = bs * M
    max_seq = 262144
    max_comp_cap = max_seq + 16
    tk = KernelSuite(R, bs, need_dspark=False)

    torch.manual_seed(20261202)
    # Replicated identical tensors across all 8 ranks (just like real V4.1 KV!)
    iq_data = torch.randint(0, 256, (R, 32, 64), dtype=torch.uint8, device=device)
    iq_scale = torch.randint(120, 134, (R, 32, 4), dtype=torch.uint8, device=device)
    iweights = torch.randn((R, 32), dtype=torch.float32, device=device) * 0.25
    ik_data = torch.randint(0, 256, (bs, max_comp_cap, 64), dtype=torch.uint8, device=device)
    ik_scale = torch.randint(120, 134, (bs, max_comp_cap, 4), dtype=torch.uint8, device=device)

    arena = NvlsArena(device, capacity_bytes=32 * 1024 * 1024)
    inbox, inbox_mc = arena.alloc_u64(2 * 8 * R * 2560)
    bar, bar_mc = arena.alloc_u64((2 * R + 1) // 2)
    cand_bar, cand_bar_mc = arena.alloc_u64((2 * R + 1) // 2)
    row_cnt = torch.zeros((R,), dtype=torch.uint32, device=device)
    cand_cnt = torch.zeros((R,), dtype=torch.uint32, device=device)
    status = torch.zeros((1,), dtype=torch.int32, device=device)
    torch.cuda.synchronize(device)
    dist.barrier()

    scores_ref = torch.empty((R, max_comp_cap), dtype=torch.float32, device=device)
    scores_cp8 = torch.empty((R, 32800), dtype=torch.float32, device=device)
    cand_keys_ref = torch.empty((R, 16384), dtype=torch.int32, device=device)
    cand_keys_cp8 = torch.empty((R, 2048), dtype=torch.int32, device=device)
    cand_blocks_ref = torch.empty((R, 2048), dtype=torch.int32, device=device)
    cand_blocks_cp8 = torch.empty((R, 2048), dtype=torch.int32, device=device)
    topk_ref = torch.empty((R, 512), dtype=torch.int32, device=device)
    topk_cp8 = torch.empty((R, 512), dtype=torch.int32, device=device)
    st = torch.cuda.current_stream(device)

    for case_name, seq_list in [
        ("uniform_256k", [262144, 262144, 262144, 262144]),
        ("mixed_256k_128k_8k_251", [262144, 131072, 8192, 251]),
    ]:
        seq_lens = torch.tensor(seq_list, dtype=torch.int32, device=device)

        # 1. Ratio=2 (L2/8/14)
        sc_r2 = max_comp_cap // 2
        _check_rc(
            tk.attn.IndexScoreAndSelect(
                iq_data.data_ptr(), iq_scale.data_ptr(), iweights.data_ptr(),
                ik_data.data_ptr(), ik_scale.data_ptr(), seq_lens.data_ptr(), 0,
                2, 0, 0, M, max_comp_cap, sc_r2,
                scores_ref.data_ptr(), 0, 0, topk_ref.data_ptr(), st.cuda_stream,
            ),
            "ref r2",
        )
        _check_rc(
            tk.attn.IndexScoreAndSelectCp8(
                iq_data.data_ptr(), iq_scale.data_ptr(), iweights.data_ptr(),
                ik_data.data_ptr(), ik_scale.data_ptr(), seq_lens.data_ptr(), 0,
                2, 0, 0, M, max_comp_cap, sc_r2, rank,
                scores_cp8.data_ptr(), 0,
                inbox.data_ptr(), inbox_mc, bar.data_ptr(), bar_mc, row_cnt.data_ptr(),
                cand_bar.data_ptr(), cand_bar_mc, cand_cnt.data_ptr(), status.data_ptr(),
                0, topk_cp8.data_ptr(), st.cuda_stream,
            ),
            "cp8 r2",
        )
        torch.cuda.synchronize(device)
        assert int(status.item()) == 0, f"NVLS timeout on r2: {status.item()}"
        if not torch.equal(topk_ref, topk_cp8):
            diff = (topk_ref != topk_cp8).sum().item()
            raise AssertionError(
                f"{case_name} r2 topk mismatch on rank {rank}: {diff} diffs, "
                f"ref[0,:8]={topk_ref[0,:8].tolist()} cp8[0,:8]={topk_cp8[0,:8].tolist()}"
            )

        # 2. Ratio=1 Candidate Source (L20)
        sc_r1 = max_comp_cap
        _check_rc(
            tk.attn.IndexScoreAndSelect(
                iq_data.data_ptr(), iq_scale.data_ptr(), iweights.data_ptr(),
                ik_data.data_ptr(), ik_scale.data_ptr(), seq_lens.data_ptr(), 0,
                1, 0, 1, M, max_comp_cap, sc_r1,
                scores_ref.data_ptr(), 0, cand_blocks_ref.data_ptr(), topk_ref.data_ptr(), st.cuda_stream,
            ),
            "ref L20",
        )
        _check_rc(
            tk.attn.IndexScoreAndSelectCp8(
                iq_data.data_ptr(), iq_scale.data_ptr(), iweights.data_ptr(),
                ik_data.data_ptr(), ik_scale.data_ptr(), seq_lens.data_ptr(), 0,
                1, 0, 1, M, max_comp_cap, sc_r1, rank,
                scores_cp8.data_ptr(), 0,
                inbox.data_ptr(), inbox_mc, bar.data_ptr(), bar_mc, row_cnt.data_ptr(),
                cand_bar.data_ptr(), cand_bar_mc, cand_cnt.data_ptr(), status.data_ptr(),
                cand_blocks_cp8.data_ptr(), topk_cp8.data_ptr(), st.cuda_stream,
            ),
            "cp8 L20",
        )
        torch.cuda.synchronize(device)
        assert int(status.item()) == 0, f"NVLS timeout on L20: {status.item()}"
        assert torch.equal(topk_ref, topk_cp8), f"{case_name} L20 topk mismatch!"
        # Candidate blocks are unordered sets of 2048 block IDs — compare sorted!
        assert torch.equal(
            torch.sort(cand_blocks_ref, dim=-1).values,
            torch.sort(cand_blocks_cp8, dim=-1).values,
        ), f"{case_name} L20 cand_blocks set mismatch!"

        # 3. Ratio=1 Candidate Consumer (L24/28/32/36) using shared cand_blocks_ref
        _check_rc(
            tk.attn.IndexScoreAndSelect(
                iq_data.data_ptr(), iq_scale.data_ptr(), iweights.data_ptr(),
                ik_data.data_ptr(), ik_scale.data_ptr(), seq_lens.data_ptr(), cand_blocks_ref.data_ptr(),
                1, 1, 0, M, max_comp_cap, 16384,
                scores_ref.data_ptr(), cand_keys_ref.data_ptr(), 0, topk_ref.data_ptr(), st.cuda_stream,
            ),
            "ref L24",
        )
        _check_rc(
            tk.attn.IndexScoreAndSelectCp8(
                iq_data.data_ptr(), iq_scale.data_ptr(), iweights.data_ptr(),
                ik_data.data_ptr(), ik_scale.data_ptr(), seq_lens.data_ptr(), cand_blocks_ref.data_ptr(),
                1, 1, 0, M, max_comp_cap, 16384, rank,
                scores_cp8.data_ptr(), cand_keys_cp8.data_ptr(),
                inbox.data_ptr(), inbox_mc, bar.data_ptr(), bar_mc, row_cnt.data_ptr(),
                cand_bar.data_ptr(), cand_bar_mc, cand_cnt.data_ptr(), status.data_ptr(),
                0, topk_cp8.data_ptr(), st.cuda_stream,
            ),
            "cp8 L24",
        )
        torch.cuda.synchronize(device)
        assert int(status.item()) == 0, f"NVLS timeout on L24: {status.item()}"
        assert torch.equal(topk_ref, topk_cp8), f"{case_name} L24 topk mismatch!"
        if rank == 0:
            print(f"[PASS] CP8 Indexer exact 100% parity ({case_name}): r2, L20 (top512+cand2048), L24!", flush=True)

    # Microbenchmark full 8-layer indexer time at 256K BS=4 M=6: Single-Rank vs CP8!
    seq_lens = torch.tensor([262144, 262144, 262144, 262144], dtype=torch.int32, device=device)
    def run_all8(use_cp8: bool) -> float:
        for _ in range(3):
            _exec_all8(use_cp8)
        torch.cuda.synchronize(device)
        dist.barrier()
        times = []
        for _ in range(10):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            _exec_all8(use_cp8)
            e1.record()
            torch.cuda.synchronize(device)
            times.append(e0.elapsed_time(e1))
        return statistics.median(times)

    def _exec_all8(use_cp8: bool):
        for r_l, u_c, is_c, sc in [
            (2, 0, 0, max_comp_cap // 2), (2, 0, 0, max_comp_cap // 2), (2, 0, 0, max_comp_cap // 2),
            (1, 0, 1, max_comp_cap),
            (1, 1, 0, 16384), (1, 1, 0, 16384), (1, 1, 0, 16384), (1, 1, 0, 16384),
        ]:
            if use_cp8:
                tk.attn.IndexScoreAndSelectCp8(
                    iq_data.data_ptr(), iq_scale.data_ptr(), iweights.data_ptr(),
                    ik_data.data_ptr(), ik_scale.data_ptr(), seq_lens.data_ptr(),
                    cand_blocks_cp8.data_ptr() if u_c else 0,
                    r_l, u_c, is_c, M, max_comp_cap, sc, rank,
                    scores_cp8.data_ptr(), cand_keys_cp8.data_ptr() if u_c else 0,
                    inbox.data_ptr(), inbox_mc, bar.data_ptr(), bar_mc, row_cnt.data_ptr(),
                    cand_bar.data_ptr(), cand_bar_mc, cand_cnt.data_ptr(), status.data_ptr(),
                    cand_blocks_cp8.data_ptr() if is_c else 0, topk_cp8.data_ptr(), st.cuda_stream,
                )
            else:
                tk.attn.IndexScoreAndSelect(
                    iq_data.data_ptr(), iq_scale.data_ptr(), iweights.data_ptr(),
                    ik_data.data_ptr(), ik_scale.data_ptr(), seq_lens.data_ptr(),
                    cand_blocks_ref.data_ptr() if u_c else 0,
                    r_l, u_c, is_c, M, max_comp_cap, sc,
                    scores_ref.data_ptr(), cand_keys_ref.data_ptr() if u_c else 0,
                    cand_blocks_ref.data_ptr() if is_c else 0, topk_ref.data_ptr(), st.cuda_stream,
                )

    t_ref = run_all8(False)
    t_cp8 = run_all8(True)
    if rank == 0:
        print(
            f"[BENCH] 256K BS=4 M=6 All-8-Layer Indexer: single-rank={t_ref:.3f} ms -> CP8={t_cp8:.3f} ms ({t_ref/t_cp8:.2f}x speedup, -{t_ref-t_cp8:.3f} ms!)",
            flush=True,
        )


def test_kv_bridge_and_pd_nvls_broadcast(rank: int, device: torch.device) -> dict:
    """Verify Co-located KV Bridge AND Multi-P->1-D PD NVSwitch4 Broadcast bit-for-bit + measure latency!"""
    bridge = KvBridgeV41(device, engram_meta=None)
    bcast = NvlsStripedKvBroadcaster(device, slab_bytes=32 * 1024 * 1024)
    results = {}

    class _DummyEngine:
        def __init__(self, bs: int, M: int, max_seq: int):
            self.bs = bs
            self.M = M
            self.max_seq_len = max_seq
            self.max_comp_cap = max_seq
            self.max_out_tokens = 512
            self.has_draft = True
            self.target_rings = torch.zeros((C.LAYERS, bs, C.SPEC_WINDOW_SLOTS, C.HEAD_DIM), dtype=torch.bfloat16, device=device)
            self.draft_rings = torch.zeros((C.DRAFT_LAYERS, bs, C.SPEC_WINDOW_SLOTS, C.HEAD_DIM), dtype=torch.bfloat16, device=device)
            self.ckv_data = torch.zeros((4, bs, max_seq, 256), dtype=torch.uint8, device=device)
            self.ckv_scale = torch.zeros((4, bs, max_seq, 32), dtype=torch.uint8, device=device)
            self.ik_data = torch.zeros((4, bs, max_seq, 64), dtype=torch.uint8, device=device)
            self.ik_scale = torch.zeros((4, bs, max_seq, 4), dtype=torch.uint8, device=device)
            self.pending_kv = torch.zeros((3, bs, C.HEAD_DIM), dtype=torch.float32, device=device)
            self.pending_sc = torch.full((3, bs, C.HEAD_DIM), float("-inf"), dtype=torch.float32, device=device)
            self.engram_history = torch.zeros((bs, 3), dtype=torch.int32, device=device)
            self.ctrl = torch.zeros((bs, 16), dtype=torch.int32, device=device)
            self.seq_lens = torch.zeros((bs,), dtype=torch.int32, device=device)
            self.verify_ids = torch.zeros((bs * M,), dtype=torch.int64, device=device)

    for seq_len in (8193, 262144):  # test odd 8193 (exercises Ratio-2 pending!) AND 256K!
        cap = ((seq_len + 255) // 256) * 256 + 256
        eng_coloc = _DummyEngine(1, 6, cap)
        eng_pd = _DummyEngine(1, 6, cap)
        budget = compute_v41_transfer_budget(seq_len)

        # Build synthetic SGLang V4.1 KV state (replicated identically on all ranks)
        torch.manual_seed(1017 + seq_len)
        page_size = 64
        idx_page_size = 16
        swa_stride = 144
        n_win = min(seq_len, 128)
        # Fill 40 target SWA + 3 draft SWA (only last 128 positions needed in ring!)
        swa_bufs, swa_pb = [], 0
        for _ in range(C.LAYERS):
            raw = torch.randn((swa_stride, 512), dtype=torch.bfloat16, device=device) * 0.5
            b, swa_pb = pack_sglang_v4_from_bf16(raw, page_size)
            swa_bufs.append(b)
        d_swa_bufs = []
        for _ in range(C.DRAFT_LAYERS):
            raw = torch.randn((swa_stride, 512), dtype=torch.bfloat16, device=device) * 0.5
            b, _ = pack_sglang_v4_from_bf16(raw, page_size)
            d_swa_bufs.append(b)

        # For 256K, generate fast quantized KVLayout.V4 buffers directly (fast GPU tensor fill!)
        comp_bufs, comp_ps, comp_pb, idx_bufs, idx_ps = [], [], [], [], []
        for src_idx, ratio in enumerate((2, 2, 2, 1)):
            n_comp = seq_len // ratio
            ps = page_size // ratio
            pb = ((ps * 584 + 575) // 576) * 576
            n_pages = (n_comp + ps - 1) // ps
            # Random valid FP8/BF16/UE8M0 bytes
            cb = torch.randint(1, 120, (n_pages, pb), dtype=torch.uint8, device=device)
            # Keep UE8M0 scales in sane range [122..130] so values are finite
            cb[:, ps * 576 : ps * 576 + ps * 8] = torch.randint(
                122, 130, (n_pages, ps * 8), dtype=torch.uint8, device=device
            )
            comp_bufs.append(cb)
            comp_ps.append(ps)
            comp_pb.append(pb)

            n_idx_pages = (n_comp + idx_page_size - 1) // idx_page_size
            ib = torch.randint(0, 256, (n_idx_pages, idx_page_size * 68), dtype=torch.uint8, device=device)
            idx_bufs.append(ib)
            idx_ps.append(idx_page_size)

        r2_states = [torch.randn((2, 1024), dtype=torch.float32, device=device) for _ in range(3)]
        state = SglangV41PrefillState(
            target_swa_bufs=swa_bufs,
            target_swa_page_size=page_size,
            target_swa_page_bytes=swa_pb,
            target_swa_locs=None,
            target_req_pool_idx=0,
            target_swa_ring_stride=swa_stride,
            draft_swa_bufs=d_swa_bufs,
            draft_swa_page_size=page_size,
            draft_swa_page_bytes=swa_pb,
            draft_swa_locs=None,
            draft_req_pool_idx=0,
            draft_swa_ring_stride=swa_stride,
            comp_kv_bufs=comp_bufs,
            comp_kv_page_sizes=comp_ps,
            comp_kv_page_bytes=comp_pb,
            comp_locs=None,
            index_k_bufs=idx_bufs,
            index_k_page_sizes=idx_ps,
            ratio2_state_bufs=r2_states,
            ratio2_state_loc=0 if (seq_len % 2 == 1) else -1,
        )

        # 1. Benchmark Co-located ingest (Mode A)
        for _ in range(2):
            bridge.ingest_slot(eng_coloc, 0, state, seq_len, 42, [10, 20, 30])
        torch.cuda.synchronize(device)
        coloc_times = []
        for _ in range(10):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            bridge.ingest_slot(eng_coloc, 0, state, seq_len, 42, [10, 20, 30])
            e1.record()
            torch.cuda.synchronize(device)
            coloc_times.append(e0.elapsed_time(e1))
        coloc_ms = statistics.median(coloc_times)

        # 2. Populate PD Rail-Striped Landing Pool (each rank r ONLY gets its 1/8 stripe!)
        landing = PDLandingSlotPool(
            num_slots=1, max_seq_len=cap, device=device,
            full_page_size=page_size, index_page_size=idx_page_size,
            swa_ring_stride=swa_stride, rail_striped=True,
        )
        for l in range(C.LAYERS):
            landing.target_swa_bufs[l][: swa_bufs[l].shape[0]].copy_(swa_bufs[l])
        for d in range(C.DRAFT_LAYERS):
            landing.draft_swa_bufs[d][: d_swa_bufs[d].shape[0]].copy_(d_swa_bufs[d])
        for s in range(3):
            landing.ratio2_state_bufs[s][0].copy_(r2_states[s][0])
        # Copy ONLY rank r's 1/8 compressed KV + indexer K slice into landing slot 0 (contiguous!)
        for src_idx, ratio in enumerate((2, 2, 2, 1)):
            n_comp = seq_len // ratio
            slots_per_rank = (((n_comp + 7) // 8 + 3) // 4) * 4
            start_s = rank * slots_per_rank
            cnt_s = max(0, min(n_comp, start_s + slots_per_rank) - start_s)
            if cnt_s > 0:
                ps = comp_ps[src_idx]
                assert start_s % ps == 0 or seq_len == 8193
                # Copy slot-by-slot pages for exact boundary fidelity (even for odd 8193!)
                if start_s % ps == 0:
                    p0 = start_s // ps
                    np_cnt = (cnt_s + ps - 1) // ps
                    landing.comp_kv_bufs[src_idx][:np_cnt].copy_(comp_bufs[src_idx][p0 : p0 + np_cnt])
                else:
                    # Copy individual V4 slots into landing page 0..
                    for j in range(cnt_s):
                        sl = start_s + j
                        sp, so = sl // ps, sl % ps
                        dp, do = j // ps, j % ps
                        landing.comp_kv_bufs[src_idx][dp, do * 576 : (do + 1) * 576].copy_(
                            comp_bufs[src_idx][sp, so * 576 : (so + 1) * 576]
                        )
                        landing.comp_kv_bufs[src_idx][dp, ps * 576 + do * 8 : ps * 576 + (do + 1) * 8].copy_(
                            comp_bufs[src_idx][sp, ps * 576 + so * 8 : ps * 576 + (so + 1) * 8]
                        )
                if start_s % idx_page_size == 0:
                    ip0 = start_s // idx_page_size
                    nip = (cnt_s + idx_page_size - 1) // idx_page_size
                    landing.index_k_bufs[src_idx][:nip].copy_(idx_bufs[src_idx][ip0 : ip0 + nip])
                else:
                    for j in range(cnt_s):
                        sl = start_s + j
                        sp, so = sl // idx_page_size, sl % idx_page_size
                        dp, do = j // idx_page_size, j % idx_page_size
                        landing.index_k_bufs[src_idx][dp, do * 64 : (do + 1) * 64].copy_(
                            idx_bufs[src_idx][sp, so * 64 : (so + 1) * 64]
                        )
                        landing.index_k_bufs[src_idx][dp, idx_page_size * 64 + do * 4 : idx_page_size * 64 + (do + 1) * 4].copy_(
                            idx_bufs[src_idx][sp, idx_page_size * 64 + so * 4 : idx_page_size * 64 + (so + 1) * 4]
                        )

        meta = PDRequestMeta(
            req_id=f"pd-{seq_len}",
            prefill_node_id="P0",
            seq_len=seq_len,
            anchor_token=42,
            last_3_prompt_tokens=[10, 20, 30],
            landing_slot=0,
        )
        # Warmup + Verify bit-for-bit parity vs Co-located ingest on ALL 8 ranks!
        bcast.ingest_and_broadcast_request(eng_pd, bridge, 0, landing, meta)
        torch.cuda.synchronize(device)
        assert int(bcast.status.item()) == 0, f"NVLS bcast status={bcast.status.item()}"
        assert torch.equal(eng_coloc.target_rings, eng_pd.target_rings), "target_rings mismatch!"
        assert torch.equal(eng_coloc.draft_rings, eng_pd.draft_rings), "draft_rings mismatch!"
        assert torch.equal(eng_coloc.pending_kv, eng_pd.pending_kv), "pending_kv mismatch!"
        assert torch.equal(eng_coloc.pending_sc, eng_pd.pending_sc), "pending_sc mismatch!"
        for src_idx, ratio in enumerate((2, 2, 2, 1)):
            nc = seq_len // ratio
            assert torch.equal(eng_coloc.ckv_data[src_idx, 0, :nc], eng_pd.ckv_data[src_idx, 0, :nc]), f"ckv_data src={src_idx}"
            assert torch.equal(eng_coloc.ckv_scale[src_idx, 0, :nc], eng_pd.ckv_scale[src_idx, 0, :nc]), f"ckv_scale src={src_idx}"
            assert torch.equal(eng_coloc.ik_data[src_idx, 0, :nc], eng_pd.ik_data[src_idx, 0, :nc]), f"ik_data src={src_idx}"
            assert torch.equal(eng_coloc.ik_scale[src_idx, 0, :nc], eng_pd.ik_scale[src_idx, 0, :nc]), f"ik_scale src={src_idx}"

        # Benchmark PD rail-striped convert + NVSwitch4 multimem AllGather across 8xH200!
        dist.barrier()
        pd_times = []
        for _ in range(10):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            bcast.ingest_and_broadcast_request(eng_pd, bridge, 0, landing, meta)
            e1.record()
            torch.cuda.synchronize(device)
            pd_times.append(e0.elapsed_time(e1))
        pd_ms = statistics.median(pd_times)
        # Gather rank MAX
        t_all = [None] * 8
        dist.all_gather_object(t_all, (coloc_ms, pd_ms))
        if rank == 0:
            coloc_max = max(x[0] for x in t_all)
            pd_max = max(x[1] for x in t_all)
            bw_gbs = (budget.total_compact_nvls_bytes / 1e9) / (pd_max / 1e3)
            results[str(seq_len)] = {
                "sglang_wire_mb": budget.total_sglang_wire_bytes / 1e6,
                "compact_nvls_mb": budget.total_compact_nvls_bytes / 1e6,
                "rdma_per_nic_mb": budget.total_sglang_wire_bytes / 8e6,
                "coloc_ingest_ms": coloc_max,
                "pd_striped_ingest_plus_nvls_ms": pd_max,
                "effective_nvls_ingest_gbs": bw_gbs,
            }
            print(
                f"[PASS] KV Bridge & PD NVSwitch4 Broadcast (L={seq_len}): "
                f"bit-exact 8/8 ranks! wire={budget.total_sglang_wire_bytes/1e6:.2f}MB "
                f"(rail-striped {budget.total_sglang_wire_bytes/8e6:.2f}MB/NIC) -> compact={budget.total_compact_nvls_bytes/1e6:.2f}MB | "
                f"Co-located ingest={coloc_max:.3f} ms | PD 1/8-convert+NVSwitch4-bcast={pd_max:.3f} ms ({bw_gbs:.1f} GB/s)",
                flush=True,
            )
    return results


def main():
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    test_cp8_indexer_exact_parity(rank, device)
    res = test_kv_bridge_and_pd_nvls_broadcast(rank, device)
    if rank == 0:
        out_env = os.environ.get("DSV41_BENCH_OUT_DIR", "")
        if out_env:
            out = Path(out_env)
            out.mkdir(parents=True, exist_ok=True)
            (out / "bridge_and_pd_bench.json").write_text(json.dumps(res, indent=2) + "\n")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
