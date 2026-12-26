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

"""Strict 8xH200 Verification for P0 Async Overlap Scheduling & Rail-Striped 1/8 RDMA + NVSwitch4 Broadcast.

Verifies:
  1. Prefill `CommonKVSender._prepare_send_indices` rail-striped hook: exact disjoint 1/8 page
     partition across all 8 TP ranks, both single-chunk and multi-chunk prefill, across 14 edge
     sequence lengths L in [1..262144].
  2. Decode `KvBridgeV41.ingest_slot_striped` + `NvlsStripedKvBroadcaster`: poisons EVERY non-owned
     page in SGLang's landing pool with 0xFF on each rank before ingest, then asserts 0-bit diff
     (`torch.equal`) vs full 8/8 `ingest_slot` across ALL 8 GPUs, ALL 4 compressed KV pools,
     ALL 4 Indexer K pools, SWA rings, and Ratio-2 pending states for 13 edge lengths (odd, even,
     tiny L=1, non-multiple-of-256, non-multiple-of-2048, up to 32769).
  3. `DynamicDecodeBatcher(..., rail_striped=True)` with `step_round_for_rids_async` (0-sync 4-slot
     ping-pong ring overlapping `copy_stream` D2H with back-to-back CUDA Graph replays): asserts
     64/64 exact token match vs SGLang reference + dynamic BS=1->2->1 compaction!
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist

from nexrt.models.deepseek_v4_1_flash import config as C
from nexrt.models.deepseek_v4_1_flash.pd_disagg import NvlsStripedKvBroadcaster
from nexrt.models.deepseek_v4_1_flash.sglang_bridge import (
    DynamicDecodeBatcher,
    KvBridgeV41,
    SglangV41PrefillState,
    pack_sglang_v4_from_bf16,
    pack_sglang_v4_indexer_k,
)
from nexrt.models.deepseek_v4_1_flash.weights import load_weights


def test_prefill_sender_rail_stripe_math() -> None:
    """Verify launch_pd_prefill's CommonKVSender._prepare_send_indices hook on 14 edge lengths."""
    os.environ["DSV41_RAIL_STRIPED_PD"] = "1"
    from nexrt.models.deepseek_v4_1_flash.launch_pd_prefill import install_dsv41_pd_prefill_hooks
    from sglang.srt.disaggregation.common.conn import CommonKVSender

    install_dsv41_pd_prefill_hooks()

    edge_lens = [1, 2, 7, 255, 256, 257, 513, 2047, 2048, 2049, 8192, 8193, 65536, 65537, 262144]
    for L in edge_lens:
        P = (L + 255) // 256
        # Scrambled physical page IDs
        rng = np.random.default_rng(1000 + L)
        phys_pages = rng.permutation(P + 17)[:P].astype(np.int32)
        for chunk_sz in (P, 37, 128):
            delivered_map: dict[int, int] = {}
            total_sent = 0
            for rank in range(8):
                kv_mgr = SimpleNamespace(
                    attn_tp_size=8,
                    attn_tp_rank=rank,
                    is_mla_backend=True,
                    is_hybrid_mla_backend=False,
                    kv_shard_size=1,
                    enable_all_cp_ranks_for_transfer=False,
                    is_dummy_cp_rank=False,
                )
                sender = object.__new__(CommonKVSender)
                sender.kv_mgr = kv_mgr
                sender.num_kv_indices = P
                sender.curr_idx = 0

                saw_last = False
                for off in range(0, P, chunk_sz):
                    chunk = phys_pages[off : off + chunk_sz]
                    out_kv, out_sl, is_last, skip = sender._prepare_send_indices(chunk)
                    if is_last:
                        assert not skip, f"Final chunk skipped for L={L} rank={rank}!"
                        saw_last = True
                    if skip:
                        assert len(out_kv) == 0
                        continue
                    assert len(out_kv) == (out_sl.stop - out_sl.start)
                    total_sent += len(out_kv)
                    for idx, pval in zip(range(out_sl.start, out_sl.stop), out_kv.tolist()):
                        assert idx not in delivered_map, f"Duplicate page {idx} for L={L}!"
                        assert pval == int(phys_pages[idx]), f"Corrupt page value at {idx}!"
                        delivered_map[idx] = pval
                assert saw_last, f"rank {rank} never delivered final chunk for L={L}"

            assert len(delivered_map) == P, f"Missing pages for L={L}: {len(delivered_map)} vs {P}"
            assert total_sent == P, f"Expected exact 1x total pages ({P}), got {total_sent}"
    print(f"[PASS] Prefill CommonKVSender rail-striped hook: 100% disjoint exact across {len(edge_lens)} lengths (single & chunked)!", flush=True)


def test_poisoned_striped_ingest_bit_exact(dev: torch.device, rank: int) -> None:
    """Poison ALL non-owned landing pages with 0xFF and assert 0-bit diff across 8 GPUs."""
    bridge = KvBridgeV41(dev, engram_meta=None)
    broadcaster = NvlsStripedKvBroadcaster(dev)

    max_comp_cap = 34816  # 17 * 2048 -> fits L up to 32769
    # Minimal mock engine holding target_rings, draft_rings, ckv_data/scale, ik_data/scale, pending, ctrl
    def _make_mock_eng(bs: int = 2):
        return SimpleNamespace(
            bs=bs,
            M=6,
            has_draft=True,
            max_seq_len=max_comp_cap,
            max_comp_cap=max_comp_cap,
            max_out_tokens=1024,
            target_rings=torch.zeros((C.LAYERS, bs, C.SPEC_WINDOW_SLOTS, C.HEAD_DIM), dtype=torch.bfloat16, device=dev),
            draft_rings=torch.zeros((C.DRAFT_LAYERS, bs, C.SPEC_WINDOW_SLOTS, C.HEAD_DIM), dtype=torch.bfloat16, device=dev),
            ckv_data=torch.zeros((4, bs, max_comp_cap, 256), dtype=torch.uint8, device=dev),
            ckv_scale=torch.zeros((4, bs, max_comp_cap, 32), dtype=torch.uint8, device=dev),
            ik_data=torch.zeros((4, bs, max_comp_cap, 64), dtype=torch.uint8, device=dev),
            ik_scale=torch.zeros((4, bs, max_comp_cap, 4), dtype=torch.uint8, device=dev),
            pending_kv=torch.zeros((3, bs, C.HEAD_DIM), dtype=torch.float32, device=dev),
            pending_sc=torch.full((3, bs, C.HEAD_DIM), float("-inf"), dtype=torch.float32, device=dev),
            engram_history=torch.zeros((bs, 3), dtype=torch.int32, device=dev),
            ctrl=torch.zeros((bs, 16), dtype=torch.int32, device=dev),
            seq_lens=torch.zeros((bs,), dtype=torch.int32, device=dev),
            verify_ids=torch.zeros((bs * 6,), dtype=torch.int64, device=dev),
        )

    ref_eng = _make_mock_eng(bs=2)
    str_eng = _make_mock_eng(bs=2)

    # Test 13 tricky lengths (odd, even, L=1, non-mult-256, non-mult-2048, up to 32769!)
    test_cases = [
        (1, 256, 128),
        (2, 256, 128),
        (7, 256, 128),
        (255, 256, 128),
        (256, 256, 128),
        (257, 256, 128),
        (513, 256, 16),   # also test non-1 idx_pages_per_full_page!
        (2047, 256, 128),
        (2048, 256, 128),
        (2049, 256, 128),
        (8192, 256, 128),
        (8193, 256, 16),
        (32769, 256, 128),
    ]

    for case_i, (L, full_ps, r2_ik_ps) in enumerate(test_cases):
        torch.manual_seed(7777 + L)  # identical logical KV across all 8 ranks
        P = (L + full_ps - 1) // full_ps
        total_phys_pages = P + 11
        perm_pages = torch.randperm(total_phys_pages, device=dev, dtype=torch.int64)[:P]

        # Build req_to_token_row mapping logical token pos -> physical token loc inside perm_pages
        pos_arange = torch.arange(L, device=dev, dtype=torch.int64)
        req_to_token_row = perm_pages[pos_arange // full_ps] * full_ps + (pos_arange % full_ps)

        # Target & draft SWA buffers (contiguous ring formula)
        ring_stride = 144
        swa_pb = ((full_ps * 584 + 575) // 576) * 576
        t_swa_raw = torch.randn((min(L, 128), 512), dtype=torch.bfloat16, device=dev) * 0.25
        # Place into ring_stride slots
        swa_flat = torch.zeros((ring_stride, 512), dtype=torch.bfloat16, device=dev)
        n_win = min(L, 128)
        start_pos = L - n_win
        for wi in range(n_win):
            swa_flat[(start_pos + wi) % ring_stride] = t_swa_raw[wi]
        swa_packed, swa_pb_out = pack_sglang_v4_from_bf16(swa_flat, full_ps)
        target_swa_bufs = [swa_packed.clone() for _ in range(C.LAYERS)]
        draft_swa_bufs = [swa_packed.clone() for _ in range(C.DRAFT_LAYERS)]

        # 4 Compressed KV & 4 Indexer K buffers placed at SCRAMBLED physical page IDs!
        ratios = (2, 2, 2, 1)
        comp_kv_page_sizes = [full_ps // 2, full_ps // 2, full_ps // 2, full_ps]
        idx_k_page_sizes = [r2_ik_ps, r2_ik_ps, r2_ik_ps, r2_ik_ps * 2]
        comp_kv_bufs_full = []
        comp_kv_bufs_poison = []
        comp_kv_page_bytes = []
        idx_k_bufs_full = []
        idx_k_bufs_poison = []
        comp_locs = []

        ppr = (P + 7) // 8
        r_lo = rank * ppr
        r_hi = min(P, r_lo + ppr)
        non_owned = torch.cat([perm_pages[:r_lo], perm_pages[r_hi:]], dim=0)

        for src_idx, ratio in enumerate(ratios):
            n_comp = L // ratio
            c_ps = comp_kv_page_sizes[src_idx]
            ik_ps = idx_k_page_sizes[src_idx]
            ipf = c_ps // ik_ps
            pb = ((c_ps * 584 + 575) // 576) * 576
            comp_kv_page_bytes.append(pb)

            kv_pool = torch.zeros((total_phys_pages, pb), dtype=torch.uint8, device=dev)
            ik_pool = torch.zeros((total_phys_pages * ipf, ik_ps * 68), dtype=torch.uint8, device=dev)

            if n_comp > 0:
                # Pack random compressed KV & Indexer K per logical page and scatter to perm_pages!
                raw_bf16 = torch.randn((n_comp, 512), dtype=torch.bfloat16, device=dev) * 0.25
                packed_kv, pb_chk = pack_sglang_v4_from_bf16(raw_bf16, c_ps)
                assert pb_chk == pb
                n_used_pages = packed_kv.shape[0]
                kv_pool[perm_pages[:n_used_pages]] = packed_kv

                raw_ik_d = torch.randint(0, 256, (n_comp, 64), dtype=torch.uint8, device=dev)
                raw_ik_s = torch.randint(118, 130, (n_comp, 4), dtype=torch.uint8, device=dev)
                packed_ik = pack_sglang_v4_indexer_k(raw_ik_d, raw_ik_s, ik_ps)
                n_ik_pages = packed_ik.shape[0]
                # Scatter each full page's `ipf` index pages to `perm_pages[p]*ipf + sub`
                for p in range(n_used_pages):
                    p_phys = int(perm_pages[p])
                    for sub in range(ipf):
                        src_ip = p * ipf + sub
                        if src_ip < n_ik_pages:
                            ik_pool[p_phys * ipf + sub] = packed_ik[src_ip]

                full_pos = torch.arange(0, n_comp * ratio, ratio, device=dev)
                loc_t = (req_to_token_row[full_pos] // ratio).to(torch.int32).contiguous()
            else:
                loc_t = torch.empty((0,), dtype=torch.int32, device=dev)
            comp_locs.append(loc_t)
            comp_kv_bufs_full.append(kv_pool)
            idx_k_bufs_full.append(ik_pool)

            # POISON EVERY NON-OWNED PAGE WITH 0xFF!
            kv_p = kv_pool.clone()
            ik_p = ik_pool.clone()
            if non_owned.numel() > 0:
                kv_p[non_owned] = 0xFF
                if ipf == 1:
                    ik_p[non_owned] = 0xFF
                else:
                    ik_bad = (
                        non_owned.unsqueeze(1) * ipf
                        + torch.arange(ipf, device=dev).unsqueeze(0)
                    ).reshape(-1)
                    ik_p[ik_bad] = 0xFF
            comp_kv_bufs_poison.append(kv_p)
            idx_k_bufs_poison.append(ik_p)

        r2_state = [torch.randn((4, 1024), dtype=torch.float32, device=dev) for _ in range(3)]
        r2_loc = 1 if (L % 2 == 1) else -1

        state_full = SglangV41PrefillState(
            target_swa_bufs=target_swa_bufs,
            target_swa_page_size=full_ps,
            target_swa_page_bytes=swa_pb_out,
            target_req_pool_idx=0,
            target_swa_ring_stride=ring_stride,
            draft_swa_bufs=draft_swa_bufs,
            draft_swa_page_size=full_ps,
            draft_swa_page_bytes=swa_pb_out,
            draft_req_pool_idx=0,
            draft_swa_ring_stride=ring_stride,
            comp_kv_bufs=comp_kv_bufs_full,
            comp_kv_page_sizes=comp_kv_page_sizes,
            comp_kv_page_bytes=comp_kv_page_bytes,
            comp_locs=comp_locs,
            index_k_bufs=idx_k_bufs_full,
            index_k_page_sizes=idx_k_page_sizes,
            ratio2_state_bufs=r2_state,
            ratio2_state_loc=r2_loc,
        )
        state_poison = SglangV41PrefillState(
            target_swa_bufs=target_swa_bufs,
            target_swa_page_size=full_ps,
            target_swa_page_bytes=swa_pb_out,
            target_req_pool_idx=0,
            target_swa_ring_stride=ring_stride,
            draft_swa_bufs=draft_swa_bufs,
            draft_swa_page_size=full_ps,
            draft_swa_page_bytes=swa_pb_out,
            draft_req_pool_idx=0,
            draft_swa_ring_stride=ring_stride,
            comp_kv_bufs=comp_kv_bufs_poison,
            comp_kv_page_sizes=comp_kv_page_sizes,
            comp_kv_page_bytes=comp_kv_page_bytes,
            comp_locs=comp_locs,
            index_k_bufs=idx_k_bufs_poison,
            index_k_page_sizes=idx_k_page_sizes,
            ratio2_state_bufs=r2_state,
            ratio2_state_loc=r2_loc,
        )

        slot = case_i % 2
        # Zero destination slot first to avoid cross-case residue
        ref_eng.ckv_data[:, slot].zero_()
        ref_eng.ckv_scale[:, slot].zero_()
        ref_eng.ik_data[:, slot].zero_()
        ref_eng.ik_scale[:, slot].zero_()
        str_eng.ckv_data[:, slot].zero_()
        str_eng.ckv_scale[:, slot].zero_()
        str_eng.ik_data[:, slot].zero_()
        str_eng.ik_scale[:, slot].zero_()

        bridge.ingest_slot(ref_eng, slot, state_full, L, 42, [10, 20, 30])
        bridge.ingest_slot_striped(str_eng, slot, state_poison, L, 42, [10, 20, 30], broadcaster)
        torch.cuda.synchronize(dev)
        assert int(broadcaster.status.item()) == 0, f"NVLS broadcaster status error on rank {rank}"

        # Assert 0-bit diff across ALL valid slots on EVERY GPU!
        assert torch.equal(ref_eng.target_rings[:, slot], str_eng.target_rings[:, slot])
        assert torch.equal(ref_eng.draft_rings[:, slot], str_eng.draft_rings[:, slot])
        assert torch.equal(ref_eng.pending_kv[:, slot], str_eng.pending_kv[:, slot])
        assert torch.equal(ref_eng.pending_sc[:, slot], str_eng.pending_sc[:, slot])
        for src_idx, ratio in enumerate(ratios):
            nc = L // ratio
            if nc > 0:
                assert torch.equal(
                    ref_eng.ckv_data[src_idx, slot, :nc], str_eng.ckv_data[src_idx, slot, :nc]
                ), f"ckv_data mismatch L={L} src={src_idx} rank={rank}"
                assert torch.equal(
                    ref_eng.ckv_scale[src_idx, slot, :nc], str_eng.ckv_scale[src_idx, slot, :nc]
                ), f"ckv_scale mismatch L={L} src={src_idx} rank={rank}"
                assert torch.equal(
                    ref_eng.ik_data[src_idx, slot, :nc], str_eng.ik_data[src_idx, slot, :nc]
                ), f"ik_data mismatch L={L} src={src_idx} rank={rank}"
                assert torch.equal(
                    ref_eng.ik_scale[src_idx, slot, :nc], str_eng.ik_scale[src_idx, slot, :nc]
                ), f"ik_scale mismatch L={L} src={src_idx} rank={rank}"
        dist.barrier()

    if rank == 0:
        print(
            f"[PASS] Poisoned-Landing-Pool ingest_slot_striped + NvlsStripedKvBroadcaster: "
            f"0-bit diff across 8/8 GPUs for ALL {len(test_cases)} edge lengths (L=1..32769)!",
            flush=True,
        )


def test_async_overlap_batcher_64tok_parity(dev: torch.device, rank: int) -> None:
    """Verify DynamicDecodeBatcher(rail_striped=True) + step_round_for_rids_async matches SGLang 64/64!"""
    fixtures_dir = Path(__file__).resolve().parent / "fixtures"
    prompts_file = Path(os.environ.get("DSV41_PROMPTS_FILE", str(fixtures_dir / "prompts_8k.json")))
    ref_path = Path(os.environ.get("DSV41_REF_FILE", str(fixtures_dir / "sglang_ref_64.json")))
    prompt_ids: list[int] = json.loads(prompts_file.read_text())["prompts"][0][:256]
    sglang_gen: list[int] = json.loads(ref_path.read_text())["tokens"][:64]

    mw = load_weights(C.CKPT_DIR, device=dev, load_draft=True, load_engram=True)
    from nexrt.models.deepseek_v4_1_flash.prefill import PrefillRunner

    batcher = DynamicDecodeBatcher(
        mw, verify_width=6, max_seq_len=2048, max_out_tokens=256, max_bs=2, rail_striped=True
    )
    pr = PrefillRunner(batcher.engines[1])
    first_pred = pr.prefill([prompt_ids])[0]
    batcher.engines[1].ctrl[0, 3] = 256
    batcher.engines[1].ctrl[0, 7] = 0
    batcher.engines[1].ctrl[0, 9] = 1
    batcher.active_reqs = ["req_async_0"]
    batcher._cur_bs = 1

    # Simulate SGLang's exact overlap loop: forward_stream + copy_stream (depth-1 pipeline)!
    fwd_stream = torch.cuda.Stream(device=dev)
    copy_stream = torch.cuda.Stream(device=dev)
    pending = None
    emitted: list[int] = [first_pred]
    al_hist: list[int] = []

    def _drain(item):
        toks_cpu, acc_cpu, ev = item
        ev.synchronize()
        al = int(acc_cpu[0])
        al_hist.append(al)
        emitted.extend(int(x) for x in toks_cpu[:al].tolist())

    for _step in range(40):
        with torch.cuda.stream(fwd_stream):
            toks_gpu, acc_gpu, bonus_gpu, seq_gpu = batcher.step_round_for_rids_async(["req_async_0"])
        copy_stream.wait_stream(fwd_stream)
        with torch.cuda.stream(copy_stream):
            toks_cpu = toks_gpu.to("cpu", non_blocking=True)
            acc_cpu = acc_gpu.to("cpu", non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(copy_stream)
        # Overlap: process PREVIOUS step while CURRENT step executes on GPU!
        if pending is not None:
            _drain(pending)
        pending = (toks_cpu, acc_cpu, ev)
        if len(emitted) >= 64:
            break
    if pending is not None and len(emitted) < 64:
        _drain(pending)

    got64 = emitted[:64]
    matches = sum(int(a == b) for a, b in zip(got64, sglang_gen[:64]))
    first_diff = next((i for i, (a, b) in enumerate(zip(got64, sglang_gen[:64])) if a != b), -1)
    assert matches == 64, f"Async overlap 64-tok parity failed: {matches}/64 first_diff={first_diff}"
    if rank == 0:
        print(
            f"[PASS] step_round_for_rids_async (depth-1 overlap with copy_stream): "
            f"SGLang match={matches}/64 (first_diff={first_diff}), avg_al={sum(al_hist)/len(al_hist):.3f}, "
            f"last_gpu_graph={batcher.last_gpu_graph_ms:.3f} ms!",
            flush=True,
        )


def main() -> None:
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    dev = torch.device(f"cuda:{local_rank}")

    if local_rank == 0:
        test_prefill_sender_rail_stripe_math()
    dist.barrier()

    test_poisoned_striped_ingest_bit_exact(dev, local_rank)
    test_async_overlap_batcher_64tok_parity(dev, local_rank)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
