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

"""End-to-End 8xH200 Verification of Best-First Markov Tree-Verify in PD DynamicDecodeBatcher.

Verifies (with load_engram=True on 8xH200 TP8):
  1. Zero regression on Linear M=6 (64/64 exact vs SGLang ref, 0 host nodes).
  2. DynamicDecodeBatcher(tree_mode=True, tree_width=6, max_bs=4):
     - All BS=1..4 CUDA Graphs have 0 host nodes.
     - Dynamic BS=1 -> 2 -> 3 -> 4 -> 2 -> 1 transitions via 0-sync `step_round_for_rids_async`
       match SGLang ref 64/64 EXACT on every request.
  3. DynamicDecodeBatcher(tree_mode=True, tree_width=8, max_bs=4):
     - BS=1..3 capture N=8 (draft_M=5), BS=4 captures N=6 (draft_M=5); all 0 host nodes.
     - Dynamic BS=1 (N=8) -> 2 (N=8) -> 3 (N=8) -> 4 (N=6, cross-width 8->6) ->
       retire/drop -> BS=2 (N=8, cross-width 6->8) -> BS=1 (N=8) via 0-sync
       `step_round_for_rids_async` (including permuted `ordered_rids`!) with external wire
       stride M=6 matches SGLang ref 64/64 EXACT on ALL 4 requests!
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from nexrt.models.deepseek_v4_1_flash import config as C
from nexrt.models.deepseek_v4_1_flash.engine import DSparkV41Engine
from nexrt.models.deepseek_v4_1_flash.prefill import PrefillRunner
from nexrt.models.deepseek_v4_1_flash.sglang_bridge import DynamicDecodeBatcher
from nexrt.models.deepseek_v4_1_flash.tests.bench_tp8_v41 import audit_graph_nodes
from nexrt.models.deepseek_v4_1_flash.weights import load_weights


def _run_batcher_lifecycle(
    batcher: DynamicDecodeBatcher,
    saved: dict[str, torch.Tensor],
    fp: int,
    ref_toks: list[int],
    label: str,
    local_rank: int,
) -> None:
    dev = batcher.device
    for b in range(1, 5):
        gs = audit_graph_nodes(batcher.engines[b]._graph)
        assert gs.get("host", 0) == 0, f"{label} BS={b} has host nodes: {gs}"

    emitted_by_rid: dict[str, list[int]] = {}
    budgets: dict[str, int] = {}

    def _admit(rid: str, budget: int) -> None:
        old_bs = batcher.active_bs
        slot = old_bs
        new_bs = old_bs + 1
        if old_bs > 0:
            batcher._sync_bucket_state(old_bs, new_bs, old_bs)
        de = batcher.engines[new_bs]
        dst_st = de._graph_stream
        with torch.cuda.stream(dst_st):
            batcher.shared_kv["target_rings"][:, slot].copy_(saved["target_rings"], non_blocking=True)
            batcher.shared_kv["ckv_data"][:, slot, :512].copy_(saved["ckv_data"], non_blocking=True)
            batcher.shared_kv["ckv_scale"][:, slot, :512].copy_(saved["ckv_scale"], non_blocking=True)
            batcher.shared_kv["ik_data"][:, slot, :512].copy_(saved["ik_data"], non_blocking=True)
            batcher.shared_kv["ik_scale"][:, slot, :512].copy_(saved["ik_scale"], non_blocking=True)
            de.draft_rings[:, slot].copy_(saved["draft_rings"], non_blocking=True)
            de.pending_kv[:, slot].copy_(saved["pending_kv"], non_blocking=True)
            de.pending_sc[:, slot].copy_(saved["pending_sc"], non_blocking=True)
            de.engram_history[slot].copy_(saved["engram_history"], non_blocking=True)
            de.ctrl[slot].zero_()
            de.ctrl[slot, 0] = 256
            de.ctrl[slot, 1] = fp
            de.ctrl[slot, 3] = 256
            de.ctrl[slot, 7] = 0
            de.ctrl[slot, 8] = C.EOS_ID
            de.ctrl[slot, 9] = 1
            de.ctrl[slot, 10] = 512
            de.ctrl[slot, 11] = fp
            de.ctrl[slot, 12] = 256
            de.ctrl[slot, 14] = 256
            de.seq_lens[slot] = 256
            de.output_tokens[slot].zero_()
            vid = [fp] + [C.DSPARK_NOISE_ID] * (de.M - 1)
            de.verify_ids[slot * de.M : (slot + 1) * de.M].copy_(
                torch.tensor(vid, dtype=torch.int64, device=dev), non_blocking=True
            )
            if de.tree_mode:
                de.reset_tree_slot(slot, stream=dst_st)
        torch.cuda.current_stream(dev).wait_stream(dst_st)
        batcher.active_reqs.append(rid)
        batcher._gen_counts[rid] = 0
        batcher._cur_bs = new_bs
        emitted_by_rid[rid] = [fp]
        budgets[rid] = budget

    def _step_async(reverse_order: bool = False) -> None:
        rids = list(batcher.active_reqs)
        if reverse_order and len(rids) > 1:
            rids = list(reversed(rids))
        out_toks, acc_lens, bonus_gpu, new_seq_gpu = batcher.step_round_for_rids_async(rids)
        assert out_toks.numel() == len(rids) * batcher.M
        assert acc_lens.numel() == len(rids)
        torch.cuda.current_stream(dev).synchronize()
        ot_cpu = out_toks.view(len(rids), batcher.M).cpu().tolist()
        al_cpu = acc_lens.cpu().tolist()
        bn_cpu = bonus_gpu.cpu().tolist()
        for i, rid in enumerate(rids):
            al = int(al_cpu[i])
            assert 1 <= al <= batcher.M, f"{label}: invalid al={al}"
            toks_i = ot_cpu[i][:al]
            assert toks_i[-1] == int(bn_cpu[i]), f"{label}: bonus mismatch"
            emitted_by_rid[rid].extend(toks_i)
        # Drop any request that reached its budget (simulating SGLang scheduler retirement!)
        keep = {rid for rid in batcher.active_reqs if len(emitted_by_rid[rid]) < budgets[rid]}
        if len(keep) < len(batcher.active_reqs):
            batcher.sync_active_reqs(keep)

    # Lifecycle hitting BS=1 -> 2 -> 3 -> 4 (cross-width 8->6 for N=8!) -> drop -> 2 (6->8!) -> 1!
    _admit("r0", 24)
    _step_async()
    _step_async()
    _admit("r1", 40)
    _step_async(reverse_order=True)
    _admit("r2", 52)
    _step_async()
    _admit("r3", 64)
    assert batcher.active_bs == 4
    # Run 2 rounds at BS=4 (N=6), including reversed rid order!
    _step_async(reverse_order=True)
    _step_async(reverse_order=False)
    # Step until all 4 requests retire through BS=4 -> 3 -> 2 -> 1!
    for step_idx in range(60):
        if batcher.active_bs == 0:
            break
        _step_async(reverse_order=(step_idx % 2 == 1))
    assert batcher.active_bs == 0, f"{label}: active_reqs did not drain: {batcher.active_reqs}"

    for rid, bgt in budgets.items():
        got = emitted_by_rid[rid][:bgt]
        exp = ref_toks[:bgt]
        m = sum(a == b for a, b in zip(got, exp))
        first_diff = next((i for i, (a, b) in enumerate(zip(got, exp)) if a != b), -1)
        assert m == bgt, f"{label} {rid} parity failed: {m}/{bgt} (first_diff={first_diff})"

    if local_rank == 0:
        eng_ms = [batcher.engines[b].M for b in range(1, 5)]
        print(
            f"[PASS] {label}: BS=1..4 (eng_M={eng_ms}, wire_M={batcher.M}, 0-sync async overlap + "
            f"permuted rids + cross-width transitions) -> ALL 4 reqs 100% EXACT vs SGLang (up to 64/64)!",
            flush=True,
        )


def main() -> None:
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    dev = torch.device(f"cuda:{local_rank}")

    fixtures_dir = Path(__file__).resolve().parent / "fixtures"
    prompt = json.loads((fixtures_dir / "prompts_8k.json").read_text())["prompts"][0][:256]
    ref_toks = json.loads((fixtures_dir / "sglang_ref_64.json").read_text())["tokens"][:64]

    mw = load_weights(C.CKPT_DIR, device=dev, load_draft=True, load_engram=True)

    # 1. Seed canonical prefill state & confirm Linear M=6 regression parity (64/64)
    eng = DSparkV41Engine(mw, batch_size=1, verify_width=6, max_seq_len=512, max_out_tokens=256)
    eng.capture_graph()
    assert audit_graph_nodes(eng._graph).get("host", 0) == 0
    pr = PrefillRunner(eng)
    fp = pr.prefill([prompt])[0]
    saved = {
        "target_rings": eng.target_rings[:, 0].clone(),
        "draft_rings": eng.draft_rings[:, 0].clone(),
        "ckv_data": eng.ckv_data[:, 0, :512].clone(),
        "ckv_scale": eng.ckv_scale[:, 0, :512].clone(),
        "ik_data": eng.ik_data[:, 0, :512].clone(),
        "ik_scale": eng.ik_scale[:, 0, :512].clone(),
        "pending_kv": eng.pending_kv[:, 0].clone(),
        "pending_sc": eng.pending_sc[:, 0].clone(),
        "engram_history": eng.engram_history[0].clone(),
    }
    eng.ctrl[:, 3] = 63
    eng.ctrl[:, 7] = 0
    eng.ctrl[:, 9] = 1
    eng.output_tokens.zero_()
    while int(eng.ctrl[0, 4].item()) == 0:
        eng.replay_round(eng._graph_stream)
        eng._graph_stream.synchronize()
    n_gen = int(eng.ctrl[0, 2].item())
    lin_toks = ([fp] + eng.output_tokens[0, :n_gen].cpu().tolist())[:64]
    assert lin_toks == ref_toks, "Linear M=6 regression mismatch vs SGLang ref!"
    if local_rank == 0:
        print("[PASS] Linear M=6 regression: 64/64 EXACT vs SGLang ref (0 host nodes)", flush=True)
    del pr, eng
    torch.cuda.empty_cache()

    # 2. PD DynamicDecodeBatcher Tree_N6 (BS=1..4, 0-sync async overlap)
    b_t6 = DynamicDecodeBatcher(
        mw, verify_width=6, max_seq_len=512, max_out_tokens=256, max_bs=4,
        tree_mode=True, tree_width=6,
    )
    _run_batcher_lifecycle(b_t6, saved, fp, ref_toks, "PD_Batcher_Tree_N6", local_rank)
    del b_t6
    torch.cuda.empty_cache()

    # 3. PD DynamicDecodeBatcher Tree_N8 (BS=1..3 N=8, BS=4 N=6, cross-width + permuted 0-sync async overlap!)
    b_t8 = DynamicDecodeBatcher(
        mw, verify_width=6, max_seq_len=512, max_out_tokens=256, max_bs=4,
        tree_mode=True, tree_width=8,
    )
    _run_batcher_lifecycle(b_t8, saved, fp, ref_toks, "PD_Batcher_Tree_N8", local_rank)
    del b_t8

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
