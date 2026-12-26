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

"""End-to-End 8xH200 Verification of DynamicDecodeBatcher (Shared KV Pool + BS=1..4 Switching)
and Wave V41-8 Full-Round 64/64 Parity vs SGLang Ref."""

from __future__ import annotations

import json
import os
import statistics
from pathlib import Path

import torch
import torch.distributed as dist

from nexrt.models.deepseek_v4_1_flash import config as C
from nexrt.models.deepseek_v4_1_flash.engine import DSparkV41Engine
from nexrt.models.deepseek_v4_1_flash.prefill import PrefillRunner
from nexrt.models.deepseek_v4_1_flash.sglang_bridge import DynamicDecodeBatcher, KvBridgeV41
from nexrt.models.deepseek_v4_1_flash.tests.bench_tp8_v41 import audit_graph_nodes
from nexrt.models.deepseek_v4_1_flash.weights import load_weights


def main():
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    dev = torch.device(f"cuda:{local_rank}")

    fixtures_dir = Path(__file__).resolve().parent / "fixtures"
    prompts_file = Path(os.environ.get("DSV41_PROMPTS_FILE", str(fixtures_dir / "prompts_8k.json")))
    ref_file = Path(os.environ.get("DSV41_REF_FILE", str(fixtures_dir / "sglang_ref_64.json")))
    prompt = json.loads(prompts_file.read_text())["prompts"][0][:256]
    ref_toks = json.loads(ref_file.read_text())["tokens"][:64]

    mw = load_weights(C.CKPT_DIR, device=dev, load_draft=True, load_engram=True)

    # 1. Verify Wave V41-8A (Overlapped Draft KV Commit) 64/64 EXACT match vs SGLang ref + 0 host nodes!
    eng = DSparkV41Engine(
        mw, batch_size=1, verify_width=6, max_seq_len=512, max_out_tokens=256,
        enable_overlap_draft_kv=True,
    )
    eng.capture_graph()
    gstats = audit_graph_nodes(eng._graph)
    assert gstats.get("host", 0) == 0, f"Expected 0 host nodes, got {gstats}"
    pr = PrefillRunner(eng)
    first_pred = pr.prefill([prompt])[0]
    eng.ctrl[:, 3] = 63
    eng.ctrl[:, 7] = 0
    eng.ctrl[:, 9] = 1
    eng.output_tokens.zero_()
    als = []
    st = eng._graph_stream
    while int(eng.ctrl[0, 4].item()) == 0:
        with torch.cuda.stream(st):
            eng.replay_round(st)
        st.synchronize()
        assert int(eng.status.item()) == 0
        als.append(int(eng.ctrl[0, 5].item()))
    n_gen = int(eng.ctrl[0, 2].item())
    toks_wave8 = ([first_pred] + eng.output_tokens[0, :n_gen].cpu().tolist())[:64]
    n_match = sum(a == b for a, b in zip(toks_wave8, ref_toks))
    first_diff = next((i for i, (a, b) in enumerate(zip(toks_wave8, ref_toks)) if a != b), -1)
    if local_rank == 0:
        steady_al = sum(als[1:]) / max(1, len(als[1:]))
        print(
            f"[PASS] Wave V41-8A Overlapped Draft KV Commit: SGLang match={n_match}/64 (first_diff={first_diff}), "
            f"steady_al={steady_al:.3f}, graph_nodes={gstats}",
            flush=True,
        )
    assert n_match == 64, f"Wave V41-8A parity regression: {n_match}/64 first_diff={first_diff}"

    # 2. Verify DynamicDecodeBatcher (BS=1,2,3,4 pre-captured graphs sharing ONE KV pool!)
    #    Re-seed slot 0 & slot 1 with identical prefilled state, run dynamic BS=1 -> BS=2 -> retire slot 0 -> BS=1!
    del pr
    # Save exact prefilled state for prompt (re-run clean prefill into `eng`)
    pr2 = PrefillRunner(eng)
    fp = pr2.prefill([prompt])[0]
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
    del pr2, eng
    torch.cuda.empty_cache()
    dist.barrier()

    batcher = DynamicDecodeBatcher(mw, verify_width=6, max_seq_len=512, max_out_tokens=256, max_bs=4)
    for b in range(1, 5):
        gs = audit_graph_nodes(batcher.engines[b]._graph)
        assert gs.get("host", 0) == 0, f"DynamicDecodeBatcher BS={b} has host nodes: {gs}"

    def _seed_batcher_slot(req_id: str, budget: int):
        old_bs = batcher.active_bs
        slot = old_bs
        new_bs = old_bs + 1
        if old_bs > 0:
            batcher._sync_bucket_state(old_bs, new_bs, old_bs)
        de = batcher.engines[new_bs]
        batcher.shared_kv["target_rings"][:, slot].copy_(saved["target_rings"])
        batcher.shared_kv["ckv_data"][:, slot, :512].copy_(saved["ckv_data"])
        batcher.shared_kv["ckv_scale"][:, slot, :512].copy_(saved["ckv_scale"])
        batcher.shared_kv["ik_data"][:, slot, :512].copy_(saved["ik_data"])
        batcher.shared_kv["ik_scale"][:, slot, :512].copy_(saved["ik_scale"])
        de.draft_rings[:, slot].copy_(saved["draft_rings"])
        de.pending_kv[:, slot].copy_(saved["pending_kv"])
        de.pending_sc[:, slot].copy_(saved["pending_sc"])
        de.engram_history[slot].copy_(saved["engram_history"])
        de.ctrl[slot].zero_()
        de.ctrl[slot, 0] = 256
        de.ctrl[slot, 1] = fp
        de.ctrl[slot, 3] = budget
        de.ctrl[slot, 7] = 0
        de.ctrl[slot, 8] = C.EOS_ID
        de.ctrl[slot, 9] = 1
        de.ctrl[slot, 10] = 512
        de.ctrl[slot, 11] = fp
        de.ctrl[slot, 12] = 256
        de.ctrl[slot, 14] = 256
        de.seq_lens[slot] = 256
        de.output_tokens[slot].zero_()
        vid = [fp] + [C.DSPARK_NOISE_ID] * 5
        de.verify_ids[slot * 6 : (slot + 1) * 6].copy_(torch.tensor(vid, dtype=torch.int64, device=dev))
        batcher.active_reqs.append(req_id)

    # Dynamic lifecycle: admit req0 (budget=15) -> step 2 rounds (BS=1) -> admit req1 (budget=31) ->
    # step until req0 retires (BS=2 -> BS=1 compaction!) -> finish req1 at BS=1!
    _seed_batcher_slot("req0", 15)
    assert batcher.active_bs == 1
    batcher.step_round()
    batcher.step_round()
    _seed_batcher_slot("req1", 31)
    assert batcher.active_bs == 2
    finished_all = {}
    for _ in range(40):
        batcher.step_round()
        fin = batcher.retire_finished()
        finished_all.update(fin)
        if batcher.active_bs == 0:
            break
    assert "req0" in finished_all and "req1" in finished_all
    out0 = ([fp] + finished_all["req0"])[:16]
    out1 = ([fp] + finished_all["req1"])[:32]
    m0 = sum(a == b for a, b in zip(out0, ref_toks[:16]))
    m1 = sum(a == b for a, b in zip(out1, ref_toks[:32]))
    if local_rank == 0:
        print(
            f"[PASS] DynamicDecodeBatcher (BS=1->BS=2->retire+compact->BS=1): "
            f"req0={m0}/16 exact vs SGLang, req1={m1}/32 exact vs SGLang! (all 4 graphs 0 host nodes!)",
            flush=True,
        )
    assert m0 == 16 and m1 == 32, f"DynamicDecodeBatcher parity error: req0={m0}/16 req1={m1}/32"

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
