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

"""One step per SGLang iteration (SglDecodeEngine.step_batch) vs bursts (burst()), bitwise.

Three requests (greedy; T = 1; T = 1 with top-p 0.9 and top-5 / token-id log-probabilities), each
prefilled through budget-1 bursts. Reference: each request decoded alone in one burst of N tokens.
Then, from the same pools, N calls of step_batch over the three requests together, the input
tokens fed back on the device (input_ids <- next_ids, as SGLang's future map does), no host wait
between calls. Checks, all bitwise:
  1. tokens, log-probabilities (and the original variant), top / token-id log-probabilities;
  2. the R3 rows written into the pinned host table at each step's KV slot == the burst's routed rows;
  3. every KV row and GDN conv / recurrent state after the N steps;
  4. the track copy: on the steps whose length is a multiple of the interval, the track slot
     equals the live slot right after the step (all GDN layers), and is not written otherwise;
  5. a filtered draw the sampler declines (front capacity 1) makes the next step_batch raise;
  6. SGLang's min_new_tokens in step mode: one step_batch step masking the request's own unmasked
     first token == one masked burst step (token, both log-probabilities; greedy, and T = 1 with
     top-p 0.9 and top / token-id log-probabilities).

  torchrun --standalone --nproc_per_node=2 -m nexrt.models.qwen3_5_35b_a3b.tests.sgl_step_test
Env: STEP_TEST_N (default 40), STEP_TEST_INTERVAL (default 16).
"""

import os
import time

import numpy as np
import torch
import torch.distributed as dist

from nexrt.models.qwen3_5_35b_a3b.sgl_engine import (
    O_TID_LP,
    O_TID_OLP,
    O_TOP_ID,
    O_TOP_LP,
    O_TOP_OLP,
    SglDecodeEngine,
)
from nexrt.models.qwen3_5_35b_a3b.tests import rig
from nexrt.models.qwen3_5_35b_a3b.tests.sgl_fixture import sglang_views
from nexrt.models.qwen3_5_35b_a3b.tests.sgl_parity import sgl_prompt

ROWS, REQS, SLOTS, STRIDE = 1 << 15, 6, 10, 4000


def main():
    rank, world, dev = rig.init()
    N = int(os.environ.get("STEP_TEST_N", "40"))
    interval = int(os.environ.get("STEP_TEST_INTERVAL", "16"))
    gen = torch.Generator().manual_seed(4321)
    t0 = time.time()
    eng = rig.greedy_engine(rank, world, dev)
    model, conv, temporal = sglang_views(eng, rank, dev, gen, ROWS, REQS, SLOTS, STRIDE)
    sg = SglDecodeEngine(model, rank, world, dev)
    sg.capture()
    tok = rig.tokenizer()
    from nexrt.models.qwen3_5_35b_a3b.real_prompts import build_real_prompt

    fails = []

    def check(name, ok):
        if rank == 0:
            print(f"[step] {name}: {'ok' if ok else 'FAIL'}", flush=True)
        if not ok:
            fails.append(name)

    tids = [11, 220, 1000, 248000]
    cfgs = [
        dict(req=1, slot=2, track_slot=7, n=600, temperature=0.0, seed=0),
        dict(req=3, slot=4, track_slot=8, n=737, temperature=1.0, seed=777),
        dict(
            req=5,
            slot=6,
            track_slot=9,
            n=901,
            temperature=1.0,
            seed=99,
            top_p=0.9,
            top_n=5,
            token_ids=tids,
        ),
    ]
    firsts = []
    for c in cfgs:
        ids = [int(t) for t in build_real_prompt(c["n"], tok)]
        firsts.append(sgl_prompt(sg, ids, c["req"], c["slot"]))
    torch.cuda.synchronize()
    if rank == 0:
        print(f"[step] engines + prompts in {time.time() - t0:.0f} s", flush=True)

    kv = [(ly.k_buffer, ly.v_buffer) for _, ly in sorted(model.layers.items()) if not ly.linear]
    snap = [t.clone() for pair in kv for t in pair] + [conv.clone(), temporal.clone()]

    def restore():
        for dst, src in zip([t for pair in kv for t in pair] + [conv, temporal], snap):
            dst.copy_(src)

    # Reference: each request alone, one burst of N tokens.
    ref = []
    for c, first in zip(cfgs, firsts):
        toks, lps = sg.burst(
            token=first,
            pos=c["n"],
            req=c["req"],
            mamba_slot=c["slot"],
            budget=N,
            temperature=c["temperature"],
            seed=c["seed"],
            top_p=c.get("top_p", 1.0),
            top_n=c.get("top_n", 0),
            token_ids=c.get("token_ids", ()),
        )
        ref.append(
            dict(
                tokens=toks,
                lps=lps,
                olps=list(sg.orig_logprobs),
                routed=sg.routed[:N].clone(),
                tops=sg.top_logprobs,
                tid=sg.token_ids_logprobs,
            )
        )
    torch.cuda.synchronize()
    ref_pools = [t.clone() for pair in kv for t in pair] + [conv.clone(), temporal.clone()]
    restore()

    # Step mode: N step_batch calls over the three requests.
    n = len(cfgs)
    mamba_map = torch.zeros(REQS, dtype=torch.int32, device=dev)
    for c in cfgs:
        mamba_map[c["req"]] = c["slot"]
    track_idx = torch.tensor([c["track_slot"] for c in cfgs], dtype=torch.int64, device=dev)
    for c in cfgs:  # mark the track slots: a slot never tracked must keep this
        conv[:, c["track_slot"]].fill_(1.0)
        temporal[:, c["track_slot"]].fill_(-1.0)
    r3_host = torch.zeros(ROWS, 40, 8, dtype=torch.int32).pin_memory()
    input_ids = torch.tensor(firsts, dtype=torch.int64, device=dev)
    got_ids, got_lp, got_olp, got_ext = [], [], [], []
    track_ok, untracked_ok, tracked = True, True, 0
    for s in range(N):
        reqs, locs = [], []
        for c in cfgs:
            pos = c["n"] + s
            track = (pos + 1) % interval == 0
            reqs.append(
                dict(
                    pos=pos,
                    req=c["req"],
                    temperature=c["temperature"],
                    seed=c["seed"],
                    top_p=c.get("top_p", 1.0),
                    top_n=c.get("top_n", 0),
                    token_ids=c.get("token_ids", ()),
                    track=track,
                )
            )
            locs.append(int(model.req_to_token[c["req"], pos]))
        out_cache_loc = torch.tensor(locs, dtype=torch.int64, device=dev)
        next_ids = torch.empty(n, dtype=torch.int64, device=dev)
        lp = torch.empty(n, dtype=torch.float32, device=dev)
        olp = torch.empty(n, dtype=torch.float32, device=dev)
        common = dict(
            input_ids=input_ids,
            mamba_map=mamba_map,
            out_cache_loc=out_cache_loc,
            r3_host=r3_host,
            track_idx=track_idx,
        )
        sg.step_batch(reqs, next_ids=next_ids, logprobs=lp, **common)
        # the original variant of the same step, read from the saved result words
        olp.copy_(sg.res[:n, 2].view(torch.float32))
        got_ext.append(sg.out_ext[:n].clone())
        input_ids = next_ids  # the future map: the next step reads this step's samples
        got_ids.append(next_ids)
        got_lp.append(lp)
        got_olp.append(olp)
        if any(r["track"] for r in reqs):
            torch.cuda.synchronize()
            for c, r in zip(cfgs, reqs):
                live = (conv[:, c["slot"]], temporal[:, c["slot"]])
                trk = (conv[:, c["track_slot"]], temporal[:, c["track_slot"]])
                if r["track"]:
                    tracked += 1
                    track_ok &= torch.equal(live[0], trk[0]) and torch.equal(live[1], trk[1])
                elif tracked == 0:
                    untracked_ok &= bool((trk[0] == 1.0).all()) and bool((trk[1] == -1.0).all())
    torch.cuda.synchronize()
    ids_m = torch.stack(got_ids).cpu().numpy()  # [N, n]
    lp_m = torch.stack(got_lp).cpu().numpy()
    olp_m = torch.stack(got_olp).cpu().numpy()
    for i, (c, rf) in enumerate(zip(cfgs, ref)):
        check(f"request {i}: {N} tokens == burst", ids_m[:, i].tolist() == rf["tokens"])
        check(
            f"request {i}: log-probabilities bitwise",
            np.array_equal(lp_m[:, i], np.array(rf["lps"], dtype=np.float32)),
        )
        check(
            f"request {i}: original log-probabilities bitwise",
            np.array_equal(olp_m[:, i], np.array(rf["olps"], dtype=np.float32)),
        )
        locs = model.req_to_token[c["req"], c["n"] : c["n"] + N].long().cpu()
        check(
            f"request {i}: R3 host rows at the KV slots == burst routed rows",
            torch.equal(r3_host[locs], rf["routed"].cpu()),
        )
        top_n, nq = c.get("top_n", 0), len(c.get("token_ids", ()))
        if top_n or nq:
            e = torch.stack([x[i] for x in got_ext]).cpu().numpy()
            ok = True
            for s in range(N):
                tops = list(
                    zip(
                        e[s, O_TOP_ID : O_TOP_ID + top_n].tolist(),
                        e[s, O_TOP_LP : O_TOP_LP + top_n].view(np.float32).tolist(),
                        e[s, O_TOP_OLP : O_TOP_OLP + top_n].view(np.float32).tolist(),
                    )
                )
                tidl = list(
                    zip(
                        e[s, O_TID_LP : O_TID_LP + nq].view(np.float32).tolist(),
                        e[s, O_TID_OLP : O_TID_OLP + nq].view(np.float32).tolist(),
                    )
                )
                ok &= tops == rf["tops"][s] and tidl == rf["tid"][s]
            check(f"request {i}: top-{top_n} / {nq} token-id log-probabilities == burst", ok)
    pools = [t for pair in kv for t in pair] + [conv, temporal]
    # the track slots were marked in step mode only: compare the live state, not the track slots
    live_slots = [c["slot"] for c in cfgs]
    same = all(torch.equal(a, b) for a, b in zip(pools[:-2], ref_pools[:-2]))
    same &= torch.equal(conv[:, live_slots], ref_pools[-2][:, live_slots])
    same &= torch.equal(temporal[:, live_slots], ref_pools[-1][:, live_slots])
    check("KV rows + GDN live states after the steps == bursts (bitwise)", same)
    check(f"track copies ({tracked} of them) == live slot after the step", track_ok and tracked > 0)
    check("track slots untouched before the first track step", untracked_ok)
    check("no error reported", int(sg.err_host[0]) == 0)

    # 6. min_new_tokens in step mode vs the masked burst step (each masks its unmasked first token).
    mn_ok, mn_desc = True, []
    for i in (0, 2):
        c, a = cfgs[i], ref[i]["tokens"][0]
        samp = dict(
            temperature=c["temperature"],
            seed=c["seed"],
            top_p=c.get("top_p", 1.0),
            top_n=c.get("top_n", 0),
            token_ids=c.get("token_ids", ()),
        )
        restore()
        toks, lps = sg.burst(
            token=firsts[i],
            pos=c["n"],
            req=c["req"],
            mamba_slot=c["slot"],
            budget=1,
            stop_ids=[a],
            min_new=1,
            min_new_ids=[a],
            **samp,
        )
        want = (toks[0], lps[0], sg.orig_logprobs[0])
        restore()
        one = torch.empty(1, dtype=torch.int64, device=dev)
        lp1 = torch.empty(1, dtype=torch.float32, device=dev)
        sg.step_batch(
            [dict(pos=c["n"], req=c["req"], track=False, min_new=1, min_new_ids=[a], **samp)],
            input_ids=torch.tensor([firsts[i]], dtype=torch.int64, device=dev),
            mamba_map=mamba_map,
            next_ids=one,
            logprobs=lp1,
        )
        olp1 = sg.res[0, 2].view(torch.float32).clone()
        torch.cuda.synchronize()
        got = (int(one[0]), float(lp1[0]), float(olp1))
        mn_ok &= got[0] == want[0] != a and got[1] == want[1] and got[2] == want[2]
        mn_desc.append(f"{a} -> {got[0]}")
    check(f"min_new_tokens step == masked burst step, bitwise ({', '.join(mn_desc)})", mn_ok)

    # 5. a declined filtered draw surfaces as an error at the next call.
    c = cfgs[1]
    pos = c["n"] + N
    bad = [dict(pos=pos, req=c["req"], temperature=1.0, seed=5, top_p=0.999, front_cap=1)]
    one = torch.empty(1, dtype=torch.int64, device=dev)
    sg.step_batch(bad, input_ids=input_ids[1:2], mamba_map=mamba_map, next_ids=one)
    torch.cuda.synchronize()
    raised = False
    try:
        sg.step_batch(bad, input_ids=input_ids[1:2], mamba_map=mamba_map, next_ids=one)
    except RuntimeError as e:
        raised = "error bits" in str(e)
    check("a declined draw raises at the next step_batch", raised and int(sg.err_host[0]) & 2 != 0)
    sg.err_host.zero_()

    dist.barrier()
    if rank == 0:
        print(f"[step] {'PASS' if not fails else 'FAIL: ' + ', '.join(fails)}", flush=True)
    rig.finish()
    if fails:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
