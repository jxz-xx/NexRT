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

"""The bs=2 step graph (sgl_b2.py) vs the 1-row step graph, real weights, TP=2.

Two requests (real-document prompts of different lengths, prefilled through budget-1 bursts).
Reference: each request alone, N steps of step_batch with one request (the 1-row graph),
free-running. Then, from the same pools, N bs=2 steps of both requests TEACHER-FORCED (each step's
input tokens are the reference's), so every step compares the same computation:
  1. sampled tokens == the reference's (greedy and seeded T = 1; a mismatch can only be a near-tie:
     the four-row tensor-core projections and the packed attention round differently from the
     1-row kernels), and |log-probability difference| (mean / max);
  2. R3: the routed-expert sets written into the pinned host table at each step's KV slot vs the
     reference's (same set, per step and layer);
  3. the KV rows and GDN live states after the N steps vs the reference's: relative norm error per
     attention layer (the rounding differences compound through the layers; the worst element is
     printed too);
  4. the track copy: on steps whose length is a multiple of the interval, the track slot equals the
     live slot right after the step;
  5. no error word.
Then free-running bs=2 from the same start (first divergence from the reference, informational), and
a batch of two with one top-p request goes through the 1-row graph per request (bitwise the serial
result). Last, pair bursts (SglB2Engine.burst_pair): 24 steps of both requests == 24 bs=2 step_batch
steps (tokens, log-probabilities, KV rows, GDN states; bitwise; greedy and T = 1), a stop token of one
request, a host stop, unequal budgets and an early yield end the burst as burst() does.

Then min_new_tokens on real logits: a 1-row burst masking the greedy argmax takes the runner-up (top
list without the argmax, log-probability gaps kept); a pair burst masking row 0's argmax leaves row 1's tokens as they were.

  torchrun --standalone --nproc_per_node=2 -m nexrt.models.qwen3_5_35b_a3b.tests.sgl_b2_test
Env: B2_TEST_N (default 48), B2_TEST_INTERVAL (default 16), B2_TEST_LENS (default 600,1700).
"""

import os
import time

import numpy as np
import torch
import torch.distributed as dist

from nexrt.models.qwen3_5_35b_a3b.sgl_engine import SglDecodeEngine
from nexrt.models.qwen3_5_35b_a3b.tests import rig
from nexrt.models.qwen3_5_35b_a3b.tests.sgl_fixture import sglang_views
from nexrt.models.qwen3_5_35b_a3b.tests.sgl_parity import sgl_prompt

ROWS, REQS, SLOTS, STRIDE = 1 << 15, 6, 10, 4000


def main():
    rank, world, dev = rig.init()
    N = int(os.environ.get("B2_TEST_N", "48"))
    interval = int(os.environ.get("B2_TEST_INTERVAL", "16"))
    lens = [int(x) for x in os.environ.get("B2_TEST_LENS", "600,1700").split(",")]
    gen = torch.Generator().manual_seed(4321)
    t0 = time.time()
    eng = rig.greedy_engine(rank, world, dev)
    model, conv, temporal = sglang_views(eng, rank, dev, gen, ROWS, REQS, SLOTS, STRIDE)
    sg = SglDecodeEngine(model, rank, world, dev, bs2=True)
    sg.capture()
    tok = rig.tokenizer()
    from nexrt.models.qwen3_5_35b_a3b.real_prompts import build_real_prompt

    fails = []

    def check(name, ok, detail=""):
        if rank == 0:
            print(f"[b2] {name}: {'ok' if ok else 'FAIL'} {detail}", flush=True)
        if not ok:
            fails.append(name)

    cfgs = [
        dict(req=1, slot=2, track_slot=7, n=lens[0]),
        dict(req=3, slot=4, track_slot=8, n=lens[1]),
    ]
    firsts = []
    for c in cfgs:
        ids = [int(t) for t in build_real_prompt(c["n"], tok)]
        firsts.append(sgl_prompt(sg, ids, c["req"], c["slot"]))
    torch.cuda.synchronize()
    if rank == 0:
        print(f"[b2] engines + prompts in {time.time() - t0:.0f} s", flush=True)

    kv = [(ly.k_buffer, ly.v_buffer) for _, ly in sorted(model.layers.items()) if not ly.linear]
    pools = [t for pair in kv for t in pair] + [conv, temporal]
    snap = [t.clone() for t in pools]

    def restore():
        for dst, src in zip(pools, snap):
            dst.copy_(src)

    mamba_map = torch.zeros(REQS, dtype=torch.int32, device=dev)
    for c in cfgs:
        mamba_map[c["req"]] = c["slot"]
    track_idx = torch.tensor([c["track_slot"] for c in cfgs], dtype=torch.int64, device=dev)

    def reqs_at(s, sampling):
        out = []
        for c, smp in zip(cfgs, sampling):
            pos = c["n"] + s
            out.append(dict(pos=pos, req=c["req"], track=(pos + 1) % interval == 0, **smp))
        return out

    def locs_at(s, which):
        return torch.tensor(
            [int(model.req_to_token[cfgs[i]["req"], cfgs[i]["n"] + s]) for i in which],
            dtype=torch.int64,
            device=dev,
        )

    def kv_rows(i, rows_from, rows_to):
        idx = model.req_to_token[cfgs[i]["req"], rows_from:rows_to].long()
        return [t[idx].float() for pair in kv for t in pair]

    def rel(a, b):
        return ((a - b).abs().max() / b.abs().max().clamp_min(1e-30)).item()

    def frob(a, b):
        return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()

    for label, sampling in (
        ("greedy", [dict(temperature=0.0, seed=0), dict(temperature=0.0, seed=0)]),
        ("T=1", [dict(temperature=1.0, seed=777), dict(temperature=1.0, seed=99)]),
    ):
        # --- reference: each request alone through the 1-row graph, free-running ---
        restore()
        r3_ref = torch.zeros(ROWS, 40, 8, dtype=torch.int32).pin_memory()
        ref_tok, ref_lp = [[], []], [[], []]
        for i in range(2):
            ids = torch.tensor([firsts[i]], dtype=torch.int64, device=dev)
            for s in range(N):
                r = reqs_at(s, sampling)[i]
                nxt = torch.empty(1, dtype=torch.int64, device=dev)
                lp = torch.empty(1, dtype=torch.float32, device=dev)
                sg.step_batch(
                    [dict(r, track=False)],
                    input_ids=ids,
                    mamba_map=mamba_map,
                    next_ids=nxt,
                    logprobs=lp,
                    out_cache_loc=locs_at(s, [i]),
                    r3_host=r3_ref,
                )
                ref_tok[i].append(nxt)
                ref_lp[i].append(lp)
                ids = nxt
        torch.cuda.synchronize()
        ref_tok = [torch.cat(t).cpu().tolist() for t in ref_tok]
        ref_lp = [torch.cat(t).cpu().numpy() for t in ref_lp]
        ref_kv = [kv_rows(i, cfgs[i]["n"], cfgs[i]["n"] + N) for i in range(2)]
        ref_state = [
            (conv[:, c["slot"]].float().clone(), temporal[:, c["slot"]].clone()) for c in cfgs
        ]

        # --- bs=2, teacher-forced ---
        restore()
        for c in cfgs:  # mark the track slots
            conv[:, c["track_slot"]].fill_(1.0)
            temporal[:, c["track_slot"]].fill_(-1.0)
        r3_b2 = torch.zeros(ROWS, 40, 8, dtype=torch.int32).pin_memory()
        got_tok, got_lp = [], []
        track_ok, tracked = True, 0
        for s in range(N):
            prev = [firsts[i] if s == 0 else ref_tok[i][s - 1] for i in range(2)]
            ids = torch.tensor(prev, dtype=torch.int64, device=dev)
            reqs = reqs_at(s, sampling)
            nxt = torch.empty(2, dtype=torch.int64, device=dev)
            lp = torch.empty(2, dtype=torch.float32, device=dev)
            sg.step_batch(
                reqs,
                input_ids=ids,
                mamba_map=mamba_map,
                next_ids=nxt,
                logprobs=lp,
                out_cache_loc=locs_at(s, [0, 1]),
                r3_host=r3_b2,
                track_idx=track_idx,
            )
            got_tok.append(nxt)
            got_lp.append(lp)
            if any(r["track"] for r in reqs):
                torch.cuda.synchronize()
                for c, r in zip(cfgs, reqs):
                    if r["track"]:
                        tracked += 1
                        track_ok &= torch.equal(conv[:, c["slot"]], conv[:, c["track_slot"]])
                        track_ok &= torch.equal(
                            temporal[:, c["slot"]], temporal[:, c["track_slot"]]
                        )
        torch.cuda.synchronize()
        got_tok = torch.stack(got_tok).cpu().numpy()  # [N, 2]
        got_lp = torch.stack(got_lp).cpu().numpy()
        for i, c in enumerate(cfgs):
            same = got_tok[:, i] == np.array(ref_tok[i])
            agree = int(np.sum(same))
            dlp = np.abs(got_lp[:, i] - ref_lp[i])[same]  # the same token's log-probability
            check(
                f"{label} request {i} (prompt {c['n']}): teacher-forced tokens == 1-row",
                agree >= N - 2 and dlp.mean() < 0.02,
                f"{agree}/{N}; |d logprob| mean {dlp.mean():.4f} max {dlp.max():.4f}",
            )
            locs = model.req_to_token[c["req"], c["n"] : c["n"] + N].long().cpu()
            a, b = r3_b2[locs].sort(-1).values, r3_ref[locs].sort(-1).values
            same = (a == b).all(-1).float().mean().item()
            check(
                f"{label} request {i}: R3 same expert set vs 1-row",
                same > 0.6,
                f"{100 * same:.1f}% of (step, layer)",
            )
            kv_b2 = kv_rows(i, c["n"], c["n"] + N)
            fro_kv = [frob(x, y) for x, y in zip(kv_b2, ref_kv[i])]  # K, V per attention layer
            max_kv = [rel(x, y) for x, y in zip(kv_b2, ref_kv[i])]
            f_conv = frob(conv[:, c["slot"]].float(), ref_state[i][0])
            f_tmp = frob(temporal[:, c["slot"]], ref_state[i][1])
            # Gate: the first attention layer (layer 3, after three GDN layers) within a few bf16
            # rounding steps, the rest drifting smoothly (the rounding differences compound through
            # the layers and the recurrent state; a broken kernel shows as a jump, not a slope).
            check(
                f"{label} request {i}: KV rows + GDN states vs 1-row (relative norm error)",
                max(fro_kv[:2]) < 1.5e-2 and max(fro_kv) < 8e-2 and max(f_conv, f_tmp) < 5e-2,
                f"KV per layer {' '.join(f'{e:.1e}' for e in fro_kv[::2])} (K) "
                f"{' '.join(f'{e:.1e}' for e in fro_kv[1::2])} (V); conv {f_conv:.1e} recurrent "
                f"{f_tmp:.1e}; max-element KV first layer {max(max_kv[:2]):.1e} all {max(max_kv):.1e}",
            )
        check(f"{label}: track copies ({tracked}) == live slot", track_ok and tracked > 0)
        check(f"{label}: no error word", int(sg.err_host[0]) == 0)

        # --- bs=2 free-running (informational) ---
        restore()
        ids = torch.tensor(firsts, dtype=torch.int64, device=dev)
        free = []
        for s in range(N):
            nxt = torch.empty(2, dtype=torch.int64, device=dev)
            sg.step_batch(
                reqs_at(s, sampling),
                input_ids=ids,
                mamba_map=mamba_map,
                next_ids=nxt,
                track_idx=track_idx,
            )
            free.append(nxt)
            ids = nxt
        free = torch.stack(free).cpu().numpy()
        for i in range(2):
            diff = np.nonzero(free[:, i] != np.array(ref_tok[i]))[0]
            first = int(diff[0]) if len(diff) else N
            if rank == 0:
                print(
                    f"[b2] {label} request {i}: free-running bs=2 == 1-row for the first {first}/{N} "
                    "tokens",
                    flush=True,
                )

    # --- a batch of two with a top-p request runs the 1-row graph per request ---
    restore()
    smp = [dict(temperature=1.0, seed=5), dict(temperature=1.0, seed=6, top_p=0.9)]
    ids = torch.tensor(firsts, dtype=torch.int64, device=dev)
    pair = torch.empty(2, dtype=torch.int64, device=dev)
    rec_before = sg.b2.rec.clone()
    sg.step_batch(reqs_at(0, smp), input_ids=ids, mamba_map=mamba_map, next_ids=pair)
    torch.cuda.synchronize()
    untouched = torch.equal(sg.b2.rec, rec_before)
    restore()
    serial = []
    for i in range(2):
        one = torch.empty(1, dtype=torch.int64, device=dev)
        sg.step_batch(
            [reqs_at(0, smp)[i]], input_ids=ids[i : i + 1], mamba_map=mamba_map, next_ids=one
        )
        serial.append(one)
    torch.cuda.synchronize()
    check(
        "a top-p batch of two runs the 1-row graph (bitwise the serial steps)",
        untouched and torch.equal(pair, torch.cat(serial)),
    )

    # --- pair bursts (burst_pair): the same graph as a device-driven burst of both requests ---
    b2 = sg.b2
    M = min(N, 24)
    seeds = (777, 99)

    def pair_rows(budgets, temps, stops=((), ())):
        return [
            dict(
                token=firsts[i],
                pos=cfgs[i]["n"],
                req=cfgs[i]["req"],
                mamba_slot=cfgs[i]["slot"],
                budget=budgets[i],
                temperature=temps[i],
                seed=seeds[i],
                stop_ids=list(stops[i]),
            )
            for i in range(2)
        ]

    greedy_ref = None
    for label, temps in (("greedy", (0.0, 0.0)), ("T=1", (1.0, 1.0))):
        sampling = [dict(temperature=t, seed=sd) for t, sd in zip(temps, seeds)]
        restore()
        ids = torch.tensor(firsts, dtype=torch.int64, device=dev)
        ref_t, ref_l = [], []
        for st in range(M):
            nxt = torch.empty(2, dtype=torch.int64, device=dev)
            lp = torch.empty(2, dtype=torch.float32, device=dev)
            sg.step_batch(
                [dict(r, track=False) for r in reqs_at(st, sampling)],
                input_ids=ids,
                mamba_map=mamba_map,
                next_ids=nxt,
                logprobs=lp,
            )
            ref_t.append(nxt)
            ref_l.append(lp)
            ids = nxt
        torch.cuda.synchronize()
        ref_t = torch.stack(ref_t).cpu().numpy()  # [M, 2]
        ref_l = torch.stack(ref_l).cpu().numpy()
        ref_kv = [kv_rows(i, cfgs[i]["n"], cfgs[i]["n"] + M) for i in range(2)]
        ref_st = [(conv[:, c["slot"]].clone(), temporal[:, c["slot"]].clone()) for c in cfgs]
        if label == "greedy":
            greedy_ref = (ref_t, ref_kv)
        restore()
        toks, lps = b2.burst_pair(pair_rows((M, M), temps))
        torch.cuda.synchronize()
        same_t = all(toks[i] == ref_t[:, i].tolist() for i in range(2))
        same_l = all(
            np.array_equal(np.array(lps[i], dtype=np.float32), ref_l[:, i]) for i in range(2)
        )
        got_kv = [kv_rows(i, cfgs[i]["n"], cfgs[i]["n"] + M) for i in range(2)]
        same_kv = all(torch.equal(x, y) for i in range(2) for x, y in zip(got_kv[i], ref_kv[i]))
        same_st = all(
            torch.equal(conv[:, c["slot"]], ref_st[i][0])
            and torch.equal(temporal[:, c["slot"]], ref_st[i][1])
            for i, c in enumerate(cfgs)
        )
        rows_ok = b2.consumed == [M, M]
        check(
            f"pair burst {label}: {M} steps == bs=2 step_batch (tokens, logprobs, KV rows, GDN states; bitwise)",
            same_t and same_l and same_kv and same_st and rows_ok and int(sg.err_host[0]) == 0,
            f"tokens {same_t} logprobs {same_l} KV {same_kv} states {same_st} consumed {b2.consumed}",
        )

    ref_t, ref_kv = greedy_ref

    def first_at(i, k):
        """Request i's k-th greedy token (0-based) and the step of its first occurrence."""
        tok = int(ref_t[k, i])
        return tok, int(np.nonzero(ref_t[:, i] == tok)[0][0])

    # a stop token of request 1: it ends there; request 0 gets the queued step's token
    tok, k = first_at(1, 5)
    restore()
    toks, _ = b2.burst_pair(pair_rows((M, M), (0.0, 0.0), stops=((), (tok,))))
    torch.cuda.synchronize()
    ok = toks[1] == ref_t[: k + 1, 1].tolist() and toks[0] == ref_t[: len(toks[0]), 0].tolist()
    ok &= b2.consumed == [len(toks[0]), k + 1] and len(toks[0]) in (k + 1, k + 2)
    got_kv = [kv_rows(i, cfgs[i]["n"], cfgs[i]["n"] + b2.consumed[i]) for i in range(2)]
    ok &= all(
        torch.equal(x, y[: b2.consumed[i]]) for i in range(2) for x, y in zip(got_kv[i], ref_kv[i])
    )
    check(
        "pair burst: a stop token ends it (the other request's queued token delivered; KV rows exact)",
        ok,
        f"stop at step {k + 1}: tokens {[len(t) for t in toks]}, consumed {b2.consumed}",
    )

    # a host stop of request 0 after its 3rd token: that token is consumed too
    seen = []

    def stop_third(token, logprob):
        seen.append(token)
        return len(seen) == 3

    restore()
    toks, _ = b2.burst_pair(pair_rows((M, M), (0.0, 0.0)), on_token=(stop_third, None))
    torch.cuda.synchronize()
    ok = toks[0] == ref_t[:3, 0].tolist() and toks[1] == ref_t[: len(toks[1]), 1].tolist()
    ok &= b2.consumed[0] == 4 and b2.consumed[1] == len(toks[1]) and len(toks[1]) in (3, 4)
    check(
        "pair burst: a host stop consumes its token (decode convention + 1)",
        ok,
        f"tokens {[len(t) for t in toks]}, consumed {b2.consumed}",
    )

    # unequal budgets: the smaller one ends the burst
    restore()
    toks, _ = b2.burst_pair(pair_rows((3, M), (0.0, 0.0)))
    torch.cuda.synchronize()
    check(
        "pair burst: budgets (3, M) end it after 3 steps",
        toks == [ref_t[:3, 0].tolist(), ref_t[:3, 1].tolist()] and b2.consumed == [3, 3],
        f"tokens {[len(t) for t in toks]}, consumed {b2.consumed}",
    )

    # should_yield after the 2nd step: the queued step still delivers
    restore()
    toks, _ = b2.burst_pair(pair_rows((M, M), (0.0, 0.0)), should_yield=lambda k: k == 2)
    torch.cuda.synchronize()
    check(
        "pair burst: a yield after step 2 ends it after the queued step",
        toks == [ref_t[:3, 0].tolist(), ref_t[:3, 1].tolist()] and b2.consumed == [3, 3],
        f"tokens {[len(t) for t in toks]}, consumed {b2.consumed}",
    )
    # min_new_tokens (SGLang's penalizer) on real logits. The unmasked greedy step's top three
    # t0, t1, t2: with t0 masked the step takes t1, the top list is t1, t2 (no t0), and masking only
    # renormalizes: lp(t1) - lp(t2) is unchanged.
    c0 = cfgs[0]
    restore()
    sg.burst(token=firsts[0], pos=c0["n"], req=c0["req"], mamba_slot=c0["slot"], budget=1, top_n=3)
    (t0, lp0, _), (t1, lp1, _), (t2, lp2, _) = sg.top_logprobs[0][:3]
    restore()
    mtoks, mlps = sg.burst(
        token=firsts[0],
        pos=c0["n"],
        req=c0["req"],
        mamba_slot=c0["slot"],
        budget=4,
        stop_ids=[t0],
        min_new=1,
        min_new_ids=[t0],
        top_n=2,
    )
    (m1, ml1, _), (m2, ml2, _) = sg.top_logprobs[0][:2]
    check(
        "min_new_tokens, 1-row burst: the masked argmax gives way to the runner-up; top list without "
        "it; log-probabilities renormalized (gaps kept)",
        mtoks[0] == t1
        and (m1, m2) == (t1, t2)
        and abs((ml1 - ml2) - (lp1 - lp2)) < 1e-4
        and ml1 > lp1
        and mlps[0] == ml1,
        f"first {mtoks[0]} (top three {t0} {lp0:.5f}, {t1} {lp1:.4f}, {t2} {lp2:.4f}); masked top "
        f"{m1} {ml1:.4f}, {m2} {ml2:.4f}",
    )
    # the pair burst with row 0 owing a token: its argmax gives way, row 1 decodes as without it
    restore()
    base_toks, _ = b2.burst_pair(pair_rows((4, 4), (0.0, 0.0)))
    a0 = base_toks[0][0]
    restore()
    rows = pair_rows((4, 4), (0.0, 0.0), stops=((a0,), ()))
    rows[0].update(min_new=1, min_new_ids=[a0])
    ptoks, _ = b2.burst_pair(rows)
    torch.cuda.synchronize()
    check(
        "min_new_tokens, pair burst (row 0 only): row 0's masked argmax gives way, row 1's tokens "
        "as without the mask",
        ptoks[0][0] != a0 and len(ptoks[1]) >= 1 and ptoks[1] == base_toks[1][: len(ptoks[1])],
        f"row 0 {base_toks[0]} -> {ptoks[0]} (1-row runner-up {t1}); row 1 {base_toks[1]} -> {ptoks[1]}",
    )
    # min_new_tokens in the bs=2 step: one step_batch step with both rows masking their unmasked
    # first tokens == one masked pair-burst step, bitwise
    restore()
    unmasked, _ = b2.burst_pair(pair_rows((1, 1), (0.0, 1.0)))
    firsts_unmasked = [unmasked[0][0], unmasked[1][0]]
    restore()
    rows = pair_rows((1, 1), (0.0, 1.0), stops=((firsts_unmasked[0],), (firsts_unmasked[1],)))
    for n in range(2):
        rows[n].update(min_new=1, min_new_ids=[firsts_unmasked[n]])
    btoks, blps = b2.burst_pair(rows)
    restore()
    nxt = torch.empty(2, dtype=torch.int64, device=dev)
    slp = torch.empty(2, dtype=torch.float32, device=dev)
    sreqs = [
        dict(r, track=False, min_new=1, min_new_ids=[firsts_unmasked[n]])
        for n, r in enumerate(
            reqs_at(0, [dict(temperature=0.0, seed=seeds[0]), dict(temperature=1.0, seed=seeds[1])])
        )
    ]
    sg.step_batch(
        sreqs,
        input_ids=torch.tensor(firsts, dtype=torch.int64, device=dev),
        mamba_map=mamba_map,
        next_ids=nxt,
        logprobs=slp,
    )
    torch.cuda.synchronize()
    stoks, slps = nxt.tolist(), slp.tolist()
    check(
        "min_new_tokens, bs=2 step == masked pair-burst step, bitwise",
        stoks == [btoks[0][0], btoks[1][0]]
        and slps == [blps[0][0], blps[1][0]]
        and all(stoks[n] != firsts_unmasked[n] for n in range(2)),
        f"unmasked {firsts_unmasked} -> step {stoks}, burst {[btoks[0][0], btoks[1][0]]}",
    )
    check("pair bursts: no error word", int(sg.err_host[0]) == 0 and b2.status_max() == 0)

    dist.barrier()
    if rank == 0:
        print(f"[b2] {'PASS' if not fails else 'FAIL: ' + ', '.join(fails)}", flush=True)
    rig.finish()
    if fails:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
