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

"""The bs=4 step graph (sgl_b4.py) vs the 1-row step graph, real weights, TP=2.

Four requests (real-document prompts of different lengths, prefilled through budget-1 bursts).
Reference: each request alone, N steps of step_batch with one request (the 1-row graph),
free-running. Then, from the same pools, N bs=4 steps of the four requests TEACHER-FORCED (each
step's input tokens are the reference's), so every step compares the same computation:
  1. sampled tokens == the reference's (greedy and seeded T = 1; a mismatch can only be a near-tie:
     the four-row head and the packed attention -- and the MoE L2 of a request sharing an expert
     with an earlier one -- round differently from the 1-row kernels), and |log-probability
     difference| (mean / max);
  2. R3: the routed-expert sets written into the pinned host table at each step's KV slot vs the
     reference's (same set, per step and layer);
  3. the KV rows and GDN live states after the N steps vs the reference's: relative norm error per
     attention layer (the first one within a bf16 step; the attention's rounding differences
     compound through the later layers; the worst element is printed too);
  4. the track copy: on steps whose length is a multiple of the interval, the track slot equals the
     live slot right after the step;
  5. no error word; a second teacher-forced pass is bitwise the first (tokens, log-probabilities, KV
     rows, GDN states), and its sha256 is printed for comparison across processes.
Then free-running bs=4 from the same start (first divergence from the reference, informational), a
batch of four with one top-p request goes through the 1-row graph per request (bitwise the serial
result), and min_new_tokens in the graph: a bs=4 step masking request 1's greedy argmax draws
another token for it and leaves requests 0, 2 and 3 bitwise as they were.

  torchrun --standalone --nproc_per_node=2 -m nexrt.models.qwen3_5_35b_a3b.tests.sgl_b4_test
Env: B4_TEST_N (default 48), B4_TEST_INTERVAL (default 16), B4_TEST_LENS (default
600,1700,1100,900).
"""

import hashlib
import os
import time

import numpy as np
import torch
import torch.distributed as dist

from nexrt.models.qwen3_5_35b_a3b.sgl_engine import SglDecodeEngine
from nexrt.models.qwen3_5_35b_a3b.tests import rig
from nexrt.models.qwen3_5_35b_a3b.tests.sgl_fixture import sglang_views
from nexrt.models.qwen3_5_35b_a3b.tests.sgl_parity import sgl_prompt

ROWS, REQS, SLOTS, STRIDE = 1 << 15, 6, 12, 4000
B = 4


def main():
    rank, world, dev = rig.init()
    N = int(os.environ.get("B4_TEST_N", "48"))
    interval = int(os.environ.get("B4_TEST_INTERVAL", "16"))
    lens = [int(x) for x in os.environ.get("B4_TEST_LENS", "600,1700,1100,900").split(",")]
    gen = torch.Generator().manual_seed(4321)
    t0 = time.time()
    eng = rig.greedy_engine(rank, world, dev)
    model, conv, temporal = sglang_views(eng, rank, dev, gen, ROWS, REQS, SLOTS, STRIDE)
    sg = SglDecodeEngine(model, rank, world, dev, bs2=True, bs3=True, bs4=True)
    sg.capture()
    tok = rig.tokenizer()
    from nexrt.models.qwen3_5_35b_a3b.real_prompts import build_real_prompt

    fails = []

    def check(name, ok, detail=""):
        flag = torch.tensor([1 if ok else 0], device=dev)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
        ok = bool(flag.item())
        if rank == 0:
            print(f"[b4] {name}: {'ok' if ok else 'FAIL'} {detail}", flush=True)
        if not ok:
            fails.append(name)

    cfgs = [
        dict(req=1, slot=2, track_slot=7, n=lens[0]),
        dict(req=3, slot=4, track_slot=8, n=lens[1]),
        dict(req=5, slot=6, track_slot=9, n=lens[2]),
        dict(req=2, slot=10, track_slot=11, n=lens[3]),
    ]
    firsts = []
    for c in cfgs:
        ids = [int(t) for t in build_real_prompt(c["n"], tok)]
        firsts.append(sgl_prompt(sg, ids, c["req"], c["slot"]))
    torch.cuda.synchronize()
    if rank == 0:
        print(f"[b4] engines + prompts in {time.time() - t0:.0f} s", flush=True)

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

    def teacher_forced(sampling, ref_tok, r3):
        """N bs=4 steps of the four requests fed the reference's tokens; returns tokens, log-
        probabilities [N, 4] and the track checks."""
        got_tok, got_lp = [], []
        track_ok, tracked = True, 0
        for s in range(N):
            prev = [firsts[i] if s == 0 else ref_tok[i][s - 1] for i in range(B)]
            ids = torch.tensor(prev, dtype=torch.int64, device=dev)
            reqs = reqs_at(s, sampling)
            nxt = torch.empty(B, dtype=torch.int64, device=dev)
            lp = torch.empty(B, dtype=torch.float32, device=dev)
            sg.step_batch(
                reqs,
                input_ids=ids,
                mamba_map=mamba_map,
                next_ids=nxt,
                logprobs=lp,
                out_cache_loc=locs_at(s, range(B)),
                r3_host=r3,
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
        return torch.stack(got_tok), torch.stack(got_lp), track_ok, tracked

    for label, sampling in (
        ("greedy", [dict(temperature=0.0, seed=0)] * B),
        (
            "T=1",
            [
                dict(temperature=1.0, seed=777),
                dict(temperature=1.0, seed=99),
                dict(temperature=1.0, seed=4242),
                dict(temperature=1.0, seed=31337),
            ],
        ),
    ):
        # --- reference: each request alone through the 1-row graph, free-running ---
        restore()
        r3_ref = torch.zeros(ROWS, 40, 8, dtype=torch.int32).pin_memory()
        ref_tok, ref_lp = [[] for _ in range(B)], [[] for _ in range(B)]
        for i in range(B):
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
        ref_kv = [kv_rows(i, cfgs[i]["n"], cfgs[i]["n"] + N) for i in range(B)]
        ref_state = [
            (conv[:, c["slot"]].float().clone(), temporal[:, c["slot"]].clone()) for c in cfgs
        ]

        # --- bs=4, teacher-forced (twice: deterministic) ---
        runs = []
        for _ in range(2):
            restore()
            for c in cfgs:  # mark the track slots
                conv[:, c["track_slot"]].fill_(1.0)
                temporal[:, c["track_slot"]].fill_(-1.0)
            r3_b4 = torch.zeros(ROWS, 40, 8, dtype=torch.int32).pin_memory()
            t_, l_, track_ok, tracked = teacher_forced(sampling, ref_tok, r3_b4)
            state = [kv_rows(i, cfgs[i]["n"], cfgs[i]["n"] + N) for i in range(B)]
            state = [t for rows in state for t in rows] + [conv.clone(), temporal.clone()]
            runs.append((t_, l_, r3_b4, state, track_ok, tracked))
        t_a, l_a, r3_b4, st_a, track_ok, tracked = runs[0]
        t_b, l_b, _, st_b, _, _ = runs[1]
        same = torch.equal(t_a, t_b) and torch.equal(l_a, l_b)
        same &= all(torch.equal(x, y) for x, y in zip(st_a, st_b))
        h = hashlib.sha256()
        for t in (t_a, l_a, *st_a):
            h.update(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        check(
            f"{label}: two teacher-forced passes bitwise equal",
            same,
            f"sha256 {h.hexdigest()[:16]}",
        )
        got_tok, got_lp = t_a.cpu().numpy(), l_a.cpu().numpy()  # [N, 4]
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
            a, b = r3_b4[locs].sort(-1).values, r3_ref[locs].sort(-1).values
            same = (a == b).all(-1).float().mean().item()
            check(
                f"{label} request {i}: R3 same expert set vs 1-row",
                same > 0.6,
                f"{100 * same:.1f}% of (step, layer)",
            )
            kv_b4 = st_a[i * len(ref_kv[i]) : (i + 1) * len(ref_kv[i])]
            fro_kv = [frob(x, y) for x, y in zip(kv_b4, ref_kv[i])]  # K, V per attention layer
            max_kv = [rel(x, y) for x, y in zip(kv_b4, ref_kv[i])]
            f_conv = frob(st_a[-2][:, c["slot"]].float(), ref_state[i][0])
            f_tmp = frob(st_a[-1][:, c["slot"]], ref_state[i][1])
            # Gate: the first attention layer (layer 3) sees only the GDN and MoE layers 0..2, per
            # request bitwise the 1-row kernels' unless the request shares an expert with an earlier
            # one (its L2 then sums in the union order): within a bf16 step (2^-7). With four requests
            # sharing is common, and the L2's rare 1-ulp roundings compound through the GDN states of
            # layers 0..2 over the steps (one step is bitwise, b4_layer_diff; bs=3 kept 2e-3). The
            # packed attention combines its splits in another order than the 1-row kernel (the
            # batch's split assignment), and those roundings compound through the later layers and
            # the recurrent states over the steps: a smooth drift, while a broken kernel shows as a
            # jump.
            check(
                f"{label} request {i}: KV rows + GDN states vs 1-row (relative norm error)",
                max(fro_kv[:2]) < 2**-7 and max(fro_kv) < 8e-2 and max(f_conv, f_tmp) < 5e-2,
                f"KV per layer {' '.join(f'{e:.1e}' for e in fro_kv[::2])} (K) "
                f"{' '.join(f'{e:.1e}' for e in fro_kv[1::2])} (V); conv {f_conv:.1e} recurrent "
                f"{f_tmp:.1e}; max-element KV first layer {max(max_kv[:2]):.1e} all {max(max_kv):.1e}",
            )
        check(f"{label}: track copies ({tracked}) == live slot", track_ok and tracked > 0)
        check(f"{label}: no error word", int(sg.err_host[0]) == 0)

        # --- bs=4 free-running (informational) ---
        restore()
        ids = torch.tensor(firsts, dtype=torch.int64, device=dev)
        free = []
        for s in range(N):
            nxt = torch.empty(B, dtype=torch.int64, device=dev)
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
        for i in range(B):
            diff = np.nonzero(free[:, i] != np.array(ref_tok[i]))[0]
            first = int(diff[0]) if len(diff) else N
            if rank == 0:
                print(
                    f"[b4] {label} request {i}: free-running bs=4 == 1-row for the first {first}/{N} "
                    "tokens",
                    flush=True,
                )

    # --- a batch of four with a top-p request runs the 1-row graph per request ---
    restore()
    smp = [
        dict(temperature=1.0, seed=5),
        dict(temperature=1.0, seed=6, top_p=0.9),
        dict(temperature=1.0, seed=7),
        dict(temperature=1.0, seed=8),
    ]
    ids = torch.tensor(firsts, dtype=torch.int64, device=dev)
    quad = torch.empty(B, dtype=torch.int64, device=dev)
    rec_before = sg.b4.rec.clone()
    sg.step_batch(reqs_at(0, smp), input_ids=ids, mamba_map=mamba_map, next_ids=quad)
    torch.cuda.synchronize()
    untouched = torch.equal(sg.b4.rec, rec_before)
    restore()
    serial = []
    for i in range(B):
        one = torch.empty(1, dtype=torch.int64, device=dev)
        sg.step_batch(
            [reqs_at(0, smp)[i]], input_ids=ids[i : i + 1], mamba_map=mamba_map, next_ids=one
        )
        serial.append(one)
    torch.cuda.synchronize()
    check(
        "a top-p batch of four runs the 1-row graph (bitwise the serial steps)",
        untouched and torch.equal(quad, torch.cat(serial)),
    )

    # --- min_new_tokens in the graph: request 1's greedy argmax masked, the others unchanged ---
    greedy = [dict(temperature=0.0, seed=0)] * B

    def bs4_step(reqs):
        restore()
        nxt = torch.empty(B, dtype=torch.int64, device=dev)
        lp = torch.empty(B, dtype=torch.float32, device=dev)
        sg.step_batch(reqs, input_ids=ids, mamba_map=mamba_map, next_ids=nxt, logprobs=lp)
        torch.cuda.synchronize()
        return nxt.clone(), lp.clone()

    plain_t, plain_l = bs4_step(reqs_at(0, greedy))
    masked = reqs_at(0, greedy)
    masked[1] = dict(masked[1], min_new=1, min_new_ids=[int(plain_t[1])])
    mask_t, mask_l = bs4_step(masked)
    others = all(
        torch.equal(mask_t[i], plain_t[i]) and torch.equal(mask_l[i], plain_l[i]) for i in (0, 2, 3)
    )
    check(
        "min_new in the bs=4 graph: request 1's argmax masked (another token), requests 0, 2, 3 "
        "bitwise unchanged",
        others and int(mask_t[1]) != int(plain_t[1]) and bool(torch.isfinite(mask_l[1])),
        f"request 1: {int(plain_t[1])} ({float(plain_l[1]):.3f}) -> {int(mask_t[1])} "
        f"({float(mask_l[1]):.3f})",
    )
    check("no error word at the end", int(sg.err_host[0]) == 0)

    dist.barrier()
    if rank == 0:
        print(f"[b4] {'PASS' if not fails else 'FAIL: ' + ', '.join(fails)}", flush=True)
    rig.finish()
    if fails:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
