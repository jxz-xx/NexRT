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

"""Parity of the SGLang-pool decode (sgl_engine.py) with the BF16 decode (decode_engine.py).

Both engines run in one process on the same weights: the SGLang-pool engine reads SGLang-shaped
views of the BF16 engine's tensors (separate in_proj_qkv / in_proj_z, router / shared-expert gate,
bf16 norm weights, the rank's embedding shard) and decodes in SGLang-layout pools whose KV rows are
scattered by a random req_to_token permutation. The prompt is fed through each engine's own step
(the BF16 engine's prefill(); one budget-1 burst per prompt token on the SGLang-pool engine), then
greedy decode. Checks, all bitwise:
  1. the token streams, and the final step's logits shard;
  2. every cached K / V row (BF16 k_cache[p] vs k_buffer[req_to_token[req, p]]), every GDN
     recurrent state and conv state;
  3. a burst stopped early by a stop id, then resumed from the stop token, equals the uninterrupted
     run (the done record wrote nothing past the stop); a burst ended by the host at a token (a stop
     string) consumed that token too: its KV rows and GDN states equal the uninterrupted run's after
     the stop token; a burst the host ends early (should_yield) keeps the queued step's token as a
     normal one, ends in the decode convention and resumes into the uninterrupted run, also when
     the host stops at that last token;
  4. two requests decoded in alternating bursts in different slots equal each run alone.
Then sampling at temperature 1: the same seed reproduces the stream, and the returned log-probabilities
match log_softmax(logits / T) of the gathered logits; at T = 1.5 the frequencies match softmax(logits / T)
and the original log-probabilities match log_softmax(logits). The routed experts recorded for R3 are, for
every step, 8 distinct ids per layer, and for the last step the descending top 8 of the router logits the
MoE kernels read.

  torchrun --standalone --nproc_per_node=2 -m nexrt.models.qwen3_5_35b_a3b.tests.sgl_parity
Env: PARITY_PROMPT_LEN (default 600), PARITY_STEPS (default 24).
"""

import os
import sys
import time

import torch
import torch.distributed as dist

from nexrt.models.qwen3_5_35b_a3b.sgl_engine import SglDecodeEngine
from nexrt.models.qwen3_5_35b_a3b.tests import rig
from nexrt.models.qwen3_5_35b_a3b.tests.sgl_fixture import sglang_views

ROWS, REQS, SLOTS, STRIDE = 1 << 17, 7, 8, 18000


def bf16_run(eng, graph, ids, steps):
    """The BF16 engine: prompt, then greedy tokens t1 .. t_steps (t_steps not consumed)."""
    eng.prefill(ids, graph)
    out = [int(eng.slot[0].item())]
    for _ in range(steps - 1):
        graph.replay()
        out.append(int(eng.slot[0].item()))
    torch.cuda.synchronize()
    return out


def sgl_prompt(sg, ids, req, slot):
    """Feed the prompt one token per budget-1 burst; return the first sampled token."""
    tok = None
    for p, t in enumerate(ids):
        toks, _ = sg.burst(token=t, pos=p, req=req, mamba_slot=slot, budget=1)
        tok = toks[0]
    return tok


def main():
    rank, world, dev = rig.init()
    n_prompt = int(os.environ.get("PARITY_PROMPT_LEN", "600"))
    steps = int(os.environ.get("PARITY_STEPS", "24"))
    gen = torch.Generator().manual_seed(1234)
    t0 = time.time()
    eng = rig.greedy_engine(rank, world, dev)
    g_bf16 = eng.capture()
    model, conv, temporal = sglang_views(eng, rank, dev, gen, ROWS, REQS, SLOTS, STRIDE)
    sg = SglDecodeEngine(model, rank, world, dev)
    sg.capture()
    if rank == 0:
        print(f"[parity] engines built in {time.time() - t0:.0f} s", flush=True)
    tok = rig.tokenizer()
    from nexrt.models.qwen3_5_35b_a3b.real_prompts import build_real_prompt

    ids = [int(t) for t in build_real_prompt(n_prompt, tok)]
    fails = []

    def check(name, ok):
        if rank == 0:
            print(f"[parity] {name}: {'ok' if ok else 'FAIL'}", flush=True)
        if not ok:
            fails.append(name)

    # 1-2. greedy stream, logits, caches and states
    ref = bf16_run(eng, g_bf16, ids, steps)
    req, slot = 1, 2
    first = sgl_prompt(sg, ids, req, slot)
    rest, lps = sg.burst(token=first, pos=len(ids), req=req, mamba_slot=slot, budget=steps - 1)
    got = [first] + rest
    check(f"greedy stream ({steps} tokens)", got == ref)
    check("consumed == emitted when the budget ends the burst", sg.consumed == len(rest))
    check("final logits shard bitwise", torch.equal(sg.logits, eng.head.logits))
    n_cached = len(ids) + steps - 1
    rows = model.req_to_token[req, :n_cached].long()
    kv_ok = all(
        torch.equal(eng.attn[L].k_cache[:n_cached], model.layers[L].k_buffer[rows, 0])
        and torch.equal(eng.attn[L].v_cache[:n_cached], model.layers[L].v_buffer[rows, 0])
        for L in eng.attn
    )
    check(f"K/V rows of {n_cached} positions x {len(eng.attn)} layers bitwise", kv_ok)
    st_ok = all(
        torch.equal(eng.gdn[L].state_t, model.layers[L].temporal[slot])
        and torch.equal(eng.gdn[L].conv_state4[:, :3], model.layers[L].conv_state[slot])
        for L in eng.gdn
    )
    check(f"GDN recurrent + conv states x {len(eng.gdn)} layers bitwise", st_ok)
    lp_ok = all(lp <= 0.0 for lp in lps) and len(lps) == steps - 1
    check("greedy log-probabilities finite and <= 0", lp_ok)
    check("greedy original log-probabilities == log-probabilities", sg.orig_logprobs == lps)
    k = len(rest)
    rids = sg.routed[:k].long()
    rids_ok = bool(((rids >= 0) & (rids < 256)).all()) and all(
        len(set(r.tolist())) == 8 for r in rids.reshape(-1, 8)
    )
    last_ok = True
    for L in sorted(model.layers):  # the last replay was step k - 1: its router logits are in place
        z = sg.scr[L]["router"][:256].float()
        order = torch.sort(-z, stable=True).indices[:8]  # descending, ties to the lower id
        last_ok &= torch.equal(order.to(torch.int32), sg.routed[k - 1, L])
    check(f"routed experts: {k} steps x 40 layers, 8 distinct ids in [0, 256)", rids_ok)
    check("routed experts of the last step == top 8 of its router logits (all layers)", last_ok)
    if rank == 0:
        print(f"[parity] text: {tok.decode(got)!r}", flush=True)

    # 3. stop + resume: a stop id at the 4th decoded token; then resume from it.
    req, slot = 2, 3
    first = sgl_prompt(sg, ids, req, slot)
    stop = ref[4]
    part1, _ = sg.burst(
        token=first, pos=len(ids), req=req, mamba_slot=slot, budget=steps - 1, stop_ids=[stop]
    )
    k = len(part1)
    part2, _ = sg.burst(
        token=part1[-1], pos=len(ids) + k, req=req, mamba_slot=slot, budget=steps - 1 - k
    )
    check(
        f"stop at token {k} then resume == uninterrupted",
        part1[-1] == stop and [first] + part1 + part2 == ref and sg.consumed == len(part2),
    )

    # 3b. a host stop (on_token true at the 4th decoded token, as a stop string would end it): the
    # replay already queued consumes that token as well, so consumed = 5, and the KV rows and GDN
    # states equal the uninterrupted run's once it consumed the stop token.
    req, slot = 4, 5
    first = sgl_prompt(sg, ids, req, slot)
    seen = []
    part, _ = sg.burst(
        token=first,
        pos=len(ids),
        req=req,
        mamba_slot=slot,
        budget=steps - 1,
        on_token=lambda t, lp: seen.append(t) or len(seen) == 4,
    )
    used = sg.consumed
    ref6 = bf16_run(eng, g_bf16, ids, 6)  # its caches cover the prompt and ref6[0 .. 4]
    n_c = len(ids) + used
    rows = model.req_to_token[req, :n_c].long()
    hs_kv = all(
        torch.equal(eng.attn[L].k_cache[:n_c], model.layers[L].k_buffer[rows, 0])
        and torch.equal(eng.attn[L].v_cache[:n_c], model.layers[L].v_buffer[rows, 0])
        for L in eng.attn
    )
    hs_st = all(
        torch.equal(eng.gdn[L].state_t, model.layers[L].temporal[slot])
        and torch.equal(eng.gdn[L].conv_state4[:, :3], model.layers[L].conv_state[slot])
        for L in eng.gdn
    )
    check(
        f"host stop at token {len(part)} ({used} consumed): KV rows + GDN states == uninterrupted "
        "run after the stop token (bitwise)",
        part == ref[1:5] == ref6[1:5] and used == 5 and hs_kv and hs_st,
    )

    # 3c. an early end (should_yield true after the 4th token, e.g. a message in SGLang's inbox): no
    # further replay; the queued one delivers the 5th token as a normal token and the burst ends in
    # the decode convention; resuming from that token equals the uninterrupted run.
    req, slot = 5, 6
    first = sgl_prompt(sg, ids, req, slot)
    asked = []
    part1, _ = sg.burst(
        token=first,
        pos=len(ids),
        req=req,
        mamba_slot=slot,
        budget=steps - 1,
        should_yield=lambda n: asked.append(n) or n == 4,
    )
    used1 = sg.consumed
    part2, _ = sg.burst(
        token=part1[-1], pos=len(ids) + len(part1), req=req, mamba_slot=slot,
        budget=steps - 1 - len(part1),
    )
    check(
        f"early end after token 4: {len(part1)} tokens, {used1} consumed, then resume == "
        "uninterrupted",
        asked == [1, 2, 3, 4] and len(part1) == 5 and used1 == 5
        and [first] + part1 + part2 == ref and sg.consumed == len(part2),
    )

    # 3d. an early end whose last (queued) token is a host stop: nothing is queued behind it, so the
    # burst ends in the decode convention (5 tokens, 5 consumed) with the states of the
    # uninterrupted run after ref[4].
    req, slot = 6, 7
    first = sgl_prompt(sg, ids, req, slot)
    seen = []
    part, _ = sg.burst(
        token=first,
        pos=len(ids),
        req=req,
        mamba_slot=slot,
        budget=steps - 1,
        on_token=lambda t, lp: seen.append(t) or len(seen) == 5,
        should_yield=lambda n: n == 4,
    )
    used = sg.consumed
    n_c = len(ids) + used
    rows = model.req_to_token[req, :n_c].long()
    ys_kv = all(
        torch.equal(eng.attn[L].k_cache[:n_c], model.layers[L].k_buffer[rows, 0])
        and torch.equal(eng.attn[L].v_cache[:n_c], model.layers[L].v_buffer[rows, 0])
        for L in eng.attn
    )
    ys_st = all(
        torch.equal(eng.gdn[L].state_t, model.layers[L].temporal[slot])
        and torch.equal(eng.gdn[L].conv_state4[:, :3], model.layers[L].conv_state[slot])
        for L in eng.gdn
    )
    check(
        f"early end + host stop at its last token: {len(part)} tokens, {used} consumed, KV rows + "
        "GDN states == uninterrupted run (bitwise)",
        part == ref[1:6] and used == 5 and ys_kv and ys_st,
    )

    # 4. two requests in alternating bursts (req 0 / slot 4 and req 3 / slot 1).
    other_ids = ids[: n_prompt // 2]
    ref_b = bf16_run(eng, g_bf16, other_ids, steps)
    fa = sgl_prompt(sg, ids, 0, 4)
    fb = sgl_prompt(sg, other_ids, 3, 1)
    sa, sb = [fa], [fb]
    pa, pb = len(ids), len(other_ids)
    while len(sa) < steps or len(sb) < steps:
        for s, p, r, m in ((sa, pa, 0, 4), (sb, pb, 3, 1)):
            n = min(5, steps - len(s))
            if n > 0:
                t, _ = sg.burst(token=s[-1], pos=p + len(s) - 1, req=r, mamba_slot=m, budget=n)
                s.extend(t)
    check("two interleaved requests == each alone", sa == ref and sb == ref_b)

    # 5. sampling at temperature 1: reproducible per seed; log-probabilities = log_softmax(z).
    req, slot = 1, 2
    base = len(ids) + steps - 1  # request 1 continues from its greedy run (state intact)
    # Two trials from the same state: snapshot / restore the request's GDN slot (its KV rows past
    # `base` are rewritten with the same values).
    snap_t = {L: model.layers[L].temporal[slot].clone() for L in eng.gdn}
    snap_c = {L: model.layers[L].conv_state[slot].clone() for L in eng.gdn}

    def restore():
        for L in eng.gdn:
            model.layers[L].temporal[slot].copy_(snap_t[L])
            model.layers[L].conv_state[slot].copy_(snap_c[L])

    lp_err = 0.0
    streams = []
    for trial in range(2):
        restore()
        cur, out = got[-1], []
        for i in range(8):
            t, lp = sg.burst(
                token=cur,
                pos=base + i,
                req=req,
                mamba_slot=slot,
                budget=1,
                temperature=1.0,
                seed=777,
            )
            full = [torch.empty_like(sg.logits) for _ in range(world)]
            dist.all_gather(full, sg.logits)
            ref_lp = torch.log_softmax(torch.cat(full).double(), 0)[t[0]].item()
            lp_err = max(lp_err, abs(ref_lp - lp[0]))
            out.append(t[0])
            cur = t[0]
        streams.append(out)
    restore()
    other = []
    cur = got[-1]
    for i in range(8):
        t, _ = sg.burst(
            token=cur, pos=base + i, req=req, mamba_slot=slot, budget=1, temperature=1.0, seed=778
        )
        other.append(t[0])
        cur = t[0]
    check("temperature 1, same seed: same stream", streams[0] == streams[1])
    check(f"temperature 1 log-probabilities vs log_softmax (max |err| {lp_err:.2e})", lp_err < 1e-3)
    if rank == 0:
        print(f"[parity] seed 777: {streams[0]} seed 778: {other}", flush=True)

    # 6. the sampled distribution: N independent draws (distinct seeds) from one state at T = 1.5
    # against softmax(logits / T), for the most probable tokens.
    n_draw, temp = int(os.environ.get("PARITY_DRAWS", "400")), 1.5
    counts = {}
    olp_err = lpt_err = 0.0
    for i in range(n_draw):
        restore()
        t, lp = sg.burst(
            token=got[-1],
            pos=base,
            req=req,
            mamba_slot=slot,
            budget=1,
            temperature=temp,
            seed=1000 + i,
        )
        counts[t[0]] = counts.get(t[0], 0) + 1
        if i < 16:  # the log-probability pair against the gathered logits
            full = [torch.empty_like(sg.logits) for _ in range(world)]
            dist.all_gather(full, sg.logits)
            z = torch.cat(full).double()
            olp_err = max(olp_err, abs(torch.log_softmax(z, 0)[t[0]].item() - sg.orig_logprobs[0]))
            lpt_err = max(lpt_err, abs(torch.log_softmax(z / temp, 0)[t[0]].item() - lp[0]))
    check(
        f"T=1.5 log-probabilities vs log_softmax(z / T) (max |err| {lpt_err:.2e})", lpt_err < 1e-3
    )
    check(
        f"T=1.5 original log-probabilities vs log_softmax(z) (max |err| {olp_err:.2e})",
        olp_err < 1e-3,
    )
    full = [torch.empty_like(sg.logits) for _ in range(world)]
    dist.all_gather(full, sg.logits)
    prob = torch.softmax(torch.cat(full).double() / temp, 0)
    top_p, top_id = prob.topk(8)
    worst = 0.0
    for p, t in zip(top_p.tolist(), top_id.tolist()):
        f = counts.get(t, 0) / n_draw
        sigma = (p * (1 - p) / n_draw) ** 0.5
        worst = max(worst, abs(f - p) / (sigma + 1.0 / n_draw))
    if rank == 0:
        print(
            "[parity] T=1.5 top tokens (p, freq): "
            + ", ".join(
                f"{t}:({p:.3f}, {counts.get(t, 0) / n_draw:.3f})"
                for p, t in zip(top_p.tolist(), top_id.tolist())
            ),
            flush=True,
        )
    check(
        f"T=1.5 frequencies vs softmax over {n_draw} draws (worst {worst:.1f} sigma)", worst < 4.5
    )
    restore()
    st = max(sg.status_max(), eng.status_max())
    check("every exchange completed (status 0)", st == 0)
    if rank == 0:
        print(f"[parity] {'PASS' if not fails else 'FAIL: ' + ', '.join(fails)}", flush=True)
    rig.finish()
    sys.exit(0 if not fails else 1)


if __name__ == "__main__":
    main()
