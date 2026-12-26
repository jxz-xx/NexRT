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

"""MTP M=4 rounds (sgl_mtp.SglMtpEngine) against the 1-row SGLang-pool decode (sgl_engine), real
BF16 weights (the target layers and the checkpoint's mtp.* block), SGLang-layout pools with
scattered KV rows.

A real prompt is prefilled one token per 1-row step; after every step the draft context gets its
pair (that step's final-normed target hidden, the next token) through a 1-row MTP step, as SGLang's
draft prefill builds it. From that state (snapshotted):
  1. greedy rounds: the emitted stream == the 1-row greedy stream (the rounds' verify rows draw like
     the 1-row step); the acceptance length on real text (a correct draft accepts often); after the
     same tokens, the GDN slot states / conv states / KV rows close to the 1-row run's;
  2. T = 1 rounds with a seed: the emitted stream == the 1-row sampled stream with that seed (the
     same (seed, position) Gumbel keys);
  3. the track slot (interval 16): equal to the state the 1-row run reaches at the last multiple of
     16 the rounds crossed;
  4. fixed acceptance 2 (AL = 3 tokens per round): every round accepts 3, no error; then the hot
     in-graph round time at fixed AL, and the 1-row step time, rank-max.

  torchrun --standalone --nproc_per_node=2 -m nexrt.models.qwen3_5_35b_a3b.tests.sgl_mtp_test
Env: MTP_PROMPT (default 600), MTP_TOKENS (default 96).
"""

import os
import time

import numpy as np
import torch
import torch.distributed as dist

from nexrt.models.qwen3_5_35b_a3b.sgl_engine import SglDecodeEngine, SglLayer, _splitmix64
from nexrt.models.qwen3_5_35b_a3b.sgl_mtp import R_ACCEPT, R_NEXT_D1, R_PREDICT, R_STATUS, SglMtpDraft, SglMtpEngine
from nexrt.models.qwen3_5_35b_a3b.tests import rig
from nexrt.models.qwen3_5_35b_a3b.tests.sgl_fixture import sglang_views
from nexrt.models.qwen3_5_35b_a3b.weights import load_mtp_bf16

ROWS, REQS, SLOTS, STRIDE = 1 << 16, 4, 10, 16000
REQ, SLOT, TRACK_SLOT = 1, 2, 7


def main():
    rank, world, dev = rig.init()
    P = int(os.environ.get("MTP_PROMPT", "600"))
    N = int(os.environ.get("MTP_TOKENS", "96"))
    gen = torch.Generator().manual_seed(77)
    t0 = time.time()
    eng = rig.greedy_engine(rank, world, dev)
    model, conv, temporal = sglang_views(eng, rank, dev, gen, ROWS, REQS, SLOTS, STRIDE)
    sg = SglDecodeEngine(model, rank, world, dev, max_burst=1024)
    sg.capture()
    w = load_mtp_bf16(rank, dev)
    dk = torch.zeros(ROWS, 1, 256, dtype=torch.bfloat16, device=dev)
    dv = torch.zeros_like(dk)
    layer = SglLayer(
        linear=False, input_norm=w["input_norm"], post_norm=w["post_norm"],
        router_w=w["gate_w"][:256], shared_gate_w=w["gate_w"][256:257], w13=w["w13"], w2=w["w2"],
        shared_w13=w["shared_w13"], shared_w2=w["shared_w2"], qkv_proj=w["qkv_w"],
        q_norm=w["qn"], k_norm=w["kn"], attn_o_w=w["o_w"], k_buffer=dk, v_buffer=dv,
    )
    draft = SglMtpDraft(fc=w["fc"], norm_e=w["pre_fc_norm_embedding"],
                        norm_h=w["pre_fc_norm_hidden"], final_norm=w["norm"], layer=layer)
    mtp = SglMtpEngine(sg, draft, track_interval=16)
    tok = rig.tokenizer()
    from nexrt.models.qwen3_5_35b_a3b.real_prompts import build_real_prompt

    ids = [int(t) for t in build_real_prompt(P, tok)]
    fails = []

    def check(name, ok, detail=""):
        flag = torch.tensor([1 if ok else 0], device=dev)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
        ok = bool(flag.item())
        if rank == 0:
            print(f"[mtp] {name}: {'ok' if ok else 'FAIL'} {detail}", flush=True)
        if not ok:
            fails.append(name)

    # prefill + draft context
    v = None
    for p, t in enumerate(ids):
        toks, _ = sg.burst(token=t, pos=p, req=REQ, mamba_slot=SLOT, budget=1)
        nxt = ids[p + 1] if p + 1 < P else toks[0]
        mtp.context_step(token=nxt, hidden=sg.xn, pos=p, req=REQ)
        v = toks[0]
    torch.cuda.synchronize()
    d1 = int(mtp.round[R_NEXT_D1].item())
    if rank == 0:
        print(f"[mtp] engines + prefill of {P} in {time.time() - t0:.0f} s; v {v}, d1 {d1}", flush=True)

    kv = [t for L in sorted(model.layers) if not model.layers[L].linear
          for t in (model.layers[L].k_buffer, model.layers[L].v_buffer)]
    state = kv + [conv, temporal, dk, dv, mtp.draft_hidden]
    snap = [t.clone() for t in state]

    def restore():
        for dst, src in zip(state, snap):
            dst.copy_(src)
        torch.cuda.synchronize()

    # capture (its eager warm-up round writes the pools), then restore
    mtp.set_request(req=REQ, slot=SLOT, base=P, v=v, d1=d1)
    mtp.capture()
    restore()

    r3_rows = []

    def run_rounds(n_tokens=None, n_rounds=None, ext_rows=None, **kw):
        mtp.set_request(req=REQ, slot=SLOT, base=P, v=v, d1=d1, **kw)
        out, acc = [], []
        r3_rows.clear()
        while (n_tokens is not None and len(out) < n_tokens) or (
            n_rounds is not None and len(acc) < n_rounds
        ):
            mtp.graph.replay()
            r = mtp.round.cpu()
            if int(r[R_STATUS]):
                raise RuntimeError(f"round status {int(r[R_STATUS])}")
            A = int(r[R_ACCEPT])
            acc.append(A)
            out.extend(int(x) for x in r[R_PREDICT : R_PREDICT + A])
            r3_rows.append(mtp.routed4[:A].cpu())  # the committed rows' routed experts
            if ext_rows is not None:  # the committed rows' top / token-id lists (extended rounds)
                ext_rows.append(mtp.vout_ext[:A].cpu())
        return out, acc

    def ref_stream(n, **kw):
        restore()
        toks, _ = sg.burst(token=v, pos=P, req=REQ, mamba_slot=SLOT, budget=n, **kw)
        torch.cuda.synchronize()
        return toks

    def margin(i, temperature=0.0, seed=0):
        """The 1-row step's decision for stream token i: (top-2 margin, 2 bf16 ulps of the top
        logit, / T for Gumbel keys)."""
        ref_stream(i + 1, temperature=temperature, seed=seed)
        parts = [torch.empty_like(sg.logits) for _ in range(world)]
        dist.all_gather(parts, sg.logits)
        full = torch.cat(parts).double().cpu().numpy()
        ulp2 = 2.0 * 2.0 ** (np.floor(np.log2(np.abs(full).max())) - 7)
        if temperature > 0:
            with np.errstate(over="ignore"):
                ids_ = np.arange(full.size)
                base = _splitmix64(np.uint64(seed) ^ _splitmix64(np.uint64(P + i + 1)))
                h = _splitmix64(base + ids_.astype(np.uint64))
                u = ((h >> np.uint64(41)).astype(np.float64) + 0.5) / 8388608.0
                full = full / temperature - np.log(-np.log(u))
            ulp2 /= temperature
        top = np.sort(full)[-2:]
        return float(top[1] - top[0]), float(ulp2)

    def stream_check(label, got, acc, temperature=0.0, seed=0, **filt):
        ref = ref_stream(len(got), temperature=temperature, seed=seed, **filt)
        first = next((i for i, (a, b) in enumerate(zip(got, ref)) if a != b), len(got))
        if first == len(got):
            check(f"{label}: {len(got)} tokens in {len(acc)} rounds == the 1-row stream", True,
                  f"(AL {len(got) / len(acc):.2f})")
            return first
        mg, ulp2 = margin(first, temperature, seed)
        check(f"{label}: == the 1-row stream up to a near-tie divergence", mg <= ulp2,
              f"(first difference at {first} of {len(got)}: MTP {got[first]} vs 1-row {ref[first]}, "
              f"1-row top-2 margin {mg:.4f} <= 2 bf16 ulps {ulp2:.4f}; AL {len(got) / len(acc):.2f})")
        return first

    if os.environ.get("MTP_PROFILE"):
        restore()
        mtp.set_request(req=REQ, slot=SLOT, base=P, v=v, d1=d1, force_accept=2)
        for _ in range(3):
            mtp.graph.replay()
        torch.cuda.synchronize()
        dist.barrier()
        torch.cuda.profiler.start()
        for _ in range(20):
            mtp.graph.replay()
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()
        dist.barrier()
        if rank == 0:
            print("[mtp] profiled 20 rounds at fixed AL 3", flush=True)
        rig.finish()
        return

    # 1. greedy
    restore()
    got, acc = run_rounds(N)
    if rank == 0:
        print(f"[mtp] text: {tok.decode(got)!r}", flush=True)
    first = stream_check("greedy", got, acc)
    check("greedy: acceptance length on real text > 1.5 (the draft works)",
          len(got) / len(acc) > 1.5, f"AL {len(got) / len(acc):.2f}")
    # states after the last round before any divergence, with the track slot (interval 16)
    cum, R1 = 0, 0
    for a_ in acc:
        if cum + a_ > first:
            break
        cum, R1 = cum + a_, R1 + 1
    restore()
    run_rounds(n_rounds=R1, track_slot=TRACK_SLOT)
    T = cum
    mtp_state = [t.clone() for t in (temporal[:, SLOT], conv[:, SLOT], temporal[:, TRACK_SLOT])]
    rows = model.req_to_token[REQ, P : P + T].long()
    mtp_kv = [t[rows].clone() for t in kv]
    mtp_r3 = torch.cat(r3_rows)  # [T, 40, 8]
    ref_stream(T)
    ref_r3 = sg.routed[:T].cpu()
    same = (mtp_r3.sort(-1).values == ref_r3.sort(-1).values).all(-1).float()
    # BF16 routers flip near-tie experts between any two implementations: SGLang's own decode vs its
    # own prefill of the same tokens agree on 82-86% of the (position, layer) sets.
    check(f"greedy: routed-expert sets (R3) of the {T} committed positions x 40 layers vs the "
          "1-row run's: layer 0 identical, >= 80% overall (SGLang decode vs prefill: 82-86%)",
          same[:, 0].mean().item() == 1.0 and same.mean().item() >= 0.8,
          f"same set {same.mean().item() * 100:.2f}%, layer 0 {same[:, 0].mean().item() * 100:.1f}%, "
          f"ordered equal {(mtp_r3 == ref_r3).all(-1).float().mean().item() * 100:.2f}%")
    st_err = ((mtp_state[0] - temporal[:, SLOT]).abs().max() / temporal[:, SLOT].abs().max()).item()
    # The four-row kernels sum in another order than the 1-row ones: layer 0 (identical inputs)
    # matches exactly, deeper layers drift by bf16 rounding (the stream checks above are the gate).
    def frob(a, b):
        return ((a.float() - b.float()).norm() / b.float().norm()).item()

    conv0 = frob(mtp_state[1][0], conv[0, SLOT])
    conv_err = frob(mtp_state[1], conv[:, SLOT])
    kv_errs = [frob(a, b[rows]) for a, b in zip(mtp_kv, kv)]
    kv0, kv_err = max(kv_errs[:2]), max(kv_errs)
    if os.environ.get("MTP_DEBUG") and rank == 0:
        cv = (mtp_state[1] == conv[:, SLOT]).float().mean(dim=(1, 2))
        print(f"[mtp] dbg conv equal per GDN layer: {[round(x, 3) for x in cv.tolist()]}", flush=True)
        for sh in (1, 2, -1, -2):  # mtp tap i vs ref tap i + sh
            if sh > 0:
                e = (mtp_state[1][:, :, : 3 - sh] == conv[:, SLOT][:, :, sh:]).float().mean().item()
            else:
                e = (mtp_state[1][:, :, -sh:] == conv[:, SLOT][:, :, : 3 + sh]).float().mean().item()
            print(f"[mtp] dbg conv shifted {sh}: equal {e:.4f}", flush=True)
        for li, (a, b) in enumerate(zip(mtp_kv, kv)):
            d = (a.float() - b[rows].float()).abs().amax(dim=(1, 2)) / b[rows].float().abs().max()
            bad = (d > 1e-2).nonzero().flatten().tolist()
            print(f"[mtp] dbg kv tensor {li}: positions with rel > 1e-2: {[P + x for x in bad][:20]} "
                  f"(of {T}; max {d.max().item():.3f})", flush=True)
    check(f"greedy, {R1} rounds / {T} tokens: GDN slot state close to the 1-row run's",
          st_err < 5e-2, f"max rel {st_err:.2e}")
    check("greedy: conv states close to the 1-row run's (relative Frobenius: GDN layer 0 < 1e-3, "
          "all < 0.1)", conv0 < 1e-3 and conv_err < 0.1, f"layer 0 {conv0:.2e}, all {conv_err:.2e}")
    check("greedy: KV rows of the decoded positions close to the 1-row run's (relative Frobenius: "
          "first attention layer < 1e-2, any layer < 0.2)", kv0 < 1e-2 and kv_err < 0.2,
          f"first layer {kv0:.2e}, worst {kv_err:.2e}")
    B = (P + T) // 16 * 16
    if B > P:
        ref_stream(B - P)
        tr_err = ((mtp_state[2] - temporal[:, SLOT]).abs().max() / temporal[:, SLOT].abs().max()).item()
        check(f"track slot == the 1-row state at length {B}", tr_err < 5e-2, f"max rel {tr_err:.2e}")

    # 2. T = 1 with a seed
    restore()
    got, acc = run_rounds(N, temperature=1.0, seed=4242)
    stream_check("T=1 seed 4242", got, acc, temperature=1.0, seed=4242)

    # 3. T = 1 with top-k / top-p / min-p, top-5 and token-id log-probabilities: extended rounds (the
    #    verify rows drawn in the graph by the 1-row extended sampler) == the 1-row filtered stream
    filt = dict(top_k=20, top_p=0.9, min_p=0.02)
    tids = (13, 198, 271)
    restore()
    ext_rows = []
    got, acc = run_rounds(N, ext_rows=ext_rows, temperature=1.0, seed=777,
                          sampling=dict(filt, top_n=5, token_ids=tids))
    first = stream_check("T=1 seed 777, top-k 20 + top-p 0.9 + min-p 0.02 (extended rounds)", got,
                         acc, temperature=1.0, seed=777, **filt)
    if first > 0:
        ref_stream(first, temperature=1.0, seed=777, top_n=5, token_ids=tids, **filt)
        e = torch.cat(ext_rows)[:first].numpy()
        ids_eq, lp_d, tid_d = 0, [], []
        for i in range(first):
            ref_top = sg.top_logprobs[i]
            ids_eq += [t[0] for t in ref_top] == e[i, 0:5].tolist()
            lp_d += [abs(a - t[1]) for a, t in zip(e[i, 32:37].view(np.float32).tolist(), ref_top)]
            tid_d += [abs(a - t[0]) for a, t in zip(e[i, 96:99].view(np.float32).tolist(),
                                                     sg.token_ids_logprobs[i])]
        # The verify rows run the four-row kernels (other summation orders than the 1-row ones; the
        # states drift by bf16 rounding, see the greedy KV / conv checks): the lists match at the noise
        # level of SGLang's own decode vs its prefill (top-5 ids equal ~83%, |d logprob| mean
        # 0.12-0.16). The exact per-row equality with the 1-row sampler is sgl_m4_tp2_test's.
        check(f"extended rounds: top-5 / token-id log-probabilities of {first} tokens vs the 1-row "
              "stream's at the decode-noise level (ids equal >= 60%, |d logprob| mean < 0.2)",
              ids_eq >= 0.6 * first and np.mean(lp_d) < 0.2 and np.mean(tid_d) < 0.2,
              f"(ids equal {ids_eq}/{first}, top |d| max {max(lp_d):.4f} mean {np.mean(lp_d):.4f}, "
              f"token-id |d| max {max(tid_d):.4f} mean {np.mean(tid_d):.4f})")

    # 4. fixed acceptance (AL = 3) and timing
    restore()
    got, acc = run_rounds(60, force_accept=2)
    check("fixed acceptance 2: every round emits 3 tokens", all(a == 3 for a in acc), f"{acc[:8]}")

    def hot_us(graph, reps=50):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        graph.replay()
        torch.cuda.synchronize()
        dist.barrier()
        e0.record()
        for _ in range(reps):
            graph.replay()
        e1.record()
        torch.cuda.synchronize()
        t = torch.tensor([e0.elapsed_time(e1) * 1e3 / reps], device=dev)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        return t.item()

    restore()
    mtp.set_request(req=REQ, slot=SLOT, base=P, v=v, d1=d1, force_accept=2)
    us = hot_us(mtp.graph)
    restore()
    sg._write_record([v, P, REQ, SLOT, 0, 1 << 20, 0] + [0] * 25)
    step_us = hot_us(sg.graph)
    if rank == 0:
        print(f"[mtp] hot in-graph at L ~ {P}: round {us:.1f} us at fixed AL 3 = {us / 3:.1f} us/token; "
              f"1-row step {step_us:.1f} us ({step_us / (us / 3):.2f}x)", flush=True)

    dist.barrier()
    if rank == 0:
        print(f"[mtp] {'PASS' if not fails else 'FAIL: ' + ', '.join(fails)}", flush=True)
    rig.finish()
    if fails:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
