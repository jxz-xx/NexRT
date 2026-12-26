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

"""TP=2 unit tests of the four-row (M=4 verify) kernels with a cross-rank reduce: the GDN and
attention output projections and the MoE (router, L1, L2), on random weights that differ per rank,
against torch references built from both ranks' inputs (all-gathered); plus hot in-graph times.

  torchrun --standalone --nproc_per_node=2 -m nexrt.models.qwen3_5_35b_a3b.tests.sgl_m4_tp2_test
"""

import ctypes

import torch
import torch.distributed as dist

from nexrt.models.qwen3_5_35b_a3b.bf16_blocks import LlInbox, _lib
from nexrt.models.qwen3_5_35b_a3b.tests import rig
from nexrt.models.qwen3_5_35b_a3b.tests.sgl_m4_kernels_test import (
    EPS,
    _p,
    _sp,
    graph_us,
    rms_norm_ref,
    ulp_close,
)

CI, CF, VP, CLL = ctypes.c_int, ctypes.c_float, ctypes.c_void_p, ctypes.c_longlong
bf = torch.bfloat16
FAILS = []


def check(rank, name, ok, detail=""):
    flag = torch.tensor([1 if ok else 0], device="cuda")
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    ok = bool(flag.item())
    if rank == 0:
        print(f"[m4tp] {name}: {'ok' if ok else 'FAIL'} {detail}", flush=True)
    if not ok:
        FAILS.append(name)


def gather(t):
    out = [torch.empty_like(t) for _ in range(dist.get_world_size())]
    dist.all_gather(out, t.contiguous())
    return out


def reduce_ref(partials, resid):
    """sum over ranks in rank order of bf16 partials, rounded to bf16, then the residual add."""
    s = partials[0].float()
    for p in partials[1:]:
        s = s + p.float()
    return (resid.float() + s.to(bf).float()).to(bf)


def main():
    rank, world, dev = rig.init()
    g = torch.Generator(device=dev).manual_seed(10 + rank)  # per-rank weights
    gs = torch.Generator(device=dev).manual_seed(99)  # shared inputs

    def rnd(*shape, scale=1.0, dtype=bf, gen=None):
        return (torch.randn(*shape, device=dev, generator=gen or g) * scale).to(dtype)

    # ---------------------------------------------------------------- o_proj (GDN, attention)
    gl = _lib("linear_attn", "qwen3_5_35b_a3b_sgl_m4_gdn_ctypes", hopper=True)
    gl.Qwen35A3bSglM4OProjInboxBytes.restype = CLL
    gop = gl.Qwen35A3bSglM4GdnOProjLaunch
    gop.argtypes = [VP] * 7 + [CI, CI, VP, CI, VP]
    gop.restype = CI
    al = _lib("full_attn", "qwen3_5_35b_a3b_sgl_m4_attn_ctypes", hopper=True, link_cuda=True)
    aop = al.Qwen35A3bSglM4AttnOProjLaunch
    aop.argtypes = [VP] * 6 + [CI, CI, VP, CI, VP]
    aop.restype = CI
    inbox = LlInbox(gl.Qwen35A3bSglM4OProjInboxBytes(), dev)
    status = torch.zeros(1, dtype=torch.int32, device=dev)

    rec = rnd(4, 16, 128, scale=1.0)
    z = rnd(4, 2048, scale=1.0)
    nw = rnd(128, scale=0.5)
    W = rnd(2048, 2048, scale=0.02)
    x0 = rnd(4, 2048, scale=1.0, gen=gs)
    x = x0.clone()

    def run_gdn():
        assert gop(_p(rec), _p(z), _p(nw), _p(W), _p(inbox.peers), _p(status), _p(inbox.ctr), rank,
                   world, _p(x), 1, _sp()) == 0

    run_gdn()
    torch.cuda.synchronize()
    o = rec.float().view(4, 16, 128)
    rms = torch.rsqrt((o * o).sum(-1, keepdim=True) / 128 + 1e-6)
    normed = (o * rms).to(bf).float()
    weighted = (nw.float() * normed).to(bf).float()
    zf = z.float().view(4, 16, 128)
    xe = (weighted * (zf * torch.sigmoid(zf))).to(bf).view(4, 2048)
    part = (xe.float() @ W.float().t()).to(bf)
    ref = reduce_ref(gather(part), x0)
    eq, mx = ulp_close(x, ref)
    check(rank, "gdn o_proj: reduce + residual == torch (both ranks)", eq > 0.99 and mx <= 1.0
          and int(status.item()) == 0, f"equal {eq:.5f}, max {mx:.2f} ulp")
    us = graph_us(run_gdn)
    if rank == 0:
        print(f"[m4tp] gdn o_proj: {us:.1f} us hot (8 MiB + LL)", flush=True)

    ctx, gate = rnd(4, 2048, scale=1.0), rnd(4, 2048, scale=2.0)
    x = x0.clone()

    def run_attn():
        assert aop(_p(ctx), _p(gate), _p(W), _p(inbox.peers), _p(status), _p(inbox.ctr), rank, world,
                   _p(x), 1, _sp()) == 0

    run_attn()
    torch.cuda.synchronize()
    xe = (ctx.float() * torch.sigmoid(gate.float()).to(bf).float()).to(bf)
    part = (xe.float() @ W.float().t()).to(bf)
    ref = reduce_ref(gather(part), x0)
    eq, mx = ulp_close(x, ref)
    check(rank, "attn o_proj: reduce + residual == torch", eq > 0.99 and mx <= 1.0
          and int(status.item()) == 0, f"equal {eq:.5f}, max {mx:.2f} ulp")

    # ---------------------------------------------------------------- MoE
    ml = _lib("moe", "qwen3_5_35b_a3b_sgl_m4_moe_ctypes", hopper=True)
    ml.Qwen35A3bSglM4MoeInboxBytes.restype = CLL
    router = ml.Qwen35A3bSglM4RouterLaunch
    router.argtypes = [VP] * 9 + [CI, CF, CI, VP]
    router.restype = CI
    l1 = ml.Qwen35A3bSglM4MoeL1Launch
    l1.argtypes = [VP] * 5 + [CI, VP]
    l1.restype = CI
    ml.Qwen35A3bSglM4MoePlanBytes.restype = CI
    plan = torch.zeros(ml.Qwen35A3bSglM4MoePlanBytes(), dtype=torch.uint8, device=dev)
    arrive = torch.zeros(1, dtype=torch.int32, device=dev)
    l2 = ml.Qwen35A3bSglM4MoeL2Launch
    l2.argtypes = [VP] * 7 + [CI, CI, VP, CI, VP]
    l2.restype = CI
    minbox = LlInbox(ml.Qwen35A3bSglM4MoeInboxBytes(), dev)
    pnw = rnd(2048, scale=0.1, gen=gs)
    gate_w = rnd(256, 2048, scale=0.05, gen=gs)  # replicated in SGLang
    sgate_w = rnd(1, 2048, scale=0.05, gen=gs)
    w13 = rnd(256, 512, 2048, scale=0.02)
    sw13 = rnd(512, 2048, scale=0.02)
    w2 = rnd(256, 2048, 256, scale=0.02)
    sw2 = rnd(2048, 256, scale=0.02)
    logits = torch.zeros(4, 264, dtype=bf, device=dev)
    xn = torch.empty(4, 2048, dtype=bf, device=dev)
    h = torch.full((4, 9, 256), float("nan"), device=dev)
    routed = torch.full((4, 40, 8), -1, dtype=torch.int32, device=dev)
    x = x0.clone()

    def run_moe():
        assert router(_p(x), _p(pnw), _p(gate_w), _p(sgate_w), _p(logits), _p(xn), _p(plan),
                      _p(arrive), _p(routed[:, 3]), 40 * 8, CF(EPS), 1, _sp()) == 0
        assert l1(_p(plan), _p(xn), _p(w13), _p(sw13), _p(h), 1, _sp()) == 0
        assert l2(_p(plan), _p(h), _p(w2), _p(sw2), _p(minbox.peers), _p(status), _p(minbox.ctr),
                  rank, world, _p(x), 1, _sp()) == 0

    run_moe()
    torch.cuda.synchronize()
    xn_ref = rms_norm_ref(x0, pnw)
    eq, mx = ulp_close(xn, xn_ref)
    lref = (xn.float() @ torch.cat([gate_w, sgate_w]).float().t()).to(bf)
    eq2, mx2 = ulp_close(logits[:, :257], lref)
    check(rank, "moe router: xn + logits == torch", min(eq, eq2) > 0.99 and max(mx, mx2) <= 1.0,
          f"equal {min(eq, eq2):.5f}, max {max(mx, mx2):.2f} ulp")
    # reference from the kernel's logits: top-8 by (score, lower id), softmax weights
    lg = logits[:, :256].float()
    ids = torch.stack([torch.tensor(sorted(range(256), key=lambda e: (-lg[n, e].item(), e))[:8])
                       for n in range(4)]).to(dev)
    check(rank, "moe router: R3 record == top-8 of the logits", torch.equal(routed[:, 3].long(), ids))
    sel = torch.gather(lg, 1, ids)
    tw = torch.softmax(sel, -1)
    xf = xn.float()
    hs = torch.empty(4, 9, 256, device=dev)
    for n in range(4):
        for k in range(8):
            gu = w13[ids[n, k]].float() @ xf[n]
            hs[n, k] = torch.nn.functional.silu(gu[:256]) * gu[256:]
        gu = sw13.float() @ xf[n]
        hs[n, 8] = (torch.nn.functional.silu(gu[:256]) * gu[256:]
                    * torch.sigmoid(logits[n, 256].float()))
    herr = ((h - hs).abs().max() / hs.abs().max()).item()
    check(rank, "moe L1: h == torch", herr < 1e-3, f"max rel {herr:.2e}")
    y = torch.empty(4, 2048, device=dev)
    for n in range(4):
        acc = torch.zeros(2048, device=dev)
        for k in range(8):
            acc = acc + tw[n, k] * (w2[ids[n, k]].float() @ h[n, k])
        y[n] = acc + sw2.float() @ h[n, 8]
    ref = reduce_ref(gather(y.to(bf)), x0)
    eq, mx = ulp_close(x, ref)
    check(rank, "moe L2: reduce + residual == torch (on the kernel's h)", eq > 0.98 and mx <= 1.0
          and int(status.item()) == 0, f"equal {eq:.5f}, max {mx:.2f} ulp")
    us = graph_us(run_moe)
    nu = len(set(ids.flatten().tolist()))
    if rank == 0:
        print(f"[m4tp] moe (router + L1 + L2, {nu} distinct experts): {us:.1f} us hot "
              f"({(nu + 1) * 3 + 1} MiB of weights)", flush=True)

    # ---------------------------------------------------------------- verify sampler
    vl = _lib("head", "qwen3_5_35b_a3b_sgl_m4_verify_ctypes")
    vl.Qwen35A3bSglM4VerifyInboxBytes.restype = CLL
    vl.Qwen35A3bSglM4VerifyPartFloats.restype = CI
    ver = vl.Qwen35A3bSglM4VerifyLaunch
    ver.argtypes = [VP] * 6 + [CI, CI, VP]
    ver.restype = CI
    vinbox = LlInbox(vl.Qwen35A3bSglM4VerifyInboxBytes(), dev)
    part = torch.zeros(vl.Qwen35A3bSglM4VerifyPartFloats(), device=dev)
    arr = torch.zeros(1, dtype=torch.int32, device=dev)
    vctr = torch.zeros(1, dtype=torch.int32, device=dev)
    ROWS_V = 124160
    lg = (torch.randn(4, ROWS_V, device=dev, generator=g) * 3).to(torch.bfloat16).float()
    full = torch.cat(gather(lg), dim=1)  # [4, vocab]
    am = full.argmax(-1)  # the greedy target tokens
    import random

    random.seed(5)
    for case, (drafts, force, temp) in enumerate([
        ([am[0].item(), am[1].item(), 7], -1, 0.0),          # accepts 2 drafts -> A = 3
        ([am[0].item(), am[1].item(), am[2].item()], -1, 0.0),  # all -> A = 4
        ([5, 6, 7], -1, 0.0),                                 # none -> A = 1
        ([5, 6, 7], 2, 0.0),                                  # forced: A = 3, predict = drafts + bonus
        ([5, am[1].item(), 7], 1, 1.0),                       # forced 1 at T = 1
    ]):
        rec = torch.zeros(64, dtype=torch.int32, device=dev)
        rec[2] = 1000  # L
        rec[4:8] = torch.tensor([11] + drafts, dtype=torch.int32)
        rec[11] = force
        rec[16] = torch.tensor([temp], dtype=torch.float32).view(torch.int32)[0]
        rec[17], rec[18] = 1234, 0
        rec[19], rec[9] = 256, -1
        assert ver(_p(lg), _p(rec), _p(part), _p(arr), _p(vinbox.peers), _p(vctr), rank, 1, _sp()) == 0
        torch.cuda.synchronize()
        r = rec.cpu()
        A = int(r[8])
        pred = r[12:16].tolist()
        lse = torch.logsumexp(full.double(), -1)
        if force < 0:
            expA = 1
            while expA < 4 and am[expA - 1].item() == drafts[expA - 1]:
                expA += 1
            exp_pred = [am[j].item() for j in range(expA)] + [0] * (4 - expA)
        else:
            expA = force + 1
            exp_pred = drafts[:force] + [None] + [0] * (4 - expA)
        ok = A == expA and all(e is None or e == p_ for e, p_ in zip(exp_pred, pred)) and int(r[3]) == 0
        lp_ok = True
        for j in range(A):
            if exp_pred[j] is None:
                continue
            ref_lp = (full[j, pred[j]].double() / (temp if temp > 0 else 1.0)
                      - torch.logsumexp(full[j].double() / (temp if temp > 0 else 1.0), -1)).item()
            got_lp = torch.tensor([int(r[20 + j])], dtype=torch.int32).view(torch.float32).item()
            lp_ok &= abs(got_lp - ref_lp) < 1e-3
        check(rank, f"verify case {case}: A {A}, predict {pred[:A]}, log-probabilities", ok and lp_ok,
              f"(expected A {expA})")
    rec[11] = 2
    rec[16] = 0

    def run_ver():
        assert ver(_p(lg), _p(rec), _p(part), _p(arr), _p(vinbox.peers), _p(vctr), rank, 1, _sp()) == 0

    us = graph_us(run_ver)
    if rank == 0:
        print(f"[m4tp] verify sampler: {us:.1f} us hot (4 x 124160 logits)", flush=True)

    # ---------------------------------------------------------------- extended verify rounds
    # (filters / top-N / token-id log-probabilities): the plain verify leaves, the 1-row extended
    # sampler draws each row from its record, the acceptance kernel decides; against the same
    # sampler run standalone per row (the 1-row stream's draws).
    sl = _lib("head", "qwen3_5_35b_a3b_sgl_sampler_ctypes")
    for f in ("PartWords", "SampWords", "ExtWords", "OutExtWords"):
        getattr(sl, f"Qwen35A3bSglSample{f}").restype = CI
    sl.Qwen35A3bSglSampleInboxBytes.restype = CLL
    samp_fn = sl.Qwen35A3bSglSampleLaunch
    samp_fn.argtypes = [VP] * 4 + [CI] + [VP] * 4 + [CI] + [VP] * 4
    samp_fn.restype = CI
    acc_fn = vl.Qwen35A3bSglM4ExtAcceptLaunch
    acc_fn.argtypes = [VP, VP, CI, VP]
    acc_fn.restype = CI
    i32 = torch.int32
    s_part = torch.zeros(sl.Qwen35A3bSglSamplePartWords(), device=dev)
    s_arr = torch.zeros(1, dtype=i32, device=dev)
    s_ctr = torch.zeros(1, dtype=i32, device=dev)
    s_inbox = LlInbox(sl.Qwen35A3bSglSampleInboxBytes(), dev)
    s_ext = torch.zeros(sl.Qwen35A3bSglSampleExtWords(), dtype=i32, device=dev)
    oxw = sl.Qwen35A3bSglSampleOutExtWords()
    samp = torch.zeros(sl.Qwen35A3bSglSampleSampWords(), dtype=i32, device=dev)
    rows = torch.zeros(4, 32, dtype=i32, device=dev)
    vtok = torch.zeros(4, dtype=i32, device=dev)
    vlp = torch.zeros(4, dtype=torch.float32, device=dev)
    vox = torch.zeros(4, oxw, dtype=i32, device=dev)

    def fbits(x):
        return int(torch.tensor([x], dtype=torch.float32).view(i32)[0])

    def samp_words(top_k=0, top_p=1.0, min_p=0.0, top_n=0, tids=(), front_cap=0):
        w = [0] * samp.numel()
        w[0], w[1], w[2], w[3], w[4], w[5] = top_k, fbits(top_p), fbits(min_p), top_n, len(tids), front_cap
        for q, t in enumerate(tids):
            w[8 + q] = t
        return torch.tensor(w, dtype=i32, device=dev)

    def row_records(L, temp, seed, extended):  # common/sgl_m4_round.cuh m4_row_record_word
        r = torch.zeros(4, 32, dtype=i32)
        for j in range(4):
            r[j, 1], r[j, 4], r[j, 5] = L + j, 0 if extended else 1, 1
            r[j, 8], r[j, 9], r[j, 10] = fbits(temp), seed, 0
        return r.to(dev)

    def round_launches(lgx, recx):
        assert ver(_p(lgx), _p(recx), _p(part), _p(arr), _p(vinbox.peers), _p(vctr), rank, 1, _sp()) == 0
        for j in range(4):
            assert samp_fn(VP(lgx.data_ptr() + j * ROWS_V * 4), _p(rows[j]), _p(vtok[j:]), _p(vlp[j:]), 1,
                           _p(s_part), _p(s_arr), _p(s_inbox.peers), _p(s_ctr), rank, _p(samp), _p(s_ext),
                           _p(vox[j]), _sp()) == 0
        assert acc_fn(_p(recx), _p(rows), 1, _sp()) == 0

    def reference(lgx, L, temp, seed, sw):
        """Each row drawn standalone by the 1-row sampler: (tokens or None if declined, lp, olp, ext)."""
        samp.copy_(sw)
        toks, lps, olps, exts = [], [], [], []
        for j in range(4):
            rr = row_records(L, temp, seed, True)[j].clone()
            ot = torch.zeros(1, dtype=i32, device=dev)
            ol = torch.zeros(1, dtype=torch.float32, device=dev)
            ox = torch.zeros(1, oxw, dtype=i32, device=dev)
            assert samp_fn(VP(lgx.data_ptr() + j * ROWS_V * 4), _p(rr), _p(ot), _p(ol), 1, _p(s_part),
                           _p(s_arr), _p(s_inbox.peers), _p(s_ctr), rank, _p(samp), _p(s_ext), _p(ox),
                           _sp()) == 0
            torch.cuda.synchronize()
            rc = rr.cpu()
            drawn = int(rc[6]) == 1 and int(rc[7]) == 0 and int(rc[30]) == 0
            toks.append(int(rc[0]) if drawn else None)
            lps.append(int(rc[28]))
            olps.append(int(rc[29]))
            exts.append(ox[0].clone())
        return toks, lps, olps, exts

    # row 0: one finite logit per sampler CTA chunk (970 rows), 64 apart and exact in bf16 (rank 1 below
    # rank 0), -inf elsewhere: every CTA, rank and global front holds 1 token, so a front capacity of 1
    # suffices for row 0 and not for the random rows
    lg_peak = lg.clone()
    lg_peak[0] = float("-inf")
    for c in range(128):
        lg_peak[0, c * 970] = -64.0 * c - 8192.0 * rank
    L0, seed0 = 1000, 77
    xcases = [  # (name, logits, temperature, sampling block, drafts rule, expected status bit)
        ("top-p 0.9 + top-k 20, 2 drafts match", lg, 1.0, dict(top_k=20, top_p=0.9), 2, 0),
        ("min-p 0.05 + top-5 + 3 token ids, all match", lg, 1.0, dict(min_p=0.05, top_n=5, tids=(3, 70000, 200001)), 3, 0),
        ("greedy + top-8 log-probabilities, none match", lg, 0.0, dict(top_n=8), 0, 0),
        ("row 1 declines (front cap 1): A stops before it", lg_peak, 1.0, dict(top_p=0.9, front_cap=1), 3, 0),
        ("row 0 declines (front cap 1): the round fails", lg, 1.0, dict(top_p=0.9, front_cap=1), 3, 16),
    ]
    def used_words(sp):  # the out_ext words a request reads (the sampler leaves the others as they were)
        n, q = sp.get("top_n", 0), len(sp.get("tids", ()))
        return [w for b in (0, 32, 64) for w in range(b, b + n)] + [w for b in (96, 128) for w in range(b, b + q)]

    for name, lgx, temp, sp, n_match, exp_bit in xcases:
        sw = samp_words(**sp)
        uw = torch.tensor(used_words(sp), dtype=torch.long, device=dev)
        toks, lps, olps, exts = reference(lgx, L0, temp, seed0, sw)
        drafts = []
        for j in range(3):  # d_{j+1} = the row-j draw for the first n_match rows, then a miss
            t = toks[j] if toks[j] is not None else 5
            drafts.append(t if j < n_match else (t + 1) % 1000)
        recx = torch.zeros(64, dtype=i32, device=dev)
        recx[2], recx[3] = L0, 0
        recx[4:8] = torch.tensor([11] + drafts, dtype=i32)
        recx[11], recx[16], recx[17], recx[18] = -1, fbits(temp), seed0, 0
        recx[19], recx[9], recx[30] = 256, -1, 1
        samp.copy_(sw)
        rows.copy_(row_records(L0, temp, seed0, True))
        round_launches(lgx, recx)
        torch.cuda.synchronize()
        r = recx.cpu()
        A, st = int(r[8]), int(r[3])
        expA = 1
        while expA < 4 and toks[expA] is not None and toks[expA - 1] == drafts[expA - 1]:
            expA += 1
        why = []
        if exp_bit:
            ok = bool(st & exp_bit)
        else:
            ok = st == 0 and A == expA
            for j in range(A):
                if int(r[12 + j]) != toks[j]:
                    why.append(f"token {j}")
                if int(r[20 + j]) != lps[j] or int(r[24 + j]) != olps[j]:
                    why.append(f"logprob {j}: {int(r[20 + j])} {int(r[24 + j])} vs {lps[j]} {olps[j]}")
                if not torch.equal(vox[j][uw], exts[j][uw]):
                    nd = uw[(vox[j][uw] != exts[j][uw])].tolist()
                    why.append(f"ext row {j} words {nd[:6]}")
            ok &= not why
        check(rank, f"extended verify: {name}: A {A} status {st}", ok,
              f"(expected A {expA}, tokens {toks}) {'; '.join(why)}")
    # a plain round through the same launch sequence: the extended steps stay no-ops
    rec_plain = torch.zeros(64, dtype=i32, device=dev)
    rec_plain[2], rec_plain[4:8] = 1000, torch.tensor([11, am[0].item(), am[1].item(), 7], dtype=i32)
    rec_plain[11], rec_plain[17], rec_plain[19], rec_plain[9] = -1, 1234, 256, -1
    rows.copy_(row_records(1000, 0.0, 1234, False))
    vox.zero_()
    round_launches(lg, rec_plain)
    torch.cuda.synchronize()
    r = rec_plain.cpu()
    check(rank, "plain round through the extended launch sequence", int(r[8]) == 3 and int(r[3]) == 0
          and r[12:15].tolist() == [am[0].item(), am[1].item(), am[2].item()]
          and int(vox.abs().sum()) == 0 and int(rows[:, 6].sum()) == 0, f"(A {int(r[8])})")

    def run_plain_seq():
        round_launches(lg, rec_plain)

    us_seq = graph_us(run_plain_seq)
    samp.copy_(samp_words(top_k=20, top_p=0.9))
    rec_ext = torch.zeros(64, dtype=i32, device=dev)
    rec_ext[2], rec_ext[4:8] = 1000, torch.tensor([11, 5, 6, 7], dtype=i32)
    rec_ext[11], rec_ext[16], rec_ext[17], rec_ext[19], rec_ext[9], rec_ext[30] = -1, fbits(1.0), 9, 256, -1, 1
    rows_ext = row_records(1000, 1.0, 9, True)

    def run_ext_seq():
        rows.copy_(rows_ext)
        round_launches(lg, rec_ext)

    us_ext = graph_us(run_ext_seq)
    if rank == 0:
        print(f"[m4tp] plain verify + 4 no-op row samplers + no-op acceptance: {us_seq:.1f} us hot "
              f"(plain verify alone {us:.1f}); extended (top-k 20 + top-p 0.9) round sampling: "
              f"{us_ext:.1f} us hot", flush=True)

    dist.barrier()
    if rank == 0:
        print(f"[m4tp] {'PASS' if not FAILS else 'FAIL: ' + ', '.join(FAILS)}", flush=True)
    rig.finish()
    if FAILS:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
