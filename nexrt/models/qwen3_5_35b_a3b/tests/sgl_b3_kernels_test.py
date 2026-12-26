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

"""The bs=3 kernels, one GPU, synthetic inputs (no weights):

1. SglBmAttn<3> (packed split attention) vs an fp32 torch reference, per request and head, over
   length triples that exercise the split assignment (1 key, 64-key boundaries, short requests next
   to long ones, empty splits, three 252K contexts); scattered KV rows (page 1, SGLang's worst
   case). Error measure: max |out - ref| / max |ref| per request; the 1-row kernel (sgl_attn_gather)
   on the same request is printed next to it.
2. SglBmGdnCore<3> vs the 1-row recurrence (sgl_linear_recurrent) on each request: outputs and the
   updated states bitwise; a done row writes no state.
3. SglBmNormRope<3> vs the 1-row q/k norm-RoPE on each request: q rows and the keys in the pool
   bitwise; a done row leaves its key alone.
4. The three-row kernels vs the 1-row kernels on each request, bitwise: the GDN front (qkv / z /
   beta / g and the conv-state pool), the attention QKV (q / gate rows and the KV pool rows), the
   router gate (logits; the normed rows vs bf16(x * rms * (1 + w))), the MoE L1 on the router's
   outputs (h, for unrelated, partly shared and identical routes), the MoE L2 (num_ranks = 1) vs the
   1-row L2 for request 0 and the requests sharing no expert with an earlier one, the GDN and
   attention o_proj (num_ranks = 1: the residual rows, row 3 untouched); the MoE L2 against a
   float64 reference.

python3 -m nexrt.models.qwen3_5_35b_a3b.tests.sgl_b3_kernels_test
"""

import ctypes
import math

import torch

from nexrt.models.qwen3_5_35b_a3b.bf16_blocks import CLL, _lib, rope_tables

dev = torch.device("cuda", 0)
VP = ctypes.c_void_p
CF = ctypes.c_float
CI = ctypes.c_int
STEP_WORDS = 32
W_TOKEN, W_POS, W_REQ, W_MAMBA, W_DONE = 0, 1, 2, 3, 4
B = 3
fails = []


def check(name, ok, detail=""):
    print(f"[b3-kernels] {name}: {'ok' if ok else 'FAIL'} {detail}", flush=True)
    if not ok:
        fails.append(name)


def p(t):
    return VP(t.data_ptr())


def records(rows):
    """int32 [4][32] records: rows (pos, req, slot, done) for rows 0..2; row 3 dead."""
    r = torch.zeros(4, STEP_WORDS, dtype=torch.int32)
    r[:, W_DONE] = 1
    for n, (pos, req, slot, done) in enumerate(rows):
        r[n, W_POS], r[n, W_REQ], r[n, W_MAMBA], r[n, W_DONE] = pos, req, slot, done
    return r.to(dev)


def step_record(pos, req, slot, done=0):
    r = torch.zeros(STEP_WORDS, dtype=torch.int32)
    r[W_POS], r[W_REQ], r[W_MAMBA], r[W_DONE] = pos, req, slot, done
    return r.to(dev)


def rnd(*shape, scale=1.0, g=None, dtype=torch.bfloat16):
    return (torch.randn(*shape, generator=g, device=dev) * scale).to(dtype)


def attention_test():
    b3 = _lib("full_attn", "qwen3_5_35b_a3b_sgl_bm_attn_ctypes", hopper=True, link_cuda=True)
    b3.Qwen35A3bSglBmAttnLaunch.restype = CI
    b3.Qwen35A3bSglBmAttnSplits.restype = CI
    one = _lib("full_attn", "qwen3_5_35b_a3b_sgl_attn_gather_ctypes", hopper=True, link_cuda=True)
    one.Qwen35A3bSglAttnGatherLaunch.restype = CI
    splits = b3.Qwen35A3bSglBmAttnSplits()
    triples = [
        (1, 1, 1),
        (1, 64, 65),
        (65, 63, 64),
        (2048, 2048, 2048),
        (8192, 1, 3),
        (3, 100000, 7),
        (131072, 4097, 1),
        (1, 258048, 258048),
        (40000, 40000, 40000),
        (258048, 258048, 258048),
    ]
    rows = max(sum(t) for t in triples) + 1
    g = torch.Generator(device=dev).manual_seed(11)
    kbuf = (torch.randn(rows, 1, 256, generator=g, device=dev) * 0.5).to(torch.bfloat16)
    vbuf = torch.randn(rows, 1, 256, generator=g, device=dev).to(torch.bfloat16)
    ws_m = torch.zeros(splits * 8, device=dev)
    ws_l = torch.zeros(splits * 8, device=dev)
    ws_acc = torch.zeros(splits * 8 * 256, dtype=torch.bfloat16, device=dev)
    ctr = torch.zeros(1, dtype=torch.int32, device=dev)
    ctr1 = torch.zeros(1, dtype=torch.int32, device=dev)
    status = torch.zeros(1, dtype=torch.int32, device=dev)
    ws1 = [
        torch.zeros(132 * 8, device=dev),
        torch.zeros(132 * 8, device=dev),
        torch.zeros(132 * 8 * 256, dtype=torch.bfloat16, device=dev),
    ]
    stream = VP(torch.cuda.current_stream().cuda_stream)
    for lens in triples:
        perm = (torch.randperm(rows - 1, generator=g, device=dev)[: sum(lens)] + 1).to(torch.int32)
        stride = max(lens)
        rt = torch.zeros(B + 1, stride, dtype=torch.int32, device=dev)
        o = 0
        for n, S in enumerate(lens):
            rt[n + 1, :S] = perm[o : o + S]
            o += S
        q = (torch.randn(8 * B, 256, generator=g, device=dev) * 2.0).to(torch.bfloat16)
        ctx = torch.zeros(4, 2048, dtype=torch.bfloat16, device=dev)
        rec = records([(S - 1, n + 1, 0, 0) for n, S in enumerate(lens)])
        rc = b3.Qwen35A3bSglBmAttnLaunch(
            3,
            p(q),
            p(kbuf),
            p(vbuf),
            p(rec),
            p(rt),
            CLL(stride),
            p(ws_m),
            p(ws_l),
            p(ws_acc),
            p(ctx),
            p(ctr),
            p(status),
            0,
            stream,
        )
        torch.cuda.synchronize()
        assert rc == 0, rc
        for n, S in enumerate(lens):
            req = n + 1
            idx = rt[req, :S].long()
            K = kbuf[idx, 0].float()  # [S, 256]
            V = vbuf[idx, 0].float()
            qq = q[8 * n : 8 * n + 8].float()  # [8, 256]
            w = torch.softmax(qq @ K.T / 16.0, dim=-1)
            ref = w @ V  # [8, 256]
            got = ctx[n].view(8, 256).float()
            err = ((got - ref).abs().max() / ref.abs().max()).item()
            # the 1-row kernel on the same request
            sr = step_record(S - 1, req, 0)
            o1 = torch.zeros(8, 256, dtype=torch.bfloat16, device=dev)
            qn = q[8 * n : 8 * n + 8].contiguous()
            rc1 = one.Qwen35A3bSglAttnGatherLaunch(
                p(qn),
                p(kbuf),
                p(vbuf),
                p(sr),
                p(rt),
                CLL(stride),
                p(ws1[0]),
                p(ws1[1]),
                p(ws1[2]),
                p(o1),
                p(ctr1),
                stream,
            )
            torch.cuda.synchronize()
            assert rc1 == 0, rc1
            err1 = ((o1.float() - ref).abs().max() / ref.abs().max()).item()
            check(
                f"attention {lens} request {n}",
                err < 2e-2 and math.isfinite(err),
                f"rel err {err:.2e} (1-row kernel {err1:.2e})",
            )
    check("attention status word clean", int(status[0]) == 0)


def gdn_core_test():
    b3 = _lib("linear_attn", "qwen3_5_35b_a3b_sgl_bm_gdn_ctypes", hopper=True)
    b3.Qwen35A3bSglBmGdnCoreLaunch.restype = CI
    one = _lib("linear_attn", "qwen3_5_35b_a3b_sgl_linear_recurrent_ctypes")
    one.Qwen35A3bSglLinearRecurrentLaunch.restype = CI
    g = torch.Generator(device=dev).manual_seed(5)
    slots = 7
    temporal = torch.randn(slots, 16, 128, 128, generator=g, device=dev) * 0.1
    qkv = torch.randn(B, 4096, generator=g, device=dev).to(torch.bfloat16)
    beta = torch.rand(B, 16, generator=g, device=dev)
    gg = -torch.rand(B, 16, generator=g, device=dev)
    stream = VP(torch.cuda.current_stream().cuda_stream)
    for done2 in (0, 1):
        t_b3 = temporal.clone()
        out = torch.zeros(4, 2048, dtype=torch.bfloat16, device=dev)
        rows = ((2, 0), (5, 0), (6, done2))
        rec = records([(10 * (n + 1), n + 1, slot, done) for n, (slot, done) in enumerate(rows)])
        assert (
            b3.Qwen35A3bSglBmGdnCoreLaunch(
                3, p(qkv), p(beta), p(gg), p(t_b3), p(rec), p(out), 0, stream
            )
            == 0
        )
        t_one = temporal.clone()
        ok = True
        for n, (slot, done) in enumerate(rows):
            o1 = torch.zeros(16, 128, dtype=torch.bfloat16, device=dev)
            sr = step_record(0, 0, slot, done)
            qn, bn, gn = qkv[n].contiguous(), beta[n].contiguous(), gg[n].contiguous()
            assert (
                one.Qwen35A3bSglLinearRecurrentLaunch(
                    p(qn), p(bn), p(gn), p(t_one), p(sr), p(o1), stream
                )
                == 0
            )
            torch.cuda.synchronize()
            ok &= torch.equal(out[n].view(16, 128), o1)
        torch.cuda.synchronize()
        ok &= torch.equal(t_b3, t_one)
        check(
            f"GDN core == 1-row recurrence per request (row 2 done={done2}), outputs + states", ok
        )


def norm_rope_test():
    b3 = _lib("full_attn", "qwen3_5_35b_a3b_sgl_bm_attn_ctypes", hopper=True, link_cuda=True)
    b3.Qwen35A3bSglBmNormRopeLaunch.restype = CI
    one = _lib("full_attn", "qwen3_5_35b_a3b_sgl_norm_rope_ctypes")
    one.Qwen35A3bSglNormRopeQkLaunch.restype = CI
    g = torch.Generator(device=dev).manual_seed(9)
    cos, sin = rope_tables(dev)
    qn = (torch.randn(256, generator=g, device=dev) * 0.1).to(torch.bfloat16)
    kn = (torch.randn(256, generator=g, device=dev) * 0.1).to(torch.bfloat16)
    rows, stride = 16384, 3000
    rt = (torch.randperm(rows - 1, generator=g, device=dev)[: 4 * stride] + 1).to(torch.int32)
    rt = rt.view(4, stride).contiguous()
    stream = VP(torch.cuda.current_stream().cuda_stream)
    for done2 in (0, 1):
        kbuf = torch.randn(rows, 1, 256, generator=g, device=dev).to(torch.bfloat16)
        q_raw = torch.randn(4, 2048, generator=g, device=dev).to(torch.bfloat16)
        k_b3, q_b3 = kbuf.clone(), torch.zeros(8 * B, 256, dtype=torch.bfloat16, device=dev)
        rows3 = ((17, 1, 0), (2999, 2, 0), (1500, 3, done2))
        rec = records([(pos, req, 0, done) for pos, req, done in rows3])
        assert (
            b3.Qwen35A3bSglBmNormRopeLaunch(
                3,
                p(q_raw),
                p(k_b3),
                p(qn),
                p(kn),
                p(cos),
                p(sin),
                p(q_b3),
                p(rec),
                p(rt),
                CLL(stride),
                0,
                stream,
            )
            == 0
        )
        k_one = kbuf.clone()
        ok = True
        for n, (pos, req, done) in enumerate(rows3):
            q1 = torch.zeros(8, 256, dtype=torch.bfloat16, device=dev)
            sr = step_record(pos, req, 0, done)
            qr = q_raw[n].contiguous()
            assert (
                one.Qwen35A3bSglNormRopeQkLaunch(
                    p(qr),
                    p(k_one),
                    p(qn),
                    p(kn),
                    p(cos),
                    p(sin),
                    p(q1),
                    p(sr),
                    p(rt),
                    CLL(stride),
                    stream,
                )
                == 0
            )
            torch.cuda.synchronize()
            ok &= torch.equal(q_b3[8 * n : 8 * n + 8], q1)
        torch.cuda.synchronize()
        ok &= torch.equal(k_b3, k_one)
        check(f"norm-rope == 1-row kernel per request (row 2 done={done2}), q rows + pool keys", ok)


def projections_test():
    g = torch.Generator(device=dev).manual_seed(21)
    stream = VP(torch.cuda.current_stream().cuda_stream)
    b3g = _lib("linear_attn", "qwen3_5_35b_a3b_sgl_bm_gdn_ctypes", hopper=True)
    b3a = _lib("full_attn", "qwen3_5_35b_a3b_sgl_bm_attn_ctypes", hopper=True, link_cuda=True)
    b3m = _lib("moe", "qwen3_5_35b_a3b_sgl_b3_moe_ctypes", hopper=True)
    b3lo = _lib("linear_attn", "qwen3_5_35b_a3b_sgl_bm_linear_o_proj_ctypes")
    b3ao = _lib("full_attn", "qwen3_5_35b_a3b_sgl_bm_attn_o_proj_ctypes")
    f1 = _lib("linear_attn", "qwen3_5_35b_a3b_sgl_linear_front_ctypes")
    q1 = _lib("full_attn", "qwen3_5_35b_a3b_sgl_qkv_ctypes")
    m1 = _lib("moe", "qwen3_5_35b_a3b_sgl_moe_ctypes")
    lo1 = _lib("linear_attn", "qwen3_5_35b_a3b_bf16_linear_o_proj_ctypes")
    ao1 = _lib("full_attn", "qwen3_5_35b_a3b_bf16_attn_o_proj_ctypes")
    x4 = torch.zeros(4, 2048, dtype=torch.bfloat16, device=dev)
    x4[:B] = rnd(B, 2048, scale=3.0, g=g)
    norm_w = rnd(2048, scale=0.1, g=g)

    # GDN front
    qkv_w, z_w = rnd(4096, 2048, scale=0.02, g=g), rnd(2048, 2048, scale=0.02, g=g)
    b_w, a_w = rnd(16, 2048, scale=0.02, g=g), rnd(16, 2048, scale=0.02, g=g)
    a_log = torch.rand(16, generator=g, device=dev)
    dt_bias = rnd(16, scale=0.5, g=g)
    conv_w = rnd(4096, 1, 4, scale=0.5, g=g)
    pool = rnd(7, 4096, 3, g=g)
    slots = (2, 5, 6)
    rec = records([(10 * (n + 1), n + 1, s, 0) for n, s in enumerate(slots)])
    out = dict(
        qkv=torch.zeros(B, 4096, dtype=torch.bfloat16, device=dev),
        z=torch.zeros(4, 2048, dtype=torch.bfloat16, device=dev),
        beta=torch.zeros(B, 16, device=dev),
        g=torch.zeros(B, 16, device=dev),
    )
    p_b3 = pool.clone()
    b3g.Qwen35A3bSglBmGdnFrontLaunch.restype = CI
    assert (
        b3g.Qwen35A3bSglBmGdnFrontLaunch(
            3,
            p(x4),
            p(norm_w),
            p(qkv_w),
            p(z_w),
            p(b_w),
            p(a_w),
            p(a_log),
            p(dt_bias),
            p(conv_w),
            p(p_b3),
            p(rec),
            p(out["qkv"]),
            p(out["z"]),
            p(out["beta"]),
            p(out["g"]),
            CF(1e-6),
            0,
            stream,
        )
        == 0
    )
    p_one = pool.clone()
    ok = True
    for n, slot in enumerate(slots):
        o1 = dict(
            qkv=torch.zeros(4096, dtype=torch.bfloat16, device=dev),
            z=torch.zeros(2048, dtype=torch.bfloat16, device=dev),
            beta=torch.zeros(16, device=dev),
            g=torch.zeros(16, device=dev),
        )
        xr = x4[n].contiguous()
        assert (
            f1.Qwen35A3bSglLinearFrontLaunch(
                p(xr),
                p(norm_w),
                p(qkv_w),
                p(z_w),
                p(b_w),
                p(a_w),
                p(a_log),
                p(dt_bias),
                p(conv_w),
                p(p_one),
                p(step_record(0, 0, slot)),
                p(o1["qkv"]),
                p(o1["z"]),
                p(o1["beta"]),
                p(o1["g"]),
                0,
                stream,
            )
            == 0
        )
        torch.cuda.synchronize()
        ok &= torch.equal(out["qkv"][n], o1["qkv"]) and torch.equal(out["z"][n], o1["z"])
        ok &= torch.equal(out["beta"][n], o1["beta"]) and torch.equal(out["g"][n], o1["g"])
    torch.cuda.synchronize()
    ok &= torch.equal(p_b3, p_one) and not out["z"][B:].any()
    check("GDN front (three-row ring) == 1-row front per request, outputs + conv pool", ok)

    # attention QKV
    W = rnd(4608, 2048, scale=0.02, g=g)
    rows, stride = 8192, 2000
    rt = (torch.randperm(rows - 1, generator=g, device=dev)[: 4 * stride] + 1).to(torch.int32)
    rt = rt.view(4, stride).contiguous()
    kb, vb = rnd(rows, 1, 256, g=g), rnd(rows, 1, 256, g=g)
    pos_req = ((77, 1), (1999, 2), (5, 3))
    rec = records([(pos, req, 0, 0) for pos, req in pos_req])
    qo, go = (
        torch.zeros(4, 2048, dtype=torch.bfloat16, device=dev),
        torch.zeros(4, 2048, dtype=torch.bfloat16, device=dev),
    )
    kb3, vb3 = kb.clone(), vb.clone()
    b3a.Qwen35A3bSglBmAttnQkvLaunch.restype = CI
    assert (
        b3a.Qwen35A3bSglBmAttnQkvLaunch(
            3,
            p(x4),
            p(norm_w),
            p(W),
            p(qo),
            p(go),
            p(kb3),
            p(vb3),
            p(rec),
            p(rt),
            CLL(stride),
            CF(1e-6),
            0,
            stream,
        )
        == 0
    )
    kb1, vb1 = kb.clone(), vb.clone()
    ok = True
    for n, (pos, req) in enumerate(pos_req):
        q1o, g1o = (
            torch.zeros(2048, dtype=torch.bfloat16, device=dev),
            torch.zeros(2048, dtype=torch.bfloat16, device=dev),
        )
        xr = x4[n].contiguous()
        assert (
            q1.Qwen35A3bSglQkvLaunch(
                p(xr),
                p(norm_w),
                p(W),
                p(q1o),
                p(g1o),
                p(kb1),
                p(vb1),
                p(step_record(pos, req, 0)),
                p(rt),
                CLL(stride),
                CF(1e-6),
                0,
                stream,
            )
            == 0
        )
        torch.cuda.synchronize()
        ok &= torch.equal(qo[n], q1o) and torch.equal(go[n], g1o)
    torch.cuda.synchronize()
    ok &= torch.equal(kb3, kb1) and torch.equal(vb3, vb1)
    check("attention QKV (three-row ring) == 1-row QKV per request, q / gate + KV pool rows", ok)

    # router gate
    gate_w, sgate_w = rnd(256, 2048, scale=0.02, g=g), rnd(1, 2048, scale=0.02, g=g)
    m1.Qwen35A3bSglRouterGateLaunch.argtypes = [VP] * 5 + [VP, CF, VP, CLL, CI, VP]
    b3m.Qwen35A3bSglB3RouterGateLaunch.restype = CI

    def gate3(xm):
        lg = torch.zeros(B, 264, dtype=torch.bfloat16, device=dev)
        xn = torch.zeros(4, 2048, dtype=torch.bfloat16, device=dev)
        assert (
            b3m.Qwen35A3bSglB3RouterGateLaunch(
                p(xm),
                p(norm_w),
                p(gate_w),
                p(sgate_w),
                p(lg),
                p(xn),
                CF(1e-6),
                None,
                CLL(0),
                0,
                stream,
            )
            == 0
        )
        return lg, xn

    def gate1(xr):
        lg1 = torch.zeros(264, dtype=torch.bfloat16, device=dev)
        rms = torch.zeros(1, device=dev)
        assert (
            m1.Qwen35A3bSglRouterGateLaunch(
                p(xr),
                p(norm_w),
                p(gate_w),
                p(sgate_w),
                p(lg1),
                p(rms),
                CF(1e-6),
                None,
                CLL(0),
                0,
                stream,
            )
            == 0
        )
        return lg1, rms

    lg3, xn4 = gate3(x4)
    torch.cuda.synchronize()
    ok = True
    for n in range(B):
        xr = x4[n].contiguous()
        lg1, rms = gate1(xr)
        torch.cuda.synchronize()
        ok &= torch.equal(lg3[n, :257], lg1[:257])
        ref = (x4[n].float() * rms[0] * (1.0 + norm_w.float())).to(torch.bfloat16)
        ok &= torch.equal(xn4[n], ref)
    ok &= not xn4[B:].any()
    check(
        "router gate (three rows) == 1-row gate per request (logits), xn == bf16(x * rms * (1 + w))",
        ok,
    )

    # MoE L1 on the router's outputs: per request bitwise the 1-row L1 (h of the 8 routed slots and
    # the shared expert), for unrelated, partly shared and identical routes (CTAs serving later
    # requests too, the later requests' CTAs exiting); each case's overlaps are checked. Then the
    # MoE L2 (num_ranks = 1) on that h vs the 1-row L2 (bf16_moe) on the request's own: bitwise for
    # request 0 and every request whose experts no earlier request chose (U in request order: the
    # request's experts in its rank order, the 1-row order)
    w13 = rnd(256, 512, 2048, scale=0.02, g=g)
    sw13 = rnd(512, 2048, scale=0.02, g=g)
    w2 = rnd(256, 2048, 256, scale=0.02, g=g)
    sw2 = rnd(2048, 256, scale=0.02, g=g)
    res = rnd(4, 2048, g=g)
    inbox = torch.zeros(1 << 18, dtype=torch.int64, device=dev)
    peers = torch.full((8,), inbox.data_ptr(), dtype=torch.int64, device=dev)
    status = torch.zeros(1, dtype=torch.int32, device=dev)
    b3m.Qwen35A3bSglB3MoeL2Launch.argtypes = [VP] * 7 + [CI, CI, VP, CI, VP]
    b3m.Qwen35A3bSglB3MoeL2Launch.restype = CI
    l21 = _lib("moe", "qwen3_5_35b_a3b_bf16_moe_ctypes")
    l21.Qwen35A3bBf16MoeL2LlLaunch.argtypes = [VP] * 7 + [CI, CI, VP, CI, VP]
    l21.Qwen35A3bBf16MoeL2LlLaunch.restype = CI
    step = torch.zeros(STEP_WORDS, dtype=torch.int32, device=dev)
    b3m.Qwen35A3bSglB3MoeL1Launch.argtypes = [VP] * 6 + [CI, CI, VP]
    b3m.Qwen35A3bSglB3MoeL1Launch.restype = CI
    m1.Qwen35A3bSglMoeL1Launch.argtypes = [VP] * 9 + [CI] * 3 + [VP]
    m1.Qwen35A3bSglMoeL1Launch.restype = CI
    x0 = x4[0].clone()
    cases = (  # (name, rows 1 and 2, the allowed |union| of the three requests' experts)
        ("unrelated", (x4[1].clone(), x4[2].clone()), range(20, 25)),
        (
            "partly shared",
            (x0 + rnd(2048, scale=0.3, g=g), x0 + rnd(2048, scale=0.5, g=g)),
            range(10, 24),
        ),
        ("identical 0 = 1", (x0, x4[2].clone()), range(12, 17)),
        ("identical", (x0, x0), range(8, 9)),
    )
    for routes, (x1, x2), unions in cases:
        xm = torch.zeros(4, 2048, dtype=torch.bfloat16, device=dev)
        xm[0], xm[1], xm[2] = x0, x1, x2
        lgm, xnm = gate3(xm)
        h3 = torch.full((B, 9, 256), float("nan"), device=dev)
        routed = torch.zeros(4, 512, dtype=torch.int32, device=dev)
        assert (
            b3m.Qwen35A3bSglB3MoeL1Launch(
                p(lgm), p(xnm), p(w13), p(sw13), p(h3), p(routed), 512, 0, stream
            )
            == 0
        )
        out3 = res.clone()
        ctr = torch.zeros(128, dtype=torch.int32, device=dev)
        assert (
            b3m.Qwen35A3bSglB3MoeL2Launch(
                p(lgm),
                p(h3),
                p(w2),
                p(sw2),
                p(peers),
                p(status),
                p(ctr),
                0,
                1,
                p(out3),
                0,
                stream,
            )
            == 0
        )
        ok, picks, l2_same = True, [], []
        for n in range(B):
            xr = xm[n].contiguous()
            lg1, rms = gate1(xr)
            h1 = torch.full((9, 256), float("nan"), device=dev)
            assert (
                m1.Qwen35A3bSglMoeL1Launch(
                    p(lg1),
                    p(rms),
                    p(xr),
                    p(norm_w),
                    p(w13),
                    p(sw13),
                    p(h1),
                    p(step),
                    p(routed[3]),
                    0,
                    512,
                    0,
                    stream,
                )
                == 0
            )
            out1, ctr1 = res[n].clone(), torch.zeros(128, dtype=torch.int32, device=dev)
            assert (
                l21.Qwen35A3bBf16MoeL2LlLaunch(
                    p(lg1),
                    p(h1),
                    p(w2),
                    p(sw2),
                    p(peers),
                    p(status),
                    p(ctr1),
                    0,
                    1,
                    p(out1),
                    0,
                    stream,
                )
                == 0
            )
            torch.cuda.synchronize()
            ok &= torch.equal(h3[n].view(torch.int32), h1.view(torch.int32))
            picks.append(set(routed[n, :8].tolist()))
            l2_same.append(torch.equal(out3[n], out1))
        union = len(picks[0] | picks[1] | picks[2])
        check(
            f"MoE L1 (small CTAs) == 1-row L1 per request (h, bitwise), {routes} routes",
            ok and union in unions,
            f"|union of the three requests' experts| = {union}",
        )
        fresh = [True] + [not (picks[n] & set().union(*picks[:n])) for n in range(1, B)]
        check(
            f"MoE L2 == 1-row L2 (bitwise) for request 0 and the requests sharing no expert with an "
            f"earlier one, {routes} routes",
            all(same or not f for same, f in zip(l2_same, fresh)) and l2_same[0],
            f"bitwise per request {l2_same}, no earlier expert {fresh}",
        )
        if routes == "partly shared":  # the L2's inputs below
            l2_logits, l2_h, l2_routed = lgm, h3, routed.clone()

    # MoE L2 (num_ranks = 1) on that L1's h: per request the route-weighted sum over its 8 experts
    # plus the shared expert, then bf16(residual + bf16(sum)), against a float64 reference (the
    # kernel sums in fp32 in its own order: within a bf16 step of the reference); row 3 untouched
    out = res.clone()
    ctr = torch.zeros(128, dtype=torch.int32, device=dev)
    assert (
        b3m.Qwen35A3bSglB3MoeL2Launch(
            p(l2_logits),
            p(l2_h),
            p(w2),
            p(sw2),
            p(peers),
            p(status),
            p(ctr),
            0,
            1,
            p(out),
            0,
            stream,
        )
        == 0
    )
    torch.cuda.synchronize()
    ok, worst = int(status[0]) == 0 and torch.equal(out[B:], res[B:]), 0.0
    for n in range(B):
        ids = l2_routed[n, :8].long()
        lg = l2_logits[n, ids].double()
        tw = torch.exp(lg - lg[0]) / torch.exp(lg - lg[0]).sum()
        y = sum(tw[k] * (w2[ids[k]].double() @ l2_h[n, k].double()) for k in range(8))
        y = y + sw2.double() @ l2_h[n, 8].double()
        ref = (res[n].double() + y.to(torch.bfloat16).double()).to(torch.bfloat16)
        err = (out[n].float() - ref.float()).abs() / ref.float().abs().clamp(min=1e-2)
        worst = max(worst, err.max().item())
        ok &= bool((err <= 2**-7).all())
    check(
        "MoE L2 (three rows, num_ranks 1) == float64 reference, row 3 untouched",
        ok,
        f"max rel err {worst:.2e}",
    )

    # o_proj, num_ranks = 1
    inbox = torch.zeros(1 << 18, dtype=torch.int64, device=dev)
    peers = torch.full((8,), inbox.data_ptr(), dtype=torch.int64, device=dev)
    Wo = rnd(2048, 2048, scale=0.02, g=g)
    status = torch.zeros(1, dtype=torch.int32, device=dev)
    for kind in ("GDN", "attention"):
        a_in = torch.zeros(4, 2048, dtype=torch.bfloat16, device=dev)
        a_in[:B] = rnd(B, 2048, g=g)
        side = torch.zeros(4, 2048, dtype=torch.bfloat16, device=dev)
        side[:B] = rnd(B, 2048, g=g)
        nw = rnd(128, scale=0.1, g=g)
        res = torch.zeros(4, 2048, dtype=torch.bfloat16, device=dev)
        res[:] = rnd(4, 2048, g=g)
        r3, ctr3 = res.clone(), torch.zeros(128, dtype=torch.int32, device=dev)
        if kind == "GDN":
            rc = b3lo.Qwen35A3bSglBmLinearOProjLaunch(
                3,
                p(a_in),
                p(side),
                p(nw),
                p(Wo),
                p(peers),
                p(status),
                p(ctr3),
                0,
                1,
                p(r3),
                None,
                CLL(0),
                0,
                stream,
            )
        else:
            rc = b3ao.Qwen35A3bSglBmAttnOProjLaunch(
                3,
                p(a_in),
                p(side),
                p(Wo),
                p(peers),
                p(status),
                p(ctr3),
                0,
                1,
                p(r3),
                None,
                CLL(0),
                0,
                stream,
            )
        assert rc == 0, rc
        ok = True
        for n in range(B):
            r1, ctr1 = res[n].clone(), torch.zeros(128, dtype=torch.int32, device=dev)
            ai, si = a_in[n].contiguous(), side[n].contiguous()
            if kind == "GDN":
                rc = lo1.Qwen35A3bBf16LinearOProjLlLaunch(
                    p(ai),
                    p(si),
                    p(nw),
                    p(Wo),
                    p(peers),
                    p(status),
                    p(ctr1),
                    0,
                    1,
                    p(r1),
                    None,
                    CLL(0),
                    0,
                    stream,
                )
            else:
                rc = ao1.Qwen35A3bBf16AttnOProjLlLaunch(
                    p(ai),
                    p(si),
                    p(Wo),
                    p(peers),
                    p(status),
                    p(ctr1),
                    0,
                    1,
                    p(r1),
                    None,
                    CLL(0),
                    0,
                    stream,
                )
            assert rc == 0, rc
            torch.cuda.synchronize()
            ok &= torch.equal(r3[n], r1)
        ok &= torch.equal(r3[B:], res[B:]) and int(status[0]) == 0
        check(
            f"{kind} o_proj (three rows) == 1-row o_proj per request (num_ranks 1), row 3 untouched",
            ok,
        )


if __name__ == "__main__":
    torch.cuda.set_device(dev)
    print(f"[b3-kernels] {torch.cuda.get_device_name(dev)}, torch {torch.__version__}", flush=True)
    projections_test()
    gdn_core_test()
    norm_rope_test()
    attention_test()
    print(f"[b3-kernels] {'PASS' if not fails else 'FAIL: ' + ', '.join(fails)}", flush=True)
    if fails:
        raise SystemExit(1)
