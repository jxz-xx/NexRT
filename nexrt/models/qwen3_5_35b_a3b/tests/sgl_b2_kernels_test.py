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

"""The bs=2 kernels that have no M=4 counterpart, one GPU, synthetic inputs (no weights):

1. SglBmAttn<2> (packed split attention) vs an fp32 torch reference, per request and head, over
   length pairs that exercise the split assignment (1 key, a 64-key boundary, a short request next
   to a long one, empty splits, two 252K contexts); scattered KV rows (page 1, SGLang's worst
   case). Error measure: max |out - ref| / max |ref| per request; the 1-row kernel
   (sgl_attn_gather) on the same request is printed next to it.
2. SglBmGdnCore<2> vs the 1-row recurrence (sgl_linear_recurrent) on each request: outputs and the
   updated states bitwise; a done row writes no state.
3. SglBmNormRope<2> vs the 1-row q/k norm-RoPE on each request: q rows and the keys in the pool
   bitwise; a done row leaves its key alone.
4. The two-row projections vs the 1-row kernels on each request, bitwise: the GDN front
   (qkv / z / beta / g and the conv-state pool), the attention QKV (q / gate rows and the KV
   pool rows), the router gate (logits; the normed rows vs bf16(x * rms * (1 + w))), the GDN and
   attention o_proj (num_ranks = 1: the residual rows).

python3 -m nexrt.models.qwen3_5_35b_a3b.tests.sgl_b2_kernels_test
"""

import ctypes
import math

import torch

from nexrt.models.qwen3_5_35b_a3b.bf16_blocks import CLL, _lib, rope_tables

dev = torch.device("cuda", 0)
VP = ctypes.c_void_p
STEP_WORDS = 32
W_TOKEN, W_POS, W_REQ, W_MAMBA, W_DONE = 0, 1, 2, 3, 4
fails = []


def check(name, ok, detail=""):
    print(f"[b2-kernels] {name}: {'ok' if ok else 'FAIL'} {detail}", flush=True)
    if not ok:
        fails.append(name)


def p(t):
    return VP(t.data_ptr())


def records(rows):
    """int32 [4][32] records: rows (pos, req, slot, done) for rows 0, 1; rows 2, 3 dead."""
    r = torch.zeros(4, STEP_WORDS, dtype=torch.int32)
    r[:, W_DONE] = 1
    for n, (pos, req, slot, done) in enumerate(rows):
        r[n, W_POS], r[n, W_REQ], r[n, W_MAMBA], r[n, W_DONE] = pos, req, slot, done
    return r.to(dev)


def step_record(pos, req, slot, done=0):
    r = torch.zeros(STEP_WORDS, dtype=torch.int32)
    r[W_POS], r[W_REQ], r[W_MAMBA], r[W_DONE] = pos, req, slot, done
    return r.to(dev)


def attention_test():
    b2 = _lib("full_attn", "qwen3_5_35b_a3b_sgl_bm_attn_ctypes", hopper=True, link_cuda=True)
    b2.Qwen35A3bSglBmAttnLaunch.restype = ctypes.c_int
    b2.Qwen35A3bSglBmAttnSplits.restype = ctypes.c_int
    one = _lib("full_attn", "qwen3_5_35b_a3b_sgl_attn_gather_ctypes", hopper=True, link_cuda=True)
    one.Qwen35A3bSglAttnGatherLaunch.restype = ctypes.c_int
    splits = b2.Qwen35A3bSglBmAttnSplits()
    pairs = [
        (1, 1),
        (1, 64),
        (65, 63),
        (64, 65),
        (2048, 2048),
        (8192, 1),
        (3, 100000),
        (131072, 4097),
        (40000, 40000),
        (258048, 258048),
    ]
    max_keys = max(a + c for a, c in pairs)
    rows = max_keys + 1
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
    for S0, S1 in pairs:
        perm = (torch.randperm(rows - 1, generator=g, device=dev)[: S0 + S1] + 1).to(torch.int32)
        stride = max(S0, S1)
        rt = torch.zeros(3, stride, dtype=torch.int32, device=dev)
        rt[1, :S0] = perm[:S0]
        rt[2, :S1] = perm[S0:]
        q = (torch.randn(16, 256, generator=g, device=dev) * 2.0).to(torch.bfloat16)
        ctx = torch.zeros(4, 2048, dtype=torch.bfloat16, device=dev)
        rec = records([(S0 - 1, 1, 0, 0), (S1 - 1, 2, 0, 0)])
        rc = b2.Qwen35A3bSglBmAttnLaunch(
            2,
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
        for n, (S, req) in enumerate(((S0, 1), (S1, 2))):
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
                f"attention ({S0}, {S1}) request {n}",
                err < 2e-2 and math.isfinite(err),
                f"rel err {err:.2e} (1-row kernel {err1:.2e})",
            )
    check("attention status word clean", int(status[0]) == 0)


def gdn_core_test():
    b2 = _lib("linear_attn", "qwen3_5_35b_a3b_sgl_bm_gdn_ctypes", hopper=True)
    b2.Qwen35A3bSglBmGdnCoreLaunch.restype = ctypes.c_int
    one = _lib("linear_attn", "qwen3_5_35b_a3b_sgl_linear_recurrent_ctypes")
    one.Qwen35A3bSglLinearRecurrentLaunch.restype = ctypes.c_int
    g = torch.Generator(device=dev).manual_seed(5)
    slots = 6
    temporal = torch.randn(slots, 16, 128, 128, generator=g, device=dev) * 0.1
    qkv = torch.randn(2, 4096, generator=g, device=dev).to(torch.bfloat16)
    beta = torch.rand(2, 16, generator=g, device=dev)
    gg = -torch.rand(2, 16, generator=g, device=dev)
    stream = VP(torch.cuda.current_stream().cuda_stream)
    for done1 in (0, 1):
        t_b2 = temporal.clone()
        out = torch.zeros(4, 2048, dtype=torch.bfloat16, device=dev)
        rec = records([(10, 1, 2, 0), (20, 3, 5, done1)])
        assert (
            b2.Qwen35A3bSglBmGdnCoreLaunch(
                2, p(qkv), p(beta), p(gg), p(t_b2), p(rec), p(out), 0, stream
            )
            == 0
        )
        t_one = temporal.clone()
        ok = True
        for n, (slot, done) in enumerate(((2, 0), (5, done1))):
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
        ok &= torch.equal(t_b2, t_one)
        check(
            f"GDN core == 1-row recurrence per request (row 1 done={done1}), outputs + states", ok
        )


def norm_rope_test():
    b2 = _lib("full_attn", "qwen3_5_35b_a3b_sgl_bm_attn_ctypes", hopper=True, link_cuda=True)
    b2.Qwen35A3bSglBmNormRopeLaunch.restype = ctypes.c_int
    one = _lib("full_attn", "qwen3_5_35b_a3b_sgl_norm_rope_ctypes")
    one.Qwen35A3bSglNormRopeQkLaunch.restype = ctypes.c_int
    g = torch.Generator(device=dev).manual_seed(9)
    cos, sin = rope_tables(dev)
    qn = (torch.randn(256, generator=g, device=dev) * 0.1).to(torch.bfloat16)
    kn = (torch.randn(256, generator=g, device=dev) * 0.1).to(torch.bfloat16)
    rows, stride = 16384, 3000
    rt = (torch.randperm(rows - 1, generator=g, device=dev)[: 3 * stride] + 1).to(torch.int32)
    rt = rt.view(3, stride).contiguous()
    stream = VP(torch.cuda.current_stream().cuda_stream)
    for done1 in (0, 1):
        kbuf = torch.randn(rows, 1, 256, generator=g, device=dev).to(torch.bfloat16)
        q_raw = torch.randn(4, 2048, generator=g, device=dev).to(torch.bfloat16)
        k_b2, q_b2 = kbuf.clone(), torch.zeros(16, 256, dtype=torch.bfloat16, device=dev)
        rec = records([(17, 1, 0, 0), (2999, 2, 0, done1)])
        assert (
            b2.Qwen35A3bSglBmNormRopeLaunch(
                2,
                p(q_raw),
                p(k_b2),
                p(qn),
                p(kn),
                p(cos),
                p(sin),
                p(q_b2),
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
        for n, (pos, req, done) in enumerate(((17, 1, 0), (2999, 2, done1))):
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
            ok &= torch.equal(q_b2[8 * n : 8 * n + 8], q1)
        torch.cuda.synchronize()
        ok &= torch.equal(k_b2, k_one)
        check(f"norm-rope == 1-row kernel per request (row 1 done={done1}), q rows + pool keys", ok)


def rnd(*shape, scale=1.0, g=None, dtype=torch.bfloat16):
    return (torch.randn(*shape, generator=g, device=dev) * scale).to(dtype)


def projections_test():
    g = torch.Generator(device=dev).manual_seed(21)
    stream = VP(torch.cuda.current_stream().cuda_stream)
    b2g = _lib("linear_attn", "qwen3_5_35b_a3b_sgl_bm_gdn_ctypes", hopper=True)
    b2a = _lib("full_attn", "qwen3_5_35b_a3b_sgl_bm_attn_ctypes", hopper=True, link_cuda=True)
    b2m = _lib("moe", "qwen3_5_35b_a3b_sgl_b2_moe_ctypes", hopper=True)
    b2lo = _lib("linear_attn", "qwen3_5_35b_a3b_sgl_bm_linear_o_proj_ctypes")
    b2ao = _lib("full_attn", "qwen3_5_35b_a3b_sgl_bm_attn_o_proj_ctypes")
    f1 = _lib("linear_attn", "qwen3_5_35b_a3b_sgl_linear_front_ctypes")
    q1 = _lib("full_attn", "qwen3_5_35b_a3b_sgl_qkv_ctypes")
    m1 = _lib("moe", "qwen3_5_35b_a3b_sgl_moe_ctypes")
    lo1 = _lib("linear_attn", "qwen3_5_35b_a3b_bf16_linear_o_proj_ctypes")
    ao1 = _lib("full_attn", "qwen3_5_35b_a3b_bf16_attn_o_proj_ctypes")
    CF = ctypes.c_float
    x4 = torch.zeros(4, 2048, dtype=torch.bfloat16, device=dev)
    x4[:2] = rnd(2, 2048, scale=3.0, g=g)
    norm_w = rnd(2048, scale=0.1, g=g)

    # GDN front
    qkv_w, z_w = rnd(4096, 2048, scale=0.02, g=g), rnd(2048, 2048, scale=0.02, g=g)
    b_w, a_w = rnd(16, 2048, scale=0.02, g=g), rnd(16, 2048, scale=0.02, g=g)
    a_log = torch.rand(16, generator=g, device=dev)
    dt_bias = rnd(16, scale=0.5, g=g)
    conv_w = rnd(4096, 1, 4, scale=0.5, g=g)
    pool = rnd(6, 4096, 3, g=g)
    rec = records([(10, 1, 2, 0), (20, 3, 5, 0)])
    out = dict(
        qkv=torch.zeros(2, 4096, dtype=torch.bfloat16, device=dev),
        z=torch.zeros(4, 2048, dtype=torch.bfloat16, device=dev),
        beta=torch.zeros(2, 16, device=dev),
        g=torch.zeros(2, 16, device=dev),
    )
    p_b2 = pool.clone()
    b2g.Qwen35A3bSglBmGdnFrontLaunch.restype = ctypes.c_int
    assert (
        b2g.Qwen35A3bSglBmGdnFrontLaunch(
            2,
            p(x4),
            p(norm_w),
            p(qkv_w),
            p(z_w),
            p(b_w),
            p(a_w),
            p(a_log),
            p(dt_bias),
            p(conv_w),
            p(p_b2),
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
    for n, slot in enumerate((2, 5)):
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
    ok &= torch.equal(p_b2, p_one)
    check("GDN front (two-row ring) == 1-row front per request, outputs + conv pool", ok)

    # attention QKV
    W = rnd(4608, 2048, scale=0.02, g=g)
    rows, stride = 8192, 2000
    rt = (torch.randperm(rows - 1, generator=g, device=dev)[: 3 * stride] + 1).to(torch.int32)
    rt = rt.view(3, stride).contiguous()
    kb, vb = rnd(rows, 1, 256, g=g), rnd(rows, 1, 256, g=g)
    rec = records([(77, 1, 0, 0), (1999, 2, 0, 0)])
    qo, go = (
        torch.zeros(4, 2048, dtype=torch.bfloat16, device=dev),
        torch.zeros(4, 2048, dtype=torch.bfloat16, device=dev),
    )
    kb2, vb2 = kb.clone(), vb.clone()
    b2a.Qwen35A3bSglBmAttnQkvLaunch.restype = ctypes.c_int
    assert (
        b2a.Qwen35A3bSglBmAttnQkvLaunch(
            2,
            p(x4),
            p(norm_w),
            p(W),
            p(qo),
            p(go),
            p(kb2),
            p(vb2),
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
    for n, (pos, req) in enumerate(((77, 1), (1999, 2))):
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
    ok &= torch.equal(kb2, kb1) and torch.equal(vb2, vb1)
    check("attention QKV (two-row ring) == 1-row QKV per request, q / gate + KV pool rows", ok)

    # router gate
    gate_w, sgate_w = rnd(256, 2048, scale=0.02, g=g), rnd(1, 2048, scale=0.02, g=g)
    lg2 = torch.zeros(2, 264, dtype=torch.bfloat16, device=dev)
    xn4 = torch.zeros(4, 2048, dtype=torch.bfloat16, device=dev)
    b2m.Qwen35A3bSglB2RouterGateLaunch.restype = ctypes.c_int
    assert (
        b2m.Qwen35A3bSglB2RouterGateLaunch(
            p(x4),
            p(norm_w),
            p(gate_w),
            p(sgate_w),
            p(lg2),
            p(xn4),
            CF(1e-6),
            None,
            CLL(0),
            0,
            stream,
        )
        == 0
    )
    torch.cuda.synchronize()
    ok = True
    for n in range(2):
        lg1 = torch.zeros(264, dtype=torch.bfloat16, device=dev)
        rms = torch.zeros(1, device=dev)
        xr = x4[n].contiguous()
        m1.Qwen35A3bSglRouterGateLaunch.argtypes = [VP] * 5 + [VP, CF, VP, CLL, ctypes.c_int, VP]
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
        torch.cuda.synchronize()
        ok &= torch.equal(lg2[n, :257], lg1[:257])
        ref = (x4[n].float() * rms[0] * (1.0 + norm_w.float())).to(torch.bfloat16)
        ok &= torch.equal(xn4[n], ref)
    check(
        "router gate (two rows) == 1-row gate per request (logits), xn == bf16(x * rms * (1 + w))",
        ok,
    )

    # o_proj, num_ranks = 1
    inbox = torch.zeros(1 << 18, dtype=torch.int64, device=dev)
    peers = torch.full((8,), inbox.data_ptr(), dtype=torch.int64, device=dev)
    Wo = rnd(2048, 2048, scale=0.02, g=g)
    status = torch.zeros(1, dtype=torch.int32, device=dev)
    for kind in ("GDN", "attention"):
        a_in = torch.zeros(4, 2048, dtype=torch.bfloat16, device=dev)
        a_in[:2] = rnd(2, 2048, g=g)
        side = torch.zeros(4, 2048, dtype=torch.bfloat16, device=dev)
        side[:2] = rnd(2, 2048, g=g)
        nw = rnd(128, scale=0.1, g=g)
        res = torch.zeros(4, 2048, dtype=torch.bfloat16, device=dev)
        res[:2] = rnd(2, 2048, g=g)
        r2, ctr2 = res.clone(), torch.zeros(128, dtype=torch.int32, device=dev)
        if kind == "GDN":
            rc = b2lo.Qwen35A3bSglBmLinearOProjLaunch(
                2,
                p(a_in),
                p(side),
                p(nw),
                p(Wo),
                p(peers),
                p(status),
                p(ctr2),
                0,
                1,
                p(r2),
                None,
                CLL(0),
                0,
                stream,
            )
        else:
            rc = b2ao.Qwen35A3bSglBmAttnOProjLaunch(
                2,
                p(a_in),
                p(side),
                p(Wo),
                p(peers),
                p(status),
                p(ctr2),
                0,
                1,
                p(r2),
                None,
                CLL(0),
                0,
                stream,
            )
        assert rc == 0, rc
        ok = True
        for n in range(2):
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
            ok &= torch.equal(r2[n], r1)
        ok &= torch.equal(r2[2:], res[2:])
        check(
            f"{kind} o_proj (two rows) == 1-row o_proj per request (num_ranks 1), rows 2, 3 untouched",
            ok,
        )


if __name__ == "__main__":
    torch.cuda.set_device(dev)
    print(f"[b2-kernels] {torch.cuda.get_device_name(dev)}, torch {torch.__version__}", flush=True)
    projections_test()
    gdn_core_test()
    norm_rope_test()
    attention_test()
    print(f"[b2-kernels] {'PASS' if not fails else 'FAIL: ' + ', '.join(fails)}", flush=True)
    if fails:
        raise SystemExit(1)
