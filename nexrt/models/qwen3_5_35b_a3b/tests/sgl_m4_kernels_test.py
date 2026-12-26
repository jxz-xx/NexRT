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

"""Single-GPU unit tests of the four-row (M=4 verify) kernels against torch references, on random
weights with the checkpoint's shapes, plus their hot in-graph time.

  python -m nexrt.models.qwen3_5_35b_a3b.tests.sgl_m4_kernels_test [NAME ...]
"""

import ctypes
import sys

import torch

from nexrt.models.qwen3_5_35b_a3b.bf16_blocks import _lib

CI, CF, VP = ctypes.c_int, ctypes.c_float, ctypes.c_void_p
EPS = 1e-6
FAILS = []


def _p(t):
    return VP(t.data_ptr())


def _sp():
    return VP(torch.cuda.current_stream().cuda_stream)


def check(name, ok, detail=""):
    print(f"[m4] {name}: {'ok' if ok else 'FAIL'} {detail}", flush=True)
    if not ok:
        FAILS.append(name)


def graph_us(fn, reps=200):
    """Hot time of fn() per replay of a graph of 20 back-to-back launches (us)."""
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            for _ in range(20):
                fn()
        g.replay()
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(reps // 20):
            g.replay()
        e1.record()
        torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1e3 / (reps // 20 * 20)


def rms_norm_ref(x, w):
    xf = x.float()
    rms = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS)
    return (xf * rms * (1.0 + w.float())).to(torch.bfloat16)


def ulp_close(a, b):
    """Fraction of bf16 values equal, and the max difference in units of the bf16 spacing of
    max(|b|, rms(b)) per row (an absolute floor: near-zero sums differ by summation order)."""
    eq = (a == b).float().mean().item()
    bf = b.float()
    floor = bf.pow(2).mean(-1, keepdim=True).sqrt()
    sp = torch.maximum(bf.abs(), floor) * 2.0**-7
    return eq, ((a.float() - bf).abs() / sp).max().item()


def test_head(dev):
    lib = _lib("head", "qwen3_5_35b_a3b_sgl_m4_head_ctypes", hopper=True)
    f = lib.Qwen35A3bSglM4HeadLaunch
    f.argtypes = [VP] * 5 + [CF, CI, VP]
    f.restype = CI
    g = torch.Generator(device=dev).manual_seed(1)
    x = (torch.randn(4, 2048, device=dev, generator=g) * 3).to(torch.bfloat16)
    nw = (torch.randn(2048, device=dev, generator=g) * 0.1).to(torch.bfloat16)
    w = (torch.randn(124160, 2048, device=dev, generator=g) * 0.02).to(torch.bfloat16)
    logits = torch.full((4, 124160), float("nan"), device=dev)
    xn = torch.empty(4, 2048, dtype=torch.bfloat16, device=dev)

    def run():
        assert f(_p(x), _p(nw), _p(w), _p(logits), _p(xn), CF(EPS), 1, _sp()) == 0

    run()
    torch.cuda.synchronize()
    xn_ref = rms_norm_ref(x, nw)
    eq, mx = ulp_close(xn, xn_ref)
    check("head: xn == torch (bf16)", eq > 0.999 and mx <= 1.0, f"equal {eq:.5f}, max {mx:.2f} ulp")
    ref = (xn.float() @ w.float().t()).to(torch.bfloat16).float()
    eq, mx = ulp_close(logits.to(torch.bfloat16), ref.to(torch.bfloat16))
    finite = bool(torch.isfinite(logits).all())
    check("head: logits == torch on the kernel's xn", finite and eq > 0.99 and mx <= 1.0,
          f"equal {eq:.5f}, max {mx:.2f} ulp")
    us = graph_us(run)
    gb = 124160 * 2048 * 2 / 1e9
    print(f"[m4] head: {us:.1f} us hot, {gb / us * 1e3:.2f} TB/s ({gb * 1e3:.0f} MB)", flush=True)


def round_record(dev, *, req=1, slot=2, base=100):
    r = torch.zeros(64, dtype=torch.int32, device=dev)
    r[0], r[1], r[2] = req, slot, base
    return r


def test_gdn(dev):
    lib = _lib("linear_attn", "qwen3_5_35b_a3b_sgl_m4_gdn_ctypes", hopper=True)
    front = lib.Qwen35A3bSglM4GdnFrontLaunch
    front.argtypes = [VP] * 16 + [CF, CI, VP]
    front.restype = CI
    core = lib.Qwen35A3bSglM4GdnCoreLaunch
    core.argtypes = [VP] * 7 + [CI, VP]
    core.restype = CI
    g = torch.Generator(device=dev).manual_seed(2)
    bf = torch.bfloat16

    def rnd(*shape, scale=1.0, dtype=bf):
        return (torch.randn(*shape, device=dev, generator=g) * scale).to(dtype)

    x = rnd(4, 2048, scale=2.0)
    nw = rnd(2048, scale=0.1)
    qkv_w, z_w = rnd(4096, 2048, scale=0.02), rnd(2048, 2048, scale=0.02)
    b_w, a_w = rnd(16, 2048, scale=0.02), rnd(16, 2048, scale=0.02)
    a_log = rnd(16, scale=0.5, dtype=torch.float32)
    dt_bias = rnd(16, scale=0.5)
    conv_w = rnd(4096, 1, 4, scale=0.3)
    slots, slot = 5, 3
    conv_state = rnd(slots, 4096, 3)
    rec = round_record(dev, slot=slot)
    qkv_out = torch.empty(4, 4096, dtype=bf, device=dev)
    z_out = torch.empty(4, 2048, dtype=bf, device=dev)
    beta = torch.empty(4, 16, device=dev)
    gg = torch.empty(4, 16, device=dev)
    conv_in = torch.empty(4, 4096, dtype=bf, device=dev)
    cs_before = conv_state.clone()

    def run_front():
        assert front(_p(x), _p(nw), _p(qkv_w), _p(z_w), _p(b_w), _p(a_w), _p(a_log), _p(dt_bias),
                     _p(conv_w), _p(conv_state), _p(rec), _p(qkv_out), _p(z_out), _p(beta), _p(gg),
                     _p(conv_in), CF(EPS), 1, _sp()) == 0

    run_front()
    torch.cuda.synchronize()
    xn = rms_norm_ref(x, nw).float()
    proj = lambda w: (xn @ w.float().t()).to(bf)  # noqa: E731
    eq, mx = ulp_close(conv_in, proj(qkv_w))
    check("gdn front: conv inputs (qkv projection) == torch", eq > 0.99 and mx <= 1.0,
          f"equal {eq:.5f}, max {mx:.2f} ulp")
    eq, mx = ulp_close(z_out, proj(z_w))
    check("gdn front: z == torch", eq > 0.99 and mx <= 1.0, f"equal {eq:.5f}, max {mx:.2f} ulp")
    bref = torch.sigmoid(proj(b_w).float())
    gref = -torch.exp(a_log) * torch.nn.functional.softplus(proj(a_w).float() + dt_bias.float())
    check("gdn front: beta / g == torch",
          torch.allclose(beta, bref, rtol=2e-2, atol=1e-4) and torch.allclose(gg, gref, rtol=2e-2, atol=1e-4),
          f"max |d| {(beta - bref).abs().max().item():.2e} / {(gg - gref).abs().max().item():.2e}")
    seq = torch.cat([conv_state[slot].float(), conv_in.float().t()], dim=1)  # [4096, 7]
    w = conv_w.view(4096, 4).float()
    outs = []
    for n in range(4):
        p = [seq[:, n + i] * w[:, i] for i in range(4)]
        v = (p[0] + p[2]) + (p[1] + p[3])
        outs.append(v * torch.sigmoid(v))
    ref = torch.stack(outs).to(bf)
    eq, mx = ulp_close(qkv_out, ref)
    check("gdn front: conv + SiLU of 4 positions == torch (on the kernel's inputs)",
          eq > 0.999 and mx <= 1.0, f"equal {eq:.5f}, max {mx:.2f} ulp")
    check("gdn front: conv state not written", torch.equal(conv_state, cs_before))
    us = graph_us(run_front)
    mb = 6176 * 2048 * 2 / 1e6
    print(f"[m4] gdn front: {us:.1f} us hot, {mb / us:.2f} TB/s ({mb:.0f} MB)", flush=True)

    # core
    temporal = rnd(slots, 16, 128, 128, scale=0.05, dtype=torch.float32)
    qkv = torch.rand(4, 4096, device=dev, generator=g).to(bf)
    bt = torch.rand(4, 16, device=dev, generator=g) * 0.9 + 0.05
    gt = -torch.rand(4, 16, device=dev, generator=g) * 2.0
    ring = torch.empty(4, 16, 128, 128, device=dev)
    out = torch.empty(4, 16, 128, dtype=bf, device=dev)
    t_before = temporal.clone()

    def run_core():
        assert core(_p(qkv), _p(bt), _p(gt), _p(temporal), _p(rec), _p(ring), _p(out), 1, _sp()) == 0

    run_core()
    torch.cuda.synchronize()
    S = temporal[slot].double()
    q_all, k_all, v_all = qkv[:, :1024].double(), qkv[:, 1024:2048].double(), qkv[:, 2048:].double()
    outs, states = [], []
    for n in range(4):
        q = q_all[n].view(8, 128).repeat_interleave(2, 0)
        k = k_all[n].view(8, 128).repeat_interleave(2, 0)
        v = v_all[n].view(16, 128)
        qn = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6) * (128 ** -0.5)
        kn = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
        decay = torch.exp(gt[n].double())[:, None]
        kv_sum = torch.einsum("hvk,hk->hv", S, kn)
        q_sum = torch.einsum("hvk,hk->hv", S, qn)
        delta = (v - decay * kv_sum) * bt[n].double()[:, None]
        o = decay * q_sum + delta * (qn * kn).sum(-1, keepdim=True)
        S = decay[:, :, None] * S + delta[:, :, None] * kn[:, None, :]
        outs.append(o)
        states.append(S.clone())
    ref_out = torch.stack(outs).to(bf)
    eq, mx = ulp_close(out, ref_out)
    check("gdn core: outputs of 4 positions == fp64 reference", eq > 0.99 and mx <= 1.0,
          f"equal {eq:.5f}, max {mx:.2f} ulp")
    ref_ring = torch.stack(states).float()
    err = ((ring - ref_ring).abs() / (ref_ring.abs() + 1e-3)).max().item()
    check("gdn core: ring states == fp64 reference (rel 1e-4)", err < 1e-4, f"max rel {err:.2e}")
    check("gdn core: slot state not written", torch.equal(temporal, t_before))
    us = graph_us(run_core)
    print(f"[m4] gdn core: {us:.1f} us hot (1 MiB read, 4 MiB written)", flush=True)


def test_attn(dev):
    from nexrt.models.qwen3_5_35b_a3b.bf16_blocks import rope_tables

    lib = _lib("full_attn", "qwen3_5_35b_a3b_sgl_m4_attn_ctypes", hopper=True, link_cuda=True)
    CLL = ctypes.c_longlong
    qkv = lib.Qwen35A3bSglM4AttnQkvLaunch
    qkv.argtypes = [VP] * 9 + [CLL, CF, CI, VP]
    qkv.restype = CI
    nr = lib.Qwen35A3bSglM4NormRopeLaunch
    nr.argtypes = [VP] * 9 + [CLL, CI, VP]
    nr.restype = CI
    at = lib.Qwen35A3bSglM4AttnLaunch
    at.argtypes = [VP] * 5 + [CLL] + [VP] * 5 + [CI, VP]
    at.restype = CI
    g = torch.Generator(device=dev).manual_seed(3)
    bf = torch.bfloat16

    def rnd(*shape, scale=1.0, dtype=bf):
        return (torch.randn(*shape, device=dev, generator=g) * scale).to(dtype)

    rows, stride, req = 1 << 19, 72000, 2
    perm = torch.randperm(rows - 1, device=dev, generator=g)[: 4 * stride].add_(1).to(torch.int32)
    rt = perm.view(4, stride).contiguous()
    x = rnd(4, 2048, scale=2.0)
    nw = rnd(2048, scale=0.1)
    W = rnd(4608, 2048, scale=0.02)
    qn, kn = rnd(256, scale=0.1), rnd(256, scale=0.1)
    cos, sin = rope_tables(dev)
    splits = lib.Qwen35A3bSglM4AttnSplits()
    wm = torch.empty(splits * 32, device=dev)
    wl = torch.empty(splits * 32, device=dev)
    wa = torch.empty(splits * 32 * 256, dtype=bf, device=dev)
    ctr = torch.zeros(1, dtype=torch.int32, device=dev)
    q_raw, gate = torch.empty(4, 2048, dtype=bf, device=dev), torch.empty(4, 2048, dtype=bf, device=dev)
    q_out, ctx = torch.empty(32, 256, dtype=bf, device=dev), torch.empty(32, 256, dtype=bf, device=dev)
    for L in (5, 1000, 8188, 70000):
        kb, vb = rnd(rows, 1, 256), rnd(rows, 1, 256)
        rec = round_record(dev, req=req, slot=1, base=L)

        def run():
            assert qkv(_p(x), _p(nw), _p(W), _p(q_raw), _p(gate), _p(kb), _p(vb), _p(rec), _p(rt),
                       CLL(stride), CF(EPS), 1, _sp()) == 0
            assert nr(_p(q_raw), _p(kb), _p(qn), _p(kn), _p(cos), _p(sin), _p(q_out), _p(rec), _p(rt),
                      CLL(stride), 1, _sp()) == 0
            assert at(_p(q_out), _p(kb), _p(vb), _p(rec), _p(rt), CLL(stride), _p(wm), _p(wl), _p(wa),
                      _p(ctx), _p(ctr), 1, _sp()) == 0

        run()
        torch.cuda.synchronize()
        xn = rms_norm_ref(x, nw).float()
        proj = (xn @ W.float().t()).to(bf)  # [4, 4608]
        qg = proj[:, :4096].view(4, 8, 512)
        eq, mx = ulp_close(q_raw.view(4, 8, 256), qg[:, :, :256])
        eq2, mx2 = ulp_close(gate.view(4, 8, 256), qg[:, :, 256:])
        newrows = rt[req, L : L + 4].long()
        eq3, mx3 = ulp_close(vb[newrows, 0], proj[:, 4352:])
        check(f"attn L={L}: q / gate / v projection == torch",
              min(eq, eq2, eq3) > 0.99 and max(mx, mx2, mx3) <= 1.0,
              f"equal {min(eq, eq2, eq3):.5f}, max {max(mx, mx2, mx3):.2f} ulp")

        def norm_rope(v, w, pos):  # v [..., 256] float; the kernel's expression order
            rms = torch.rsqrt((v * v).sum(-1, keepdim=True) / 256 + 1e-6)
            nd = v * rms * (1.0 + w.float())
            c = cos[pos][:, None, :] if nd.dim() == 3 else cos[pos]
            s_ = sin[pos][:, None, :] if nd.dim() == 3 else sin[pos]
            a, b = nd[..., :32], nd[..., 32:64]
            out = nd.clone()
            out[..., :32] = a * c - b * s_
            out[..., 32:64] = b * c + a * s_
            return out.to(bf)

        pos = torch.arange(L, L + 4, device=dev)
        qref = norm_rope(q_raw.view(4, 8, 256).float(), qn, pos)
        eq, mx = ulp_close(q_out.view(4, 8, 256), qref)
        kref = norm_rope(proj[:, 4096:4352].float(), kn, pos)
        eq2, mx2 = ulp_close(kb[newrows, 0], kref)
        check(f"attn L={L}: q / k norm + RoPE == torch", min(eq, eq2) > 0.99 and max(mx, mx2) <= 1.0,
              f"equal {min(eq, eq2):.5f}, max {max(mx, mx2):.2f} ulp")
        allrows = rt[req, : L + 4].long()
        K = kb[allrows, 0].float()
        V = vb[allrows, 0].float()
        Q = q_out.float().view(4, 8, 256)
        sc = torch.einsum("nhd,pd->nhp", Q, K) * 0.0625
        mask = torch.arange(L + 4, device=dev)[None, :] > (L + torch.arange(4, device=dev))[:, None]
        sc = sc.masked_fill(mask[:, None, :], float("-inf"))
        ref = torch.einsum("nhp,pd->nhd", torch.softmax(sc, -1), V)
        got = ctx.float().view(4, 8, 256)
        err = ((got - ref).abs().max() / ref.abs().max()).item()
        cosim = torch.nn.functional.cosine_similarity(got.flatten(), ref.flatten(), dim=0).item()
        check(f"attn L={L}: attention == torch (causal per position)", err < 2e-2 and cosim > 0.9999,
              f"max rel {err:.2e}, cos {cosim:.6f}")
        us = graph_us(run)
        print(f"[m4] attn L={L}: qkv + norm/rope + attention {us:.1f} us hot", flush=True)


TESTS = {"head": test_head, "gdn": test_gdn, "attn": test_attn}


def main():
    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    names = sys.argv[1:] or list(TESTS)
    for n in names:
        TESTS[n](dev)
    print(f"[m4] {'PASS' if not FAILS else 'FAIL: ' + ', '.join(FAILS)}", flush=True)
    if FAILS:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
