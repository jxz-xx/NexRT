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

"""The MoE assembled from the template components (kernels/moe/tc, qwen3_5_35b_a3b_tc_moe), one GPU,
synthetic weights, num_ranks = 1:

1. TP = 2, bM = 1..4, 8 against the release kernels: the router == the 1-row router per row (logits;
   xn == bf16(x rms (1 + w))); the L1 == the 1-row L1 per row (h, bitwise) for unrelated, partly
   shared and identical routes; the L2 == the 1-row L2 for row 0 and every row sharing no expert
   with an earlier row; at bM = 3 / 4 the L1 and the L2 == the bs=3 / bs=4 kernels (every row,
   bitwise); the R3 record per row, and the 1-row burst form (the step record's emitted index; a
   done step writes nothing).
2. TP = 4, 8, bM = 1..4, 8: the L1 per row == the bM = 1 assembly (bitwise) and vs a float64
   reference; the L2 == the bM = 1 assembly for the fresh rows and vs a float64 reference.

python3 -m nexrt.models.qwen3_5_35b_a3b.tests.tc_moe_kernels_test
"""

import ctypes

import torch

from nexrt.models.qwen3_5_35b_a3b.bf16_blocks import CLL, _lib

dev = torch.device("cuda", 0)
VP = ctypes.c_void_p
CF = ctypes.c_float
CI = ctypes.c_int
STEP_WORDS = 32
W_DONE, W_EMITTED = 4, 6
H, E, K = 2048, 256, 8
fails = []


def check(name, ok, detail=""):
    print(f"[tc-moe] {name}: {'ok' if ok else 'FAIL'} {detail}", flush=True)
    if not ok:
        fails.append(name)


def p(t):
    return VP(t.data_ptr()) if t is not None else None


def rnd(*shape, scale=1.0, g=None, dtype=torch.bfloat16):
    return (torch.randn(*shape, generator=g, device=dev) * scale).to(dtype)


def bits(t):
    return (
        t.contiguous().view(torch.int32)
        if t.dtype == torch.float32
        else t.contiguous().view(torch.int16)
    )


class Tc:
    def __init__(self, stream):
        self.s = stream
        self.lib = lib = _lib("moe", "qwen3_5_35b_a3b_tc_moe_ctypes", hopper=True)
        lib.Qwen35A3bTcRouterLaunch.argtypes = [CI] + [VP] * 6 + [CF, VP, CLL, CI, VP]
        lib.Qwen35A3bTcMoeL1Launch.argtypes = [CI, CI] + [VP] * 6 + [CI, VP, CI, CI, VP]
        lib.Qwen35A3bTcMoeL2Launch.argtypes = [CI, CI] + [VP] * 6 + [VP, CI, CI, VP, CI, VP]
        lib.Qwen35A3bTcMoeInboxBytes.argtypes = [CI, CI]
        lib.Qwen35A3bTcMoeInboxBytes.restype = CLL
        lib.Qwen35A3bTcMoeParams.argtypes = [CI, CI, VP]
        for f in (
            lib.Qwen35A3bTcRouterLaunch,
            lib.Qwen35A3bTcMoeL1Launch,
            lib.Qwen35A3bTcMoeL2Launch,
            lib.Qwen35A3bTcMoeParams,
        ):
            f.restype = CI
        self.inbox = torch.zeros(1 << 20, dtype=torch.int64, device=dev)
        self.peers = torch.full((8,), self.inbox.data_ptr(), dtype=torch.int64, device=dev)
        self.status = torch.zeros(1, dtype=torch.int32, device=dev)

    def router(self, xm, norm_w, gate_w, sgate_w):
        m = xm.shape[0]
        lg = torch.zeros(m, 264, dtype=torch.bfloat16, device=dev)
        xn = torch.zeros(m, H, dtype=torch.bfloat16, device=dev)
        rc = self.lib.Qwen35A3bTcRouterLaunch(
            m,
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
            self.s,
        )
        assert rc == 0, rc
        return lg, xn

    def l1(self, tp, lg, xn, w13, sw13, routed=None, stride=0, step=None, rows=0):
        m = lg.shape[0]
        h = torch.full((m, 9, 512 // tp), float("nan"), device=dev)
        rc = self.lib.Qwen35A3bTcMoeL1Launch(
            m, tp, p(lg), p(xn), p(w13), p(sw13), p(h), p(routed), stride, p(step), rows, 0, self.s
        )
        assert rc == 0, rc
        return h

    def l2(self, tp, lg, h, w2, sw2, res):
        m = lg.shape[0]
        out = res.clone()
        ctr = torch.zeros(128, dtype=torch.int32, device=dev)
        rc = self.lib.Qwen35A3bTcMoeL2Launch(
            m,
            tp,
            p(lg),
            p(h),
            p(w2),
            p(sw2),
            p(self.peers),
            p(self.status),
            p(ctr),
            0,
            1,
            p(out),
            0,
            self.s,
        )
        assert rc == 0, rc
        return out

    def params(self, m, tp):
        out = torch.zeros(3, dtype=torch.int32)
        assert self.lib.Qwen35A3bTcMoeParams(m, tp, VP(out.data_ptr())) == 0
        return out.tolist()


def route_cases(xs, g):
    """Five route cases of len(xs) rows; bM rows take the first bM."""
    n = xs.shape[0]
    x0, xa = xs[0].clone(), xs[1].clone()
    noise = [x0 + rnd(H, scale=0.3 + 0.3 * ((i * 7) % 11) / 10, g=g) for i in range(n - 1)]
    return (
        ("unrelated", xs.clone()),
        ("partly shared", torch.stack([x0] + noise)),
        ("identical 0 = 1", torch.cat([x0[None], x0[None], xs[2:]])),
        ("identical 0 = 2, 1 = 3", torch.stack([x0, xa] * (n // 2))),
        ("identical", x0[None].repeat(n, 1)),
    )


def fresh_rows(picks):
    return [True] + [not (picks[n] & set().union(*picks[:n])) for n in range(1, len(picks))]


def ref_h(lg_row, xn_row, ids, w13, sw13):
    """float64 h [9][I] of one row (the routed slots in rank order, then the shared expert)."""
    inter = w13.shape[1] // 2
    out = []
    for k in range(9):
        w = sw13 if k == 8 else w13[ids[k]]
        gu = w.double() @ xn_row.double()
        hk = torch.nn.functional.silu(gu[:inter]) * gu[inter:]
        if k == 8:
            hk = hk * torch.sigmoid(lg_row[E].double())
        out.append(hk)
    return torch.stack(out)


def ref_out(lg_row, h_row, ids, w2, sw2, res_row):
    lg = lg_row[ids].double()
    tw = torch.exp(lg - lg[0]) / torch.exp(lg - lg[0]).sum()
    y = sum(tw[k] * (w2[ids[k]].double() @ h_row[k].double()) for k in range(8))
    y = y + sw2.double() @ h_row[8].double()
    return (res_row.double() + y.to(torch.bfloat16).double()).to(torch.bfloat16), y


def out_err(out_row, ref_row, y):
    """|out - ref| over the larger of |ref| and |y|: the kernel's fp32 sum may round y to the other
    bf16 neighbour (one ulp of y), which a cancelling residual would inflate relative to |ref|."""
    den = torch.maximum(ref_row.float().abs(), y.float().abs()).clamp(min=1e-2)
    return (out_row.float() - ref_row.float()).abs() / den


def tp2_test(tc, g, stream):
    m1 = _lib("moe", "qwen3_5_35b_a3b_sgl_moe_ctypes")
    l21 = _lib("moe", "qwen3_5_35b_a3b_bf16_moe_ctypes")
    m1.Qwen35A3bSglRouterGateLaunch.argtypes = [VP] * 6 + [CF, VP, CLL, CI, VP]
    m1.Qwen35A3bSglMoeL1Launch.argtypes = [VP] * 9 + [CI] * 3 + [VP]
    l21.Qwen35A3bBf16MoeL2LlLaunch.argtypes = [VP] * 7 + [CI, CI, VP, CI, VP]
    rel = {}
    for b in (3, 4):
        lib = _lib("moe", f"qwen3_5_35b_a3b_sgl_b{b}_moe_ctypes", hopper=True)
        getattr(lib, f"Qwen35A3bSglB{b}RouterGateLaunch").argtypes = [VP] * 6 + [
            CF,
            VP,
            CLL,
            CI,
            VP,
        ]
        getattr(lib, f"Qwen35A3bSglB{b}MoeL1Launch").argtypes = [VP] * 6 + [CI, CI, VP]
        getattr(lib, f"Qwen35A3bSglB{b}MoeL2Launch").argtypes = [VP] * 7 + [CI, CI, VP, CI, VP]
        rel[b] = lib
    for f in (
        m1.Qwen35A3bSglRouterGateLaunch,
        m1.Qwen35A3bSglMoeL1Launch,
        l21.Qwen35A3bBf16MoeL2LlLaunch,
    ):
        f.restype = CI

    x4 = rnd(32, H, scale=3.0, g=g)
    norm_w = rnd(H, scale=0.1, g=g)
    gate_w, sgate_w = rnd(E, H, scale=0.02, g=g), rnd(1, H, scale=0.02, g=g)
    w13, sw13 = rnd(E, 512, H, scale=0.02, g=g), rnd(512, H, scale=0.02, g=g)
    w2, sw2 = rnd(E, H, 256, scale=0.02, g=g), rnd(H, 256, scale=0.02, g=g)
    res = rnd(32, H, g=g)
    step = torch.zeros(STEP_WORDS, dtype=torch.int32, device=dev)
    scratch = torch.zeros(4, 512, dtype=torch.int32, device=dev)

    def one_row(xr, n):
        """The 1-row release chain on one row: logits, rms, h, out (res[n] + MoE)."""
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
                p(scratch[0]),
                1,
                512,
                0,
                stream,
            )
            == 0
        )
        out1 = res[n].clone()
        ctr1 = torch.zeros(128, dtype=torch.int32, device=dev)
        assert (
            l21.Qwen35A3bBf16MoeL2LlLaunch(
                p(lg1),
                p(h1),
                p(w2),
                p(sw2),
                p(tc.peers),
                p(tc.status),
                p(ctr1),
                0,
                1,
                p(out1),
                0,
                stream,
            )
            == 0
        )
        return lg1, rms, h1, out1

    def release(b, xm):
        lib = rel[b]
        lg = torch.zeros(b, 264, dtype=torch.bfloat16, device=dev)
        xn = torch.zeros(4, H, dtype=torch.bfloat16, device=dev)
        assert (
            getattr(lib, f"Qwen35A3bSglB{b}RouterGateLaunch")(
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
        h = torch.full((b, 9, 256), float("nan"), device=dev)
        routed = torch.zeros(b, 512, dtype=torch.int32, device=dev)
        assert (
            getattr(lib, f"Qwen35A3bSglB{b}MoeL1Launch")(
                p(lg), p(xn), p(w13), p(sw13), p(h), p(routed), 512, 0, stream
            )
            == 0
        )
        out = res[:b].clone()
        ctr = torch.zeros(128, dtype=torch.int32, device=dev)
        assert (
            getattr(lib, f"Qwen35A3bSglB{b}MoeL2Launch")(
                p(lg),
                p(h),
                p(w2),
                p(sw2),
                p(tc.peers),
                p(tc.status),
                p(ctr),
                0,
                1,
                p(out),
                0,
                stream,
            )
            == 0
        )
        return lg, h, out

    for m in (1, 2, 3, 4, 8, 16, 32):
        cases = route_cases(x4, g) if m > 1 else (("one row", x4[:1].clone()),)
        for name, xs in cases:
            xm = xs[:m].contiguous()
            lg, xn = tc.router(xm, norm_w, gate_w, sgate_w)
            routed = torch.full((m, 512), -1, dtype=torch.int32, device=dev)
            h = tc.l1(2, lg, xn, w13, sw13, routed, 512)
            out = tc.l2(2, lg, h, w2, sw2, res[:m].contiguous())
            ok_lg = ok_xn = ok_h = ok_r3 = True
            picks, same = [], []
            for n in range(m):
                lg1, rms, h1, out1 = one_row(xm[n].contiguous(), n)
                torch.cuda.synchronize()
                ok_lg &= torch.equal(lg[n, :257], lg1[:257])
                ok_xn &= torch.equal(
                    xn[n], (xm[n].float() * rms[0] * (1.0 + norm_w.float())).to(torch.bfloat16)
                )
                ok_h &= torch.equal(bits(h[n]), bits(h1))
                ok_r3 &= torch.equal(routed[n, :8], scratch[0, :8])
                picks.append(set(routed[n, :8].tolist()))
                same.append(torch.equal(out[n], out1))
            fresh = fresh_rows(picks)
            union = len(set().union(*picks))
            tag = f"TP 2, bM {m}, {name} routes (|U| {union})"
            check(f"router == 1-row router per row (logits, xn), {tag}", ok_lg and ok_xn)
            check(f"L1 == 1-row L1 per row (h bitwise), R3 rows, {tag}", ok_h and ok_r3)
            check(
                f"L2 == 1-row L2 for the fresh rows, {tag}",
                same[0] and all(s or not f for s, f in zip(same, fresh)),
                f"bitwise {same}, fresh {fresh}",
            )
            if m in rel:
                rlg, rh, rout = release(m, xm)
                torch.cuda.synchronize()
                check(
                    f"L1 / L2 == the release bs={m} kernels (every row, bitwise), {tag}",
                    torch.equal(bits(rh), bits(h))
                    and torch.equal(rout, out)
                    and torch.equal(rlg[:, :257], lg[:, :257]),
                )
    check("status after the TP 2 runs", int(tc.status[0]) == 0)

    # R3 in the 1-row burst form: the step record's emitted index; a done step writes nothing
    xm = x4[:1].contiguous()
    lg, xn = tc.router(xm, norm_w, gate_w, sgate_w)
    routed = torch.full((5, 320), -1, dtype=torch.int32, device=dev)
    st = torch.zeros(STEP_WORDS, dtype=torch.int32, device=dev)
    st[W_EMITTED] = 3
    tc.l1(2, lg, xn, w13, sw13, routed, 320, st, 5)
    st2 = st.clone()
    st2[W_EMITTED], st2[W_DONE] = 1, 1
    tc.l1(2, lg, xn, w13, sw13, routed, 320, st2, 5)
    st3 = st.clone()
    st3[W_EMITTED] = 5  # out of rows
    tc.l1(2, lg, xn, w13, sw13, routed, 320, st3, 5)
    torch.cuda.synchronize()
    _, _, _, _ = one_row(xm[0].contiguous(), 0)
    torch.cuda.synchronize()
    ok = torch.equal(routed[3, :8], scratch[0, :8]) and bool((routed[[0, 1, 2, 4]] == -1).all())
    ok &= bool((routed[3, 8:] == -1).all())
    check("R3 burst form: row = the step's emitted index, done / out-of-range steps skipped", ok)


def tpn_test(tc, g, tp):
    inter = 512 // tp
    x4 = rnd(32, H, scale=3.0, g=g)
    norm_w = rnd(H, scale=0.1, g=g)
    gate_w, sgate_w = rnd(E, H, scale=0.02, g=g), rnd(1, H, scale=0.02, g=g)
    w13, sw13 = rnd(E, 2 * inter, H, scale=0.02, g=g), rnd(2 * inter, H, scale=0.02, g=g)
    w2, sw2 = rnd(E, H, inter, scale=0.02, g=g), rnd(H, inter, scale=0.02, g=g)
    res = rnd(32, H, g=g)
    for m in (1, 2, 3, 4, 8, 16, 32):
        cases = route_cases(x4, g) if m > 1 else (("one row", x4[:1].clone()),)
        for name, xs in cases:
            xm = xs[:m].contiguous()
            lg, xn = tc.router(xm, norm_w, gate_w, sgate_w)
            routed = torch.full((m, 512), -1, dtype=torch.int32, device=dev)
            h = tc.l1(tp, lg, xn, w13, sw13, routed, 512)
            out = tc.l2(tp, lg, h, w2, sw2, res[:m].contiguous())
            ok_h, same, picks = True, [], []
            h_err = o_err = 0.0
            ok_ref = True
            for n in range(m):
                r1 = torch.full((1, 512), -1, dtype=torch.int32, device=dev)
                lg1, xn1 = tc.router(xm[n : n + 1].contiguous(), norm_w, gate_w, sgate_w)
                h1 = tc.l1(tp, lg1, xn1, w13, sw13, r1, 512)
                out1 = tc.l2(tp, lg1, h1, w2, sw2, res[n : n + 1].contiguous())
                torch.cuda.synchronize()
                ok_h &= torch.equal(bits(h[n]), bits(h1[0]))
                same.append(torch.equal(out[n], out1[0]))
                ids = routed[n, :8].long()
                picks.append(set(ids.tolist()))
                hr = ref_h(lg[n], xn[n], ids, w13, sw13)
                h_err = max(h_err, ((h[n].double() - hr).abs().max() / hr.abs().max()).item())
                orf, y = ref_out(lg[n], h[n], ids, w2, sw2, res[n])
                err = out_err(out[n], orf, y)
                o_err = max(o_err, err.max().item())
                ok_ref &= bool((err <= 2**-7).all())
            fresh = fresh_rows(picks)
            tag = f"TP {tp}, bM {m}, {name} routes (|U| {len(set().union(*picks))})"
            check(
                f"L1 == the bM = 1 assembly per row (h bitwise), {tag}",
                ok_h and h_err < 1e-4,
                f"max |h - f64| / max |f64| {h_err:.1e}",
            )
            check(
                f"L2 == the bM = 1 assembly for the fresh rows, f64 reference, {tag}",
                same[0] and all(s or not f for s, f in zip(same, fresh)) and ok_ref,
                f"bitwise {same}, fresh {fresh}, max rel err {o_err:.1e}",
            )
    check(f"status after the TP {tp} runs", int(tc.status[0]) == 0)


if __name__ == "__main__":
    torch.cuda.set_device(dev)
    print(f"[tc-moe] {torch.cuda.get_device_name(dev)}, torch {torch.__version__}", flush=True)
    stream = VP(torch.cuda.current_stream().cuda_stream)
    tc = Tc(stream)
    for tp in (2, 4, 8):
        for m in (1, 2, 3, 4, 8, 16, 32):
            sched, ctas, stages = tc.params(m, tp)
            l1 = {
                0: f"{ctas} register-item CTAs",
                2: f"{ctas} smem-item CTAs",
                3: "many-row persistent",
                4: "TMA-ring persistent",
            }[sched]
            l2 = (
                f"row-owner TMA ring {-stages}"
                if stages < 0
                else f"ring {stages}"
                if stages
                else "smem tiles"
            )
            print(
                f"[tc-moe] TP {tp} bM {m}: L1 {l1}, L2 {l2}, inbox "
                f"{tc.lib.Qwen35A3bTcMoeInboxBytes(m, tp)} B",
                flush=True,
            )
    sweet = tc.lib.Qwen35A3bTcMoeSweetPoint
    sweet.argtypes, sweet.restype = [CI, CI], ctypes.c_float
    points = {tp: (sweet(tp, 0), sweet(tp, 1)) for tp in (2, 4, 8)}
    check(
        "MoeFacts sweet point per TP (recorded / uniform routes): in (1, 32], growing with TP, "
        "0 where unmeasured",
        all(1.0 < u <= r <= 32.0 for r, u in points.values())
        and points[2][0] < points[4][0] < points[8][0]
        and sweet(16, 0) == 0.0,
        ", ".join(f"TP {tp}: bM {r:.1f} / {u:.1f}" for tp, (r, u) in points.items()),
    )
    g = torch.Generator(device=dev).manual_seed(31)
    tp2_test(tc, g, stream)
    for tp in (4, 8):
        tpn_test(tc, g, tp)
    print(f"[tc-moe] {'PASS' if not fails else 'FAIL: ' + ', '.join(fails)}", flush=True)
    if fails:
        raise SystemExit(1)
