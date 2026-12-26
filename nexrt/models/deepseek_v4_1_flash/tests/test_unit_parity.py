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

"""Real-weight numerical parity tests for all dsv41_flash SM90a kernels vs official V4.1 math."""

from __future__ import annotations

import ctypes
import math
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

# Optional official V4.1 reference path (set DSV41_OFFICIAL_REF_DIR if running unit kernel parity)
REF_DIR = Path(
    os.environ.get(
        "DSV41_OFFICIAL_REF_DIR",
        str(Path(__file__).resolve().parents[1] / "ref" / "official"),
    )
)
if REF_DIR.is_dir():
    sys.path.insert(0, str(REF_DIR))

from nexrt.models.deepseek_v4_1_flash import config as C
from nexrt.models.deepseek_v4_1_flash.engine import KernelSuite, MoeKernelArgs
from nexrt.models.deepseek_v4_1_flash.weights import CheckpointReader, _as_u8, _pack_mxfp4_experts_gpu, build_engram_metadata, precompute_rope_cos_sin

import kernel as ref_kernel
import model as ref_model
import engram as ref_engram


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float()
    bf = b.float()
    denom = bf.norm().item()
    if denom == 0.0:
        return (af - bf).abs().max().item()
    return (af - bf).norm().item() / denom


def ref_act_quant_32_e8m0(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact reference per-32 UE8M0 FP8 quant matching ref/official/kernel.py."""
    return ref_kernel.act_quant(x, 32, "ue8m0", torch.float8_e8m0fnu, inplace=False)


def ref_fp8_linear(x: torch.Tensor, w_u8: torch.Tensor, ws_u8: torch.Tensor) -> torch.Tensor:
    """Exact reference FP8 [32,32] UE8M0 linear in FP32 -> BF16."""
    xq, xs = ref_act_quant_32_e8m0(x)
    w_fp8 = w_u8.view(torch.float8_e4m3fn)
    ws_e8 = ws_u8.view(torch.float8_e8m0fnu)
    return ref_kernel.fp8_gemm(xq, xs, w_fp8, ws_e8, torch.float8_e8m0fnu, block_size=32)


def test_fp8_gemm_and_rope(ks: KernelSuite, reader: CheckpointReader, dev: torch.device):
    print("\n=== Test 1: Quantize32E8M0, DenseK32 (+Fused RoPE64), Bf16Split ===")
    R = ks.rows
    s = torch.cuda.current_stream(dev).cuda_stream
    torch.manual_seed(42)
    x = torch.randn((R, C.HID), dtype=torch.bfloat16, device=dev) * 0.5

    # 1a. Quantize32E8M0 exact match
    q_our = torch.empty((R, C.HID), dtype=torch.uint8, device=dev)
    s_our = torch.empty((R, C.HID // 32), dtype=torch.uint8, device=dev)
    assert ks.fp8.Quantize32E8M0(x.data_ptr(), q_our.data_ptr(), s_our.data_ptr(), R, C.HID, s) == 0
    q_ref, s_ref = ref_act_quant_32_e8m0(x)
    q_diff = (q_our != q_ref.view(torch.uint8)).sum().item()
    s_diff = (s_our != s_ref.view(torch.uint8)).sum().item()
    print(f"  Quantize32E8M0: scale_byte_diffs={s_diff}, fp8_byte_diffs={q_diff} / {q_our.numel()}")
    assert s_diff == 0, f"Scale mismatch: {s_diff}"
    # Allow tiny tie-rounding diffs if any, check dequant rel_l2
    dq_our = q_our.view(torch.float8_e4m3fn).float().view(R, -1, 32) * s_our.view(torch.float8_e8m0fnu).float().unsqueeze(-1)
    dq_ref = q_ref.float().view(R, -1, 32) * s_ref.float().unsqueeze(-1)
    print(f"  Quantize32E8M0 dequant rel_l2 = {rel_l2(dq_our, dq_ref):.6e}")
    assert rel_l2(dq_our, dq_ref) < 1e-4

    # 1b. DenseK32 on real layers.0.attn.wq_a [1280, 5120] (k_splits=1)
    w_wqa = _as_u8(reader.read("layers.0.attn.wq_a.weight"), dev)
    s_wqa = _as_u8(reader.read("layers.0.attn.wq_a.scale"), dev)
    out_our = torch.empty((R, 1280), dtype=torch.bfloat16, device=dev)
    assert ks.fp8.DenseK32(q_our.data_ptr(), s_our.data_ptr(), w_wqa.data_ptr(), s_wqa.data_ptr(),
                           0, out_our.data_ptr(), 0, 1280, 5120, 1, 0, s) == 0
    out_ref = ref_fp8_linear(x, w_wqa, s_wqa)
    err = rel_l2(out_our, out_ref)
    print(f"  DenseK32(wq_a, k_splits=1) rel_l2 = {err:.6e}")
    assert err < 2e-3

    # 1c. DenseK32 with k_splits=4 on real layers.0.attn.wkv [512, 5120]
    w_wkv = _as_u8(reader.read("layers.0.attn.wkv.weight"), dev)
    s_wkv = _as_u8(reader.read("layers.0.attn.wkv.scale"), dev)
    parts = torch.empty((4, R, 512), dtype=torch.float32, device=dev)
    out_wkv = torch.empty((R, 512), dtype=torch.bfloat16, device=dev)
    assert ks.fp8.DenseK32(q_our.data_ptr(), s_our.data_ptr(), w_wkv.data_ptr(), s_wkv.data_ptr(),
                           parts.data_ptr(), out_wkv.data_ptr(), 0, 512, 5120, 4, 0, s) == 0
    ref_wkv = ref_fp8_linear(x, w_wkv, s_wkv)
    err = rel_l2(out_wkv, ref_wkv)
    print(f"  DenseK32(wkv, k_splits=4) rel_l2 = {err:.6e}")
    assert err < 2e-3

    # 1d. DenseK32 with FUSED RoPE(64) on real layers.0.attn.wq_b [4096, 1280]
    qr = torch.randn((R, 1280), dtype=torch.bfloat16, device=dev) * 0.5
    qr_q = torch.empty((R, 1280), dtype=torch.uint8, device=dev)
    qr_s = torch.empty((R, 40), dtype=torch.uint8, device=dev)
    assert ks.fp8.Quantize32E8M0(qr.data_ptr(), qr_q.data_ptr(), qr_s.data_ptr(), R, 1280, s) == 0
    w_wqb = _as_u8(reader.read("layers.0.attn.wq_b.weight", row_slice=slice(0, 4096)), dev)
    s_wqb = _as_u8(reader.read("layers.0.attn.wq_b.scale", row_slice=slice(0, 128)), dev)
    rope = precompute_rope_cos_sin(64, 256, 0, C.ROPE_THETA, C.YARN_FACTOR, C.YARN_BETA_FAST, C.YARN_BETA_SLOW, dev)[100 : 100 + R].contiguous()
    q_our_rot = torch.empty((R, 8, 512), dtype=torch.bfloat16, device=dev)
    assert ks.fp8.DenseK32(qr_q.data_ptr(), qr_s.data_ptr(), w_wqb.data_ptr(), s_wqb.data_ptr(),
                           0, q_our_rot.data_ptr(), rope.data_ptr(), 4096, 1280, 1, 0, s) == 0
    q_ref = ref_fp8_linear(qr, w_wqb, s_wqb).view(1, R, 8, 512)
    freqs_cis = ref_model.precompute_freqs_cis(64, 256, 0, C.ROPE_THETA, C.YARN_FACTOR, C.YARN_BETA_FAST, C.YARN_BETA_SLOW).to(dev)[100 : 100 + R]
    ref_model.apply_rotary_emb(q_ref[..., -64:], freqs_cis)
    err = rel_l2(q_our_rot, q_ref.squeeze(0))
    print(f"  DenseK32(wq_b + Fused RoPE64) rel_l2 = {err:.6e}")
    assert err < 2e-3

    # 1e. Bf16Split on real layers.2.attn.compressor.wkv [512, 5120]
    w_cwkv = reader.read("layers.2.attn.compressor.wkv.weight").to(dev, dtype=torch.bfloat16)
    parts_bf = torch.empty((4, R, 512), dtype=torch.float32, device=dev)
    out_bf = torch.empty((R, 512), dtype=torch.float32, device=dev)
    assert ks.fp8.Bf16Split(x.data_ptr(), w_cwkv.data_ptr(), parts_bf.data_ptr(), out_bf.data_ptr(),
                            512, 5120, 4, 1, s) == 0
    ref_bf = F.linear(x.float(), w_cwkv.float())
    err = rel_l2(out_bf, ref_bf)
    print(f"  Bf16Split(comp.wkv, k_splits=4, f32) rel_l2 = {err:.6e}")
    assert err < 1e-3


def test_mhc_and_rmsnorm(ks: KernelSuite, reader: CheckpointReader, dev: torch.device):
    print("\n=== Test 2: HcMixSideStream (20-iter Sinkhorn) & RmsQuant5120 ===")
    R = ks.rows
    s = torch.cuda.current_stream(dev).cuda_stream
    torch.manual_seed(7)
    res = torch.randn((R, 4, C.HID), dtype=torch.bfloat16, device=dev) * 0.5
    hc_fn = reader.read("layers.0.hc_attn_fn").to(dev, dtype=torch.float32)
    hc_scale = reader.read("layers.0.hc_attn_scale").to(dev, dtype=torch.float32)
    hc_base = reader.read("layers.0.hc_attn_base").to(dev, dtype=torch.float32)
    norm_w = reader.read("layers.0.attn_norm.weight").to(dev, dtype=torch.bfloat16)

    parts = torch.empty((80, R, 24), dtype=torch.float32, device=dev)
    sq = torch.empty((R, 80), dtype=torch.float32, device=dev)
    pre_out = torch.empty((R, 4), dtype=torch.float32, device=dev)
    post_out = torch.empty((R, 4), dtype=torch.float32, device=dev)
    comb_out = torch.empty((R, 16), dtype=torch.float32, device=dev)
    assert ks.mhc.HcMixSideStream(res.data_ptr(), hc_fn.data_ptr(), hc_scale.data_ptr(), hc_base.data_ptr(),
                                  parts.data_ptr(), sq.data_ptr(), pre_out.data_ptr(), post_out.data_ptr(),
                                  comb_out.data_ptr(), s) == 0

    xf = res.view(1, R, -1).float()
    rsqrt = torch.rsqrt(xf.square().mean(-1, keepdim=True) + C.RMS_EPS)
    mixes = F.linear(xf, hc_fn) * rsqrt
    r_pre, r_post, r_comb = ref_kernel.hc_split_sinkhorn(mixes, hc_scale, hc_base, 4, 20, C.HC_EPS)
    e_pre = rel_l2(pre_out, r_pre.squeeze(0))
    e_post = rel_l2(post_out, r_post.squeeze(0))
    e_comb = rel_l2(comb_out.view(R, 4, 4), r_comb.squeeze(0))
    print(f"  HcMixSideStream rel_l2: pre={e_pre:.3e}, post={e_post:.3e}, comb={e_comb:.3e}")
    assert max(e_pre, e_post, e_comb) < 1e-5

    from nexrt.models.deepseek_v4_1_flash.weights import _pack_hc_oz2
    hc_fn_oz2 = _pack_hc_oz2(hc_fn)
    pre_oz = torch.empty_like(pre_out)
    post_oz = torch.empty_like(post_out)
    comb_oz = torch.empty_like(comb_out)
    assert ks.mhc.HcMixFusedOz2(res.data_ptr(), hc_fn_oz2.data_ptr(), hc_scale.data_ptr(), hc_base.data_ptr(),
                                parts.data_ptr(), sq.data_ptr(), 0, pre_oz.data_ptr(), post_oz.data_ptr(),
                                comb_oz.data_ptr(), 32, s) == 0
    e_pre_oz = rel_l2(pre_oz, r_pre.squeeze(0))
    e_post_oz = rel_l2(post_oz, r_post.squeeze(0))
    e_comb_oz = rel_l2(comb_oz.view(R, 4, 4), r_comb.squeeze(0))
    print(f"  HcMixFusedOz2 rel_l2:   pre={e_pre_oz:.3e}, post={e_post_oz:.3e}, comb={e_comb_oz:.3e}")
    assert max(e_pre_oz, e_post_oz, e_comb_oz) < 1e-5

    # RmsQuant5120 with CollapseRes=1
    out_bf = torch.empty((R, C.HID), dtype=torch.bfloat16, device=dev)
    out_q = torch.empty((R, C.HID), dtype=torch.uint8, device=dev)
    out_s = torch.empty((R, 160), dtype=torch.uint8, device=dev)
    assert ks.mhc.RmsQuant5120(res.data_ptr(), pre_out.data_ptr(), 0, norm_w.data_ptr(),
                               out_bf.data_ptr(), out_q.data_ptr(), out_s.data_ptr(), 0, 1, 1, s) == 0
    r_col = (pre_out.unsqueeze(-1) * res.float()).sum(dim=1).to(torch.bfloat16)
    r_norm = (norm_w * (r_col.float() * torch.rsqrt(r_col.float().square().mean(-1, keepdim=True) + C.RMS_EPS))).to(torch.bfloat16)
    err = rel_l2(out_bf, r_norm)
    print(f"  RmsQuant5120(CollapseRes=1) rel_l2 = {err:.3e}")
    assert err < 1e-3


def test_moe_layer(ks: KernelSuite, reader: CheckpointReader, dev: torch.device, prefix: str, n_exp: int, topk: int):
    print(f"\n=== Test 3: MoE ({prefix}, E={n_exp}, topk={topk}) vs Official FP4/FP8 ===")
    R = ks.rows
    tile_rows = ((R + 7) // 8) * 8
    slots = topk + 1
    s = torch.cuda.current_stream(dev).cuda_stream
    torch.manual_seed(123)
    x = torch.randn((R, C.HID), dtype=torch.bfloat16, device=dev) * 0.5

    # Load TP8 rank=0 slice of real weights
    gate_w = reader.read(f"{prefix}.ffn.gate.weight").to(dev, dtype=torch.bfloat16)
    gate_bias = reader.read(f"{prefix}.ffn.gate.bias").to(dev, dtype=torch.float32)

    r_sl = slice(0, C.RINTER)
    rs_sl = slice(0, C.RINTER // 32)
    w2_c_sl = slice(0, C.RINTER // 2)
    sh_w1 = reader.read(f"{prefix}.ffn.shared_experts.w1.weight", row_slice=r_sl).view(torch.uint8)
    sh_w3 = reader.read(f"{prefix}.ffn.shared_experts.w3.weight", row_slice=r_sl).view(torch.uint8)
    sh_s1 = reader.read(f"{prefix}.ffn.shared_experts.w1.scale", row_slice=rs_sl).view(torch.uint8)
    sh_s3 = reader.read(f"{prefix}.ffn.shared_experts.w3.scale", row_slice=rs_sl).view(torch.uint8)
    sh_w13 = torch.cat([sh_w1, sh_w3], dim=0).to(dev).contiguous()
    sh_s13 = torch.cat([sh_s1, sh_s3], dim=0).to(dev).contiguous()
    sh_w2 = _as_u8(reader.read(f"{prefix}.ffn.shared_experts.w2.weight", col_slice=r_sl), dev)
    sh_s2 = _as_u8(reader.read(f"{prefix}.ffn.shared_experts.w2.scale", col_slice=rs_sl), dev)

    raw_w13 = torch.empty((n_exp, C.W13_ROWS, C.HID // 2), dtype=torch.uint8)
    raw_s13 = torch.empty((n_exp, C.W13_ROWS, C.HID // 32), dtype=torch.uint8)
    raw_w2 = torch.empty((n_exp, C.HID, C.RINTER // 2), dtype=torch.uint8)
    raw_s2 = torch.empty((n_exp, C.HID, C.RINTER // 32), dtype=torch.uint8)
    for e in range(n_exp):
        ep = f"{prefix}.ffn.experts.{e}"
        raw_w13[e, : C.RINTER] = reader.read(f"{ep}.w1.weight", row_slice=r_sl).view(torch.uint8)
        raw_w13[e, C.RINTER :] = reader.read(f"{ep}.w3.weight", row_slice=r_sl).view(torch.uint8)
        raw_s13[e, : C.RINTER] = reader.read(f"{ep}.w1.scale", row_slice=r_sl).view(torch.uint8)
        raw_s13[e, C.RINTER :] = reader.read(f"{ep}.w3.scale", row_slice=r_sl).view(torch.uint8)
        raw_w2[e] = reader.read(f"{ep}.w2.weight", col_slice=w2_c_sl).view(torch.uint8)
        raw_s2[e] = reader.read(f"{ep}.w2.scale", col_slice=rs_sl).view(torch.uint8)

    w13_gpu, s13_gpu = raw_w13.to(dev), raw_s13.to(dev)
    w2_gpu, s2_gpu = raw_w2.to(dev), raw_s2.to(dev)
    w13_q, w13_d, w13_ws = _pack_mxfp4_experts_gpu(ks.moe, w13_gpu, s13_gpu, n_exp, C.W13_ROWS, C.HID)
    w2_q, w2_d, w2_ws = _pack_mxfp4_experts_gpu(ks.moe, w2_gpu, s2_gpu, n_exp, C.HID, C.RINTER)

    # Quantize x per-32 for shared expert
    x_q = torch.empty((R, C.HID), dtype=torch.uint8, device=dev)
    x_s = torch.empty((R, 160), dtype=torch.uint8, device=dev)
    assert ks.fp8.Quantize32E8M0(x.data_ptr(), x_q.data_ptr(), x_s.data_ptr(), R, C.HID, s) == 0

    max_chunks = R * topk
    gu_slots = max(max_chunks * 5, 180)
    router_parts = torch.empty((20, R, n_exp), dtype=torch.float32, device=dev)
    topk_ids = torch.empty((R, topk), dtype=torch.int32, device=dev)
    topk_weights = torch.empty((R, topk), dtype=torch.float32, device=dev)
    chunks = torch.empty((max_chunks * 16,), dtype=torch.int32, device=dev)
    plan = torch.zeros((R * 6 + 32,), dtype=torch.int32, device=dev)
    rxq = torch.empty((R, C.HID), dtype=torch.uint8, device=dev)
    rxs = torch.empty((R,), dtype=torch.float32, device=dev)
    gu = torch.empty((gu_slots, 8, C.W13_ROWS), dtype=torch.float32, device=dev)
    hq = torch.empty((max_chunks, 8, C.RINTER), dtype=torch.uint8, device=dev)
    hs = torch.empty((max_chunks, 8), dtype=torch.float32, device=dev)
    sparts = torch.empty((10, R, C.W13_ROWS), dtype=torch.float32, device=dev)
    shq = torch.empty((R, C.RINTER), dtype=torch.uint8, device=dev)
    shs = torch.empty((R, 9), dtype=torch.uint8, device=dev)
    partial = torch.zeros((R, slots, C.HID), dtype=torch.bfloat16, device=dev)

    assert ks.moe.MoeRouterAndPlan(
        x.data_ptr(), gate_w.data_ptr(), gate_bias.data_ptr(),
        router_parts.data_ptr(), topk_ids.data_ptr(), topk_weights.data_ptr(),
        chunks.data_ptr(), plan.data_ptr(), rxq.data_ptr(), rxs.data_ptr(),
        n_exp, topk, s,
    ) == 0

    args = MoeKernelArgs(
        w13=w13_q.data_ptr(), d13=w13_d.data_ptr(), n13=w13_ws.data_ptr(),
        w2=w2_q.data_ptr(), d2=w2_d.data_ptr(), n2=w2_ws.data_ptr(),
        sw13=sh_w13.data_ptr(), sw13s=sh_s13.data_ptr(), sw2=sh_w2.data_ptr(), sw2s=sh_s2.data_ptr(),
        rxq=rxq.data_ptr(), rxs=rxs.data_ptr(), shxq=x_q.data_ptr(), shxs=x_s.data_ptr(),
        gu=gu.data_ptr(), hq=hq.data_ptr(), hs=hs.data_ptr(), sparts=sparts.data_ptr(),
        shq=shq.data_ptr(), shs=shs.data_ptr(), partial=partial.data_ptr(),
        chunks=chunks.data_ptr(), plan=plan.data_ptr(),
    )
    assert ks.moe.MoeRunExperts(ctypes.byref(args), slots, s) == 0
    torch.cuda.synchronize(dev)

    # Exact official reference (TP8 rank-0 partial!)
    scores = F.softplus(F.linear(x.float(), gate_w.float())).sqrt()
    ref_ids = (scores + gate_bias).topk(topk, dim=-1).indices
    ref_w = scores.gather(1, ref_ids)
    ref_w = ref_w / (ref_w.sum(dim=-1, keepdim=True) + 1e-20) * C.ROUTE_SCALE

    # Check router parity
    n_chunks = plan[0].item()
    our_ids = topk_ids.long()
    our_w = topk_weights
    id_match = (our_ids == ref_ids).all().item()
    w_err = rel_l2(our_w, ref_w)
    print(f"  Router: n_chunks={n_chunks}, l1_ks={plan[1].item()}, l2_tpt={plan[3].item()}, exact_id_match={id_match}, weight_rel_l2={w_err:.3e}")
    assert id_match and w_err < 1e-4

    # Check shared expert partial (slot = topk)
    sh_g_ref = ref_fp8_linear(x, sh_w1.to(dev), sh_s1.to(dev)).float().clamp(max=C.SWIGLU_LIMIT)
    sh_u_ref = ref_fp8_linear(x, sh_w3.to(dev), sh_s3.to(dev)).float().clamp(min=-C.SWIGLU_LIMIT, max=C.SWIGLU_LIMIT)
    sh_mid = (F.silu(sh_g_ref) * sh_u_ref).to(torch.bfloat16)
    sh_out_ref = ref_fp8_linear(sh_mid, sh_w2, sh_s2)
    sh_err = rel_l2(partial[:, topk], sh_out_ref)
    print(f"  Shared expert partial rel_l2 = {sh_err:.4e}")
    assert sh_err < 3e-3

    # Check routed experts partial sum against official fp4_gemm (per-32 FP8 act)
    routed_ref = torch.zeros((R, C.HID), dtype=torch.float32, device=dev)
    xq_ref, xs_ref = ref_act_quant_32_e8m0(x)
    for r in range(R):
        for k in range(topk):
            e = ref_ids[r, k].item()
            w1_e = w13_gpu[e, : C.RINTER].view(torch.float4_e2m1fn_x2)
            s1_e = s13_gpu[e, : C.RINTER].view(torch.float8_e8m0fnu)
            w3_e = w13_gpu[e, C.RINTER :].view(torch.float4_e2m1fn_x2)
            s3_e = s13_gpu[e, C.RINTER :].view(torch.float8_e8m0fnu)
            w2_e = w2_gpu[e].view(torch.float4_e2m1fn_x2)
            s2_e = s2_gpu[e].view(torch.float8_e8m0fnu)
            g = ref_kernel.fp4_gemm(xq_ref[r : r + 1], xs_ref[r : r + 1], w1_e, s1_e, torch.float8_e8m0fnu, 32).float()
            u = ref_kernel.fp4_gemm(xq_ref[r : r + 1], xs_ref[r : r + 1], w3_e, s3_e, torch.float8_e8m0fnu, 32).float()
            g = g.clamp(max=C.SWIGLU_LIMIT)
            u = u.clamp(min=-C.SWIGLU_LIMIT, max=C.SWIGLU_LIMIT)
            mid = (ref_w[r, k] * F.silu(g) * u).to(torch.bfloat16)
            mq, ms = ref_act_quant_32_e8m0(mid)
            y = ref_kernel.fp4_gemm(mq, ms, w2_e, s2_e, torch.float8_e8m0fnu, 32).float()
            routed_ref[r] += y.squeeze(0)

    routed_our = partial[:, :topk].float().sum(dim=1)
    r_err = rel_l2(routed_our, routed_ref)
    tot_err = rel_l2(partial.float().sum(dim=1), routed_ref + sh_out_ref.float())
    print(f"  Routed MXFP4 partial rel_l2 = {r_err:.4e} | Total MoE partial rel_l2 = {tot_err:.4e}")
    assert r_err < 8.5e-2 and tot_err < 6.0e-2


def test_attention_indexer_compressor(ks: KernelSuite, reader: CheckpointReader, dev: torch.device):
    print("\n=== Test 4: Attention, Compressor (R2/R1), MXFP4 Indexer, Candidate Blocks, Split-64 Core ===")
    R = ks.rows
    s = torch.cuda.current_stream(dev).cuda_stream
    torch.manual_seed(99)

    # Test Layer 2 (ratio=2 KV+index source) at seq_len=1024 (512 compressed keys + 128 window keys)
    seq_len = 1024
    max_comp_cap = 2048
    win_freqs = precompute_rope_cos_sin(64, max_comp_cap, 0, C.ROPE_THETA, C.YARN_FACTOR, C.YARN_BETA_FAST, C.YARN_BETA_SLOW, dev)
    comp_freqs = precompute_rope_cos_sin(64, max_comp_cap, C.YARN_ORIG_MAX_POS, C.COMPRESS_ROPE_THETA, C.YARN_FACTOR, C.YARN_BETA_FAST, C.YARN_BETA_SLOW, dev)
    ref_comp_freqs = ref_model.precompute_freqs_cis(64, max_comp_cap, C.YARN_ORIG_MAX_POS, C.COMPRESS_ROPE_THETA, C.YARN_FACTOR, C.YARN_BETA_FAST, C.YARN_BETA_SLOW).to(dev)

    # Synthetic historical window ring + compressed KV + index K
    ring = torch.zeros((1, C.SPEC_WINDOW_SLOTS, 512), dtype=torch.bfloat16, device=dev)
    hist_win = torch.randn((128, 512), dtype=torch.bfloat16, device=dev) * 0.5
    ref_kernel.act_quant(hist_win, 32, "ue8m0", torch.float8_e8m0fnu, inplace=True)
    for p in range(seq_len - 128, seq_len):
        ring[0, p % C.SPEC_WINDOW_SLOTS] = hist_win[p - (seq_len - 128)]

    # Build 600 historical compressed KV (NVFP4 block=16 E4M3) & index K (MXFP4 block=32 E8M0)
    n_hist_comp = seq_len // 2  # 512
    hist_ckv_bf = torch.randn((n_hist_comp, 512), dtype=torch.bfloat16, device=dev) * 0.5
    ckv_q_ref, ckv_s_ref = ref_kernel.fp4_act_quant(hist_ckv_bf, 16, False, torch.float8_e4m3fn)
    ckv_deq_ref = hist_ckv_bf.clone()
    ref_kernel.fp4_act_quant(ckv_deq_ref, 16, True, torch.float8_e4m3fn)

    ckv_data = torch.zeros((1, max_comp_cap, 256), dtype=torch.uint8, device=dev)
    ckv_scale = torch.zeros((1, max_comp_cap, 32), dtype=torch.uint8, device=dev)
    ckv_data[0, :n_hist_comp] = ckv_q_ref.view(torch.uint8)
    ckv_scale[0, :n_hist_comp] = ckv_s_ref.view(torch.uint8)

    hist_ik_bf = torch.randn((n_hist_comp, 128), dtype=torch.bfloat16, device=dev) * 0.5
    ik_q_ref, ik_s_ref = ref_kernel.fp4_act_quant(hist_ik_bf, 32, False, torch.float8_e8m0fnu)
    ik_deq_ref = hist_ik_bf.clone()
    ref_kernel.fp4_act_quant(ik_deq_ref, 32, True, torch.float8_e8m0fnu)

    ik_data = torch.zeros((1, max_comp_cap, 64), dtype=torch.uint8, device=dev)
    ik_scale = torch.zeros((1, max_comp_cap, 4), dtype=torch.uint8, device=dev)
    ik_data[0, :n_hist_comp] = ik_q_ref.view(torch.uint8)
    ik_scale[0, :n_hist_comp] = ik_s_ref.view(torch.uint8)

    # Now test IndexQPrepare + IndexScoreAndSelect on R rows at seq_len=1024
    seq_lens = torch.tensor([seq_len], dtype=torch.int32, device=dev)
    rope_rows = comp_freqs[seq_len : seq_len + R].contiguous()
    wqb_out = torch.randn((R, 32, 128), dtype=torch.bfloat16, device=dev) * 0.5
    wproj_out = torch.randn((R, 32), dtype=torch.float32, device=dev) * 0.5

    iq_data = torch.empty((R, 32, 64), dtype=torch.uint8, device=dev)
    iq_scale = torch.empty((R, 32, 4), dtype=torch.uint8, device=dev)
    iweights = torch.empty((R, 32), dtype=torch.float32, device=dev)
    assert ks.attn.IndexQPrepare(wqb_out.data_ptr(), wproj_out.data_ptr(), rope_rows.data_ptr(),
                                 iq_data.data_ptr(), iq_scale.data_ptr(), iweights.data_ptr(), s) == 0

    scores_buf = torch.empty((R, max_comp_cap), dtype=torch.float32, device=dev)
    topk_out = torch.empty((R, 512), dtype=torch.int32, device=dev)
    # Note: for row m=0..5 at seq_len=1024 (even!), comp_len = (1024 + m + 1) // 2 = 512, 513, 513, 514, 514, 515.
    # Populate slots 512..514 so they're valid too!
    for slot in range(512, 516):
        ckv_data[0, slot] = ckv_data[0, slot - 512]
        ckv_scale[0, slot] = ckv_scale[0, slot - 512]
        ik_data[0, slot] = ik_data[0, slot - 512]
        ik_scale[0, slot] = ik_scale[0, slot - 512]

    assert ks.attn.IndexScoreAndSelect(
        iq_data.data_ptr(), iq_scale.data_ptr(), iweights.data_ptr(),
        ik_data.data_ptr(), ik_scale.data_ptr(), seq_lens.data_ptr(),
        0, 2, 0, 0, R, max_comp_cap, max_comp_cap,
        scores_buf.data_ptr(), 0, 0, topk_out.data_ptr(), s,
    ) == 0

    # Reference indexer scores for row 0 (comp_len = 512)
    q_ref = wqb_out[:1].unsqueeze(0).clone()  # [B=1, S=1, H=32, D=128]
    ref_model.apply_rotary_emb(q_ref[..., -64:], ref_comp_freqs[seq_len : seq_len + 1])
    ref_kernel.fp4_act_quant(q_ref, 32, True, torch.float8_e8m0fnu)
    w_ref = wproj_out[:1] * (1.0 / 64.0)
    sc_ref = (torch.einsum("shd,td->sht", q_ref.squeeze(0).float(), ik_deq_ref.float()).relu() * w_ref.unsqueeze(-1)).sum(dim=1)[0]
    sc_err = rel_l2(scores_buf[0, :512], sc_ref)
    print(f"  IndexScoreV41(row 0, 512 keys) rel_l2 = {sc_err:.4e}")
    assert sc_err < 2e-3

    # Test SparseAttnAndQuant (window 128 + compressed top-512 + sink + inv_RoPE + FP8-32 quant!)
    q_attn = torch.randn((R, 8, 512), dtype=torch.bfloat16, device=dev) * 0.5
    attn_sink = reader.read("layers.2.attn.attn_sink", row_slice=slice(0, 8)).to(dev, dtype=torch.float32)
    # Write speculative window KV for positions seq_len .. seq_len + R - 1
    spec_kv = torch.randn((R, 512), dtype=torch.bfloat16, device=dev) * 0.5
    ref_kernel.act_quant(spec_kv, 32, "ue8m0", torch.float8_e8m0fnu, inplace=True)
    for m in range(R):
        ring[0, (seq_len + m) % C.SPEC_WINDOW_SLOTS] = spec_kv[m]

    o_parts = torch.empty((R, 20, 8, 512), dtype=torch.float32, device=dev)
    m_parts = torch.empty((R, 20, 8), dtype=torch.float32, device=dev)
    l_parts = torch.empty((R, 20, 8), dtype=torch.float32, device=dev)
    oq = torch.empty((R, 8 * 512), dtype=torch.uint8, device=dev)
    os_ = torch.empty((R, 8 * 16), dtype=torch.uint8, device=dev)
    assert ks.attn.SparseAttnAndQuant(
        q_attn.data_ptr(), ring.data_ptr(), 0,
        ckv_data.data_ptr(), ckv_scale.data_ptr(), topk_out.data_ptr(),
        seq_lens.data_ptr(), attn_sink.data_ptr(), rope_rows.data_ptr(),
        1, 0, R, max_comp_cap, 512.0 ** -0.5,
        o_parts.data_ptr(), m_parts.data_ptr(), l_parts.data_ptr(),
        oq.data_ptr(), os_.data_ptr(), s,
    ) == 0
    torch.cuda.synchronize(dev)

    # Exact official reference for row 0 (position seq_len: window [seq_len-127 .. seq_len] + topk_out[0])
    win_keys = torch.stack([ring[0, p % C.SPEC_WINDOW_SLOTS] for p in range(seq_len - 127, seq_len + 1)], dim=0)
    kv_cat = torch.cat([win_keys, ckv_deq_ref], dim=0).unsqueeze(0)  # [1, 128 + 512, 512]
    tidx = torch.cat([torch.arange(128, dtype=torch.int32, device=dev), topk_out[0] + 128]).view(1, 1, -1)
    o_ref = ref_kernel.sparse_attn(q_attn[:1].unsqueeze(0), kv_cat, attn_sink, tidx, 512.0 ** -0.5)
    ref_model.apply_rotary_emb(o_ref[..., -64:], ref_comp_freqs[seq_len : seq_len + 1], inverse=True)
    ref_kernel.act_quant(o_ref, 32, "ue8m0", torch.float8_e8m0fnu, inplace=True)

    # Dequant our oq/os_ for row 0
    o_our = (oq[0].view(torch.float8_e4m3fn).float().view(8, 16, 32) * os_[0].view(torch.float8_e8m0fnu).float().view(8, 16, 1)).view(8, 512)
    attn_err = rel_l2(o_our, o_ref.squeeze(0).squeeze(0))
    print(f"  SparseAttnAndQuant(L2, Split-32 win128+comp512+sink+invRoPE+Q32) rel_l2 = {attn_err:.4e}")
    assert attn_err < 1.5e-2

    # Test 1024-thread 2-pass 11-bit Radix SelectTop512 + Multi-Query IndexScore at seq_len=8192 (4096 keys > 512!)
    seq8 = 8192
    cap8 = 8192
    ik_bf8 = torch.randn((4096 + 8, 128), dtype=torch.bfloat16, device=dev) * 0.5
    ik_q8, ik_s8 = ref_kernel.fp4_act_quant(ik_bf8, 32, False, torch.float8_e8m0fnu)
    ik_d8 = torch.zeros((1, cap8, 64), dtype=torch.uint8, device=dev)
    ik_sc8 = torch.zeros((1, cap8, 4), dtype=torch.uint8, device=dev)
    ik_d8[0, :4104] = ik_q8.view(torch.uint8)
    ik_sc8[0, :4104] = ik_s8.view(torch.uint8)
    sl8 = torch.tensor([seq8], dtype=torch.int32, device=dev)
    sc8 = torch.empty((R, 4096 + 64), dtype=torch.float32, device=dev)
    tk8 = torch.empty((R, 512), dtype=torch.int32, device=dev)
    assert ks.attn.IndexScoreAndSelect(
        iq_data.data_ptr(), iq_scale.data_ptr(), iweights.data_ptr(),
        ik_d8.data_ptr(), ik_sc8.data_ptr(), sl8.data_ptr(),
        0, 2, 0, 0, R, cap8, 4096 + 64,
        sc8.data_ptr(), 0, 0, tk8.data_ptr(), s,
    ) == 0
    torch.cuda.synchronize(dev)
    # Verify exact sorted top-512 match against torch.topk on sc8 for ALL rows!
    for r in range(R):
        cl = (seq8 + r + 1) // 2
        ref_tk = torch.topk(sc8[r, :cl], 512).indices.sort().values.to(torch.int32)
        our_tk = tk8[r]
        # Check set equality (or exact match when no float ties at boundary)
        min_ref = sc8[r, ref_tk.long()].min().item()
        min_our = sc8[r, our_tk.long()].min().item()
        is_sorted = bool((our_tk[:-1] < our_tk[1:]).all().item())
        assert is_sorted, f"Row {r} topk not strictly sorted!"
        assert abs(min_ref - min_our) < 1e-6, f"Row {r} threshold mismatch: {min_ref} vs {min_our}"
    print(f"  SelectTop512(seq=8192, n=4096, 1024T 2-pass 11-bit radix): ALL {R} rows exact & sorted!")


def main():
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    torch.set_default_dtype(torch.bfloat16)
    ks = KernelSuite(rows=6, batch_size=1, need_dspark=True)
    reader = CheckpointReader(C.CKPT_DIR)
    test_fp8_gemm_and_rope(ks, reader, dev)
    test_mhc_and_rmsnorm(ks, reader, dev)
    test_moe_layer(ks, reader, dev, "layers.0", 384, 6)
    test_moe_layer(ks, reader, dev, "mtp.0", 128, 3)
    test_attention_indexer_compressor(ks, reader, dev)
    # Also verify BS=4 (rows=24) MoE + HcMix (tests l1_ksplits=1, multi-chunk, BF16 RouterSplit tiling!)
    ks4 = KernelSuite(rows=24, batch_size=4, need_dspark=False)
    test_mhc_and_rmsnorm(ks4, reader, dev)
    test_moe_layer(ks4, reader, dev, "layers.0", 384, 6)
    reader.close()
    print("\nALL SINGLE-GPU UNIT PARITY TESTS (BS=1 & BS=4) PASSED!")


if __name__ == "__main__":
    main()
