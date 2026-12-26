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

"""The bs=3 step of the BF16 checkpoint at TP=2 on SGLang's own tensors: three requests of an SGLang
decode batch, one token each, in ONE step graph -- the rows run side by side, not one after the
other.

Rows n = 0, 1, 2 are the three requests (step records rec[n], kernels/common/sgl_b3.cuh); each reads
and writes its own state in SGLang's pools (KV rows through req_to_token[req_n], GDN states at its
mamba slot). Per layer:
  GDN        SglBmGdnFrontRing<3> (the 1-row ring projection with three rows: the weights streamed
             once, per-request conv epilogue) -> SglBmGdnCoreWide<3> (a warp per four value columns
             of one request, its state rows in the PDL prologue) -> SglBmLinearOProj<3> (the 1-row
             o_proj with three rows: three LL packets per warp's two rows)
  attention  SglBmAttnQkvRing<3> -> SglBmNormRope<3> -> SglBmAttn<3> (packed split attention: the
             three requests' 64-key tiles over the 132 split CTAs in proportion) ->
             SglBmAttnOProj<3>
  MoE        the template-component MoE at M = 3 (kernels/moe/qwen3_5_35b_a3b_tc_moe_ctypes.cu):
             TcRouter (a warp per (router row, request)) -> TcL1Item (a CTA per (expert, 4 h rows),
             weights in registers, each expert streamed once for every request that chose it) ->
             TcL2 (the union of the three rows' experts in request order through a register ring,
             then the LL reduce + residual add)
then the M=4 head (final norm + lm_head, four rows) and the M-row sampler SglBmSample<3> (the three
rows in one launch). Per request, the projections, o_proj, router, MoE L1, GDN core, norm-RoPE and
sampler are bitwise the 1-row kernels', and so is the MoE L2 unless the request shares an expert
with an earlier one; the attention split and the four-row head differ by rounding. Row 3 of the
four-row kernels is dead (common/sgl_b3.cuh).

The graph is the third one of SglDecodeEngine(..., bs3=True): step_batch sends a batch of exactly
three requests whose sampling is plain (sgl_b2.plain_sampling: greedy or T > 0 without top-k / top-p
/ min-p, no top-N or token-id log-probabilities) here, and any other batch elsewhere (sgl_engine).
"""

from __future__ import annotations

import struct

import torch
import torch.distributed as dist

from nexrt.models.qwen3_5_35b_a3b.bf16_blocks import (
    CF,
    CI,
    CLL,
    HEAD_ROWS,
    VP,
    LlInbox,
    _check,
    _lib,
    _p,
    _pdl,
    _sp,
)
from nexrt.models.qwen3_5_35b_a3b.config import EPS, HID, N_LAYERS
from nexrt.models.qwen3_5_35b_a3b.sgl_b2 import plain_sampling
from nexrt.models.qwen3_5_35b_a3b.sgl_engine import (
    CACHE_LEN,
    EMBED_ROWS,
    STEP_WORDS,
    W_BUDGET,
    W_DONE,
    W_EMITTED,
    W_POS,
    W_REQ,
    W_SEED_HI,
    W_SEED_LO,
    W_TEMPERATURE,
    W_TOKEN,
    _f32_bits,
    _i32,
    _step_min_new,
)

B = 3  # live rows
RECORDS = 4  # record block rows (one dead)
# Argument images of the border kernels (kernels/util/qwen3_5_35b_a3b_sgl_bm_bridge_ctypes.cu).
_STEP_IN = "<96iQQ6i"
_STEP_OUT = "<10Q2i"


class SglB3Engine:
    """The bs=3 step graph on SGLang's tensors (see the module docstring), next to the 1-row engine
    `base` (its model views, RoPE tables, bridge and pinned error word)."""

    def __init__(self, base, out_capacity=B):
        self.base = base
        self.out_capacity = int(out_capacity)  # sampler output slots (step_batch uses 0, 1, 2)
        self.rank, self.world, self.dev = base.rank, base.world, base.dev
        dev, bf, f32, i32 = self.dev, torch.bfloat16, torch.float32, torch.int32
        m = base.model

        # --- kernels: the bs=3 forms, the M=4 head and embed (four independent rows) ---
        self.gl = _lib("linear_attn", "qwen3_5_35b_a3b_sgl_bm_gdn_ctypes", hopper=True)
        self.gl.Qwen35A3bSglBmGdnFrontLaunch.argtypes = [CI] + [VP] * 15 + [CF, CI, VP]
        self.gl.Qwen35A3bSglBmGdnCoreLaunch.argtypes = [CI] + [VP] * 6 + [CI, VP]
        self.lo = _lib("linear_attn", "qwen3_5_35b_a3b_sgl_bm_linear_o_proj_ctypes")
        self.lo.Qwen35A3bSglBmLinearOProjLaunch.argtypes = (
            [CI] + [VP] * 7 + [CI, CI, VP, VP, CLL, CI, VP]
        )
        self.lo.Qwen35A3bSglBmOProjLlInboxBytes.argtypes = [CI]
        self.lo.Qwen35A3bSglBmOProjLlInboxBytes.restype = CLL
        self.al = _lib(
            "full_attn", "qwen3_5_35b_a3b_sgl_bm_attn_ctypes", hopper=True, link_cuda=True
        )
        self.al.Qwen35A3bSglBmAttnQkvLaunch.argtypes = [CI] + [VP] * 9 + [CLL, CF, CI, VP]
        self.al.Qwen35A3bSglBmNormRopeLaunch.argtypes = [CI] + [VP] * 9 + [CLL, CI, VP]
        self.al.Qwen35A3bSglBmAttnLaunch.argtypes = [CI] + [VP] * 5 + [CLL] + [VP] * 6 + [CI, VP]
        self.ao = _lib("full_attn", "qwen3_5_35b_a3b_sgl_bm_attn_o_proj_ctypes")
        self.ao.Qwen35A3bSglBmAttnOProjLaunch.argtypes = (
            [CI] + [VP] * 6 + [CI, CI, VP, VP, CLL, CI, VP]
        )
        self.ml = _lib("moe", "qwen3_5_35b_a3b_tc_moe_ctypes", hopper=True)
        self.ml.Qwen35A3bTcRouterLaunch.argtypes = [CI] + [VP] * 6 + [CF, VP, CLL, CI, VP]
        self.ml.Qwen35A3bTcMoeL1Launch.argtypes = [CI, CI] + [VP] * 6 + [CI, VP, CI, CI, VP]
        self.ml.Qwen35A3bTcMoeL2Launch.argtypes = [CI, CI] + [VP] * 7 + [CI, CI, VP, CI, VP]
        self.ml.Qwen35A3bTcMoeInboxBytes.argtypes = [CI, CI]
        self.ml.Qwen35A3bTcMoeInboxBytes.restype = CLL
        self.sl = _lib("head", "qwen3_5_35b_a3b_sgl_bm_sampler_ctypes")
        self.sl.Qwen35A3bSglBmSampleLaunch.argtypes = (
            [CI] + [VP] * 4 + [CI] + [VP] * 4 + [CI, CI, VP]
        )
        self.sl.Qwen35A3bSglBmSampleInboxBytes.argtypes = [CI]
        self.sl.Qwen35A3bSglBmSamplePartWords.argtypes = [CI]
        self.sl.Qwen35A3bSglBmSampleInboxBytes.restype = CLL
        self.bl = _lib("util", "qwen3_5_35b_a3b_sgl_bm_bridge_ctypes")
        self.bl.Qwen35A3bSglBmStepInLaunch.argtypes = [CI] + [VP] * 3
        self.bl.Qwen35A3bSglBmStepInArgsBytes.argtypes = [CI]
        self.bl.Qwen35A3bSglBmStepOutLaunch.argtypes = [CI] + [VP] * 2
        self.m4h = _lib("head", "qwen3_5_35b_a3b_sgl_m4_head_ctypes", hopper=True)
        self.m4h.Qwen35A3bSglM4HeadLaunch.argtypes = [VP] * 5 + [CF, CI, VP]
        self.m4e = _lib("embed", "qwen3_5_35b_a3b_sgl_m4_embed_ctypes", hopper=True)
        self.m4e.Qwen35A3bSglM4EmbedLaunch.argtypes = [VP, VP, CI, VP, VP, VP, VP, CI, CI, CI, VP]
        self.m4e.Qwen35A3bSglM4EmbedInboxBytes.restype = CLL
        for f in (
            self.gl.Qwen35A3bSglBmGdnFrontLaunch,
            self.gl.Qwen35A3bSglBmGdnCoreLaunch,
            self.lo.Qwen35A3bSglBmLinearOProjLaunch,
            self.al.Qwen35A3bSglBmAttnQkvLaunch,
            self.al.Qwen35A3bSglBmNormRopeLaunch,
            self.al.Qwen35A3bSglBmAttnLaunch,
            self.al.Qwen35A3bSglBmAttnSplits,
            self.ao.Qwen35A3bSglBmAttnOProjLaunch,
            self.ml.Qwen35A3bTcRouterLaunch,
            self.ml.Qwen35A3bTcMoeL1Launch,
            self.ml.Qwen35A3bTcMoeL2Launch,
            self.sl.Qwen35A3bSglBmSampleLaunch,
            self.sl.Qwen35A3bSglBmSamplePartWords,
            self.bl.Qwen35A3bSglBmStepInLaunch,
            self.bl.Qwen35A3bSglBmStepOutLaunch,
            self.bl.Qwen35A3bSglBmStepInArgsBytes,
            self.bl.Qwen35A3bSglBmStepOutArgsBytes,
            self.m4h.Qwen35A3bSglM4HeadLaunch,
            self.m4e.Qwen35A3bSglM4EmbedLaunch,
        ):
            f.restype = CI
        if self.bl.Qwen35A3bSglBmStepInArgsBytes(B) != struct.calcsize(
            _STEP_IN
        ) or self.bl.Qwen35A3bSglBmStepOutArgsBytes() != struct.calcsize(_STEP_OUT):
            raise RuntimeError("the bs=3 border kernels' argument layout does not match sgl_b3.py")
        self.splits = self.al.Qwen35A3bSglBmAttnSplits()
        # --- records: rows 0..2 live, row 3 dead (done, token 0) ---
        self.rec = torch.zeros(RECORDS, STEP_WORDS, dtype=i32, device=dev)
        self.rec[:, W_DONE] = 1
        # sticky errors: embed, GDN o_proj, attention o_proj, attention, MoE
        self.status = torch.zeros(8, dtype=i32, device=dev)

        # --- activations (four rows where a four-row kernel reads them; row 3 stays zero) ---
        self.x4 = torch.zeros(RECORDS, HID, dtype=bf, device=dev)
        self.qkv3 = torch.zeros(B, 4096, dtype=bf, device=dev)
        self.z4 = torch.zeros(RECORDS, 2048, dtype=bf, device=dev)
        self.beta3 = torch.zeros(B, 16, dtype=f32, device=dev)
        self.g3 = torch.zeros(B, 16, dtype=f32, device=dev)
        self.rec4 = torch.zeros(RECORDS, 2048, dtype=bf, device=dev)  # GDN core outputs
        self.q_raw4 = torch.zeros(RECORDS, 2048, dtype=bf, device=dev)
        self.gate4 = torch.zeros(RECORDS, 2048, dtype=bf, device=dev)
        self.q_out3 = torch.zeros(B * 8, 256, dtype=bf, device=dev)
        self.ctx4 = torch.zeros(RECORDS, 2048, dtype=bf, device=dev)
        self.ws_m = torch.zeros(self.splits * 8, dtype=f32, device=dev)
        self.ws_l = torch.zeros(self.splits * 8, dtype=f32, device=dev)
        self.ws_acc = torch.zeros(self.splits * 8 * 256, dtype=bf, device=dev)
        n_attn = sum(1 for ly in m.layers.values() if not ly.linear)
        self.grid_ctr = torch.zeros(n_attn, dtype=i32, device=dev)  # one grid barrier per layer
        self.mlogits3 = torch.zeros(B, 264, dtype=bf, device=dev)
        self.mxn4 = torch.zeros(RECORDS, HID, dtype=bf, device=dev)
        self.h3 = torch.zeros(B, 9, 256, dtype=f32, device=dev)
        self.routed = torch.zeros(B, N_LAYERS, 8, dtype=i32, device=dev)  # R3 rows of the step
        self.logits4 = torch.zeros(RECORDS, HEAD_ROWS, dtype=f32, device=dev)
        self.part = torch.zeros(self.sl.Qwen35A3bSglBmSamplePartWords(B), dtype=f32, device=dev)
        self.sarrive = torch.zeros(B, dtype=i32, device=dev)
        self.out_token = torch.zeros(self.out_capacity, dtype=i32, device=dev)
        self.out_logprob = torch.zeros(self.out_capacity, dtype=f32, device=dev)

        # --- cross-rank wires: the graph's own (never shared with the other graphs) ---
        self.ll_gdn = LlInbox(self.lo.Qwen35A3bSglBmOProjLlInboxBytes(B), dev)
        self.ll_attn = LlInbox(self.lo.Qwen35A3bSglBmOProjLlInboxBytes(B), dev)
        self.ll_moe = LlInbox(self.ml.Qwen35A3bTcMoeInboxBytes(B, self.world), dev)
        self.ll_embed = LlInbox(self.m4e.Qwen35A3bSglM4EmbedInboxBytes(), dev)
        self.ll_sample = LlInbox(self.sl.Qwen35A3bSglBmSampleInboxBytes(B), dev)
        self.graph = None
        torch.cuda.synchronize()
        dist.barrier()

    # ------------------------------------------------------------------ the step
    def step_launches(self):
        """Launch one bs=3 step (eager, or under stream capture)."""
        b = self.base
        m = b.model
        st, x, rec = self.status, self.x4, self.rec
        rt, rts = m.req_to_token, CLL(b.rt_stride)
        pdl = _pdl()
        _check(
            self.m4e.Qwen35A3bSglM4EmbedLaunch(
                _p(m.embed_shard),
                VP(rec.data_ptr() + 4 * W_TOKEN),
                STEP_WORDS,
                _p(x),
                _p(self.ll_embed.peers),
                _p(self.ll_embed.ctr),
                _p(st[0:1]),
                self.rank,
                EMBED_ROWS,
                pdl,
                _sp(),
            ),
            "bs=3 embed",
        )
        ai = 0
        for L in sorted(m.layers):
            ly = m.layers[L]
            # The mixer's o_proj L2-warms the same layer's router rows under its peer wait.
            pf = (VP(ly.router_w.data_ptr()), CLL(ly.router_w.numel() * 2))
            if ly.linear:
                _check(
                    self.gl.Qwen35A3bSglBmGdnFrontLaunch(
                        B,
                        _p(x),
                        _p(ly.input_norm),
                        _p(ly.qkv_w),
                        _p(ly.z_w),
                        _p(ly.b_w),
                        _p(ly.a_w),
                        _p(ly.a_log),
                        _p(ly.dt_bias),
                        _p(ly.conv_w),
                        _p(ly.conv_state),
                        _p(rec),
                        _p(self.qkv3),
                        _p(self.z4),
                        _p(self.beta3),
                        _p(self.g3),
                        CF(EPS),
                        pdl,
                        _sp(),
                    ),
                    "bs=3 GDN front",
                )
                _check(
                    self.gl.Qwen35A3bSglBmGdnCoreLaunch(
                        B,
                        _p(self.qkv3),
                        _p(self.beta3),
                        _p(self.g3),
                        _p(ly.temporal),
                        _p(rec),
                        _p(self.rec4),
                        pdl,
                        _sp(),
                    ),
                    "bs=3 GDN core",
                )
                _check(
                    self.lo.Qwen35A3bSglBmLinearOProjLaunch(
                        B,
                        _p(self.rec4),
                        _p(self.z4),
                        _p(ly.gdn_norm),
                        _p(ly.gdn_o_w),
                        _p(self.ll_gdn.peers),
                        _p(st[1:2]),
                        _p(self.ll_gdn.ctr),
                        self.rank,
                        self.world,
                        _p(x),
                        *pf,
                        pdl,
                        _sp(),
                    ),
                    "bs=3 GDN o_proj",
                )
            else:
                _check(
                    self.al.Qwen35A3bSglBmAttnQkvLaunch(
                        B,
                        _p(x),
                        _p(ly.input_norm),
                        _p(ly.qkv_proj),
                        _p(self.q_raw4),
                        _p(self.gate4),
                        _p(ly.k_buffer),
                        _p(ly.v_buffer),
                        _p(rec),
                        _p(rt),
                        rts,
                        CF(EPS),
                        pdl,
                        _sp(),
                    ),
                    "bs=3 QKV",
                )
                _check(
                    self.al.Qwen35A3bSglBmNormRopeLaunch(
                        B,
                        _p(self.q_raw4),
                        _p(ly.k_buffer),
                        _p(ly.q_norm),
                        _p(ly.k_norm),
                        _p(b.cos_tab),
                        _p(b.sin_tab),
                        _p(self.q_out3),
                        _p(rec),
                        _p(rt),
                        rts,
                        pdl,
                        _sp(),
                    ),
                    "bs=3 norm-rope",
                )
                _check(
                    self.al.Qwen35A3bSglBmAttnLaunch(
                        B,
                        _p(self.q_out3),
                        _p(ly.k_buffer),
                        _p(ly.v_buffer),
                        _p(rec),
                        _p(rt),
                        rts,
                        _p(self.ws_m),
                        _p(self.ws_l),
                        _p(self.ws_acc),
                        _p(self.ctx4),
                        _p(self.grid_ctr[ai : ai + 1]),
                        _p(st[3:4]),
                        pdl,
                        _sp(),
                    ),
                    "bs=3 attention",
                )
                ai += 1
                _check(
                    self.ao.Qwen35A3bSglBmAttnOProjLaunch(
                        B,
                        _p(self.ctx4),
                        _p(self.gate4),
                        _p(ly.attn_o_w),
                        _p(self.ll_attn.peers),
                        _p(st[2:3]),
                        _p(self.ll_attn.ctr),
                        self.rank,
                        self.world,
                        _p(x),
                        *pf,
                        pdl,
                        _sp(),
                    ),
                    "bs=3 attention o_proj",
                )
            sw = ly.shared_w13
            _check(
                self.ml.Qwen35A3bTcRouterLaunch(
                    B,
                    _p(x),
                    _p(ly.post_norm),
                    _p(ly.router_w),
                    _p(ly.shared_gate_w),
                    _p(self.mlogits3),
                    _p(self.mxn4),
                    CF(EPS),
                    _p(sw),
                    CLL(sw.numel() * 2),
                    pdl,
                    _sp(),
                ),
                "bs=3 router gate",
            )
            _check(
                self.ml.Qwen35A3bTcMoeL1Launch(
                    B,
                    self.world,
                    _p(self.mlogits3),
                    _p(self.mxn4),
                    _p(ly.w13),
                    _p(sw),
                    _p(self.h3),
                    VP(self.routed[0, L].data_ptr()),
                    N_LAYERS * 8,
                    None,
                    0,
                    pdl,
                    _sp(),
                ),
                "bs=3 MoE L1",
            )
            _check(
                self.ml.Qwen35A3bTcMoeL2Launch(
                    B,
                    self.world,
                    _p(self.mlogits3),
                    _p(self.h3),
                    _p(ly.w2),
                    _p(ly.shared_w2),
                    _p(self.ll_moe.peers),
                    _p(st[4:5]),
                    _p(self.ll_moe.ctr),
                    self.rank,
                    self.world,
                    _p(x),
                    pdl,
                    _sp(),
                ),
                "bs=3 MoE L2",
            )
        _check(
            self.m4h.Qwen35A3bSglM4HeadLaunch(
                _p(x),
                _p(m.final_norm),
                _p(m.lm_head_shard),
                _p(self.logits4),
                None,
                CF(EPS),
                pdl,
                _sp(),
            ),
            "bs=3 head",
        )
        _check(
            self.sl.Qwen35A3bSglBmSampleLaunch(
                B,
                _p(self.logits4),
                _p(rec),
                _p(self.out_token),
                _p(self.out_logprob),
                self.out_capacity,
                _p(self.part),
                _p(self.sarrive),
                _p(self.ll_sample.peers),
                _p(self.ll_sample.ctr),
                self.rank,
                pdl,
                _sp(),
            ),
            "bs=3 sampler",
        )

    def capture(self, warmup=2):
        """Warm up (eager, on done records: nothing persistent is written) and capture the graph."""
        self.rec[:B].zero_()
        self.rec[:B, W_DONE] = 1
        for _ in range(warmup):
            self.step_launches()
        torch.cuda.synchronize()
        dist.barrier()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self.step_launches()
        torch.cuda.synchronize()
        dist.barrier()
        self.graph = g
        return g

    def status_max(self):
        s = self.status.max().reshape(1).clone()
        dist.all_reduce(s, op=dist.ReduceOp.MAX)
        return int(s.item())

    # ------------------------------------------------------------------ one SGLang iteration
    def step_batch(
        self,
        reqs,
        *,
        input_ids,
        mamba_map,
        next_ids,
        logprobs=None,
        use_orig=False,
        out_cache_loc=None,
        r3_host=None,
        track_idx=None,
    ):
        """One step of the three requests of an SGLang decode batch of three
        (sgl_engine.step_batch's contract; plain sampling only, see sgl_b2.plain_sampling), on the
        current stream, without waiting for the device. Failures land in the 1-row engine's pinned
        error word."""
        if self.graph is None:
            raise RuntimeError("capture() the bs=3 step graph first")
        if len(reqs) != B or not all(plain_sampling(r) for r in reqs):
            raise ValueError("the bs=3 step takes three requests with plain sampling")
        if len({int(r["req"]) for r in reqs}) != B:
            raise ValueError("the three rows must be different requests")
        b = self.base
        words = []
        for i, r in enumerate(reqs):
            pos = int(r["pos"])
            if pos + 1 > b.rt_stride or pos + 1 > CACHE_LEN:
                raise ValueError(f"position {pos} exceeds the request's table")
            temperature = float(r.get("temperature", 0.0))
            seed = int(r.get("seed", 0))
            w = [0] * STEP_WORDS
            w[W_POS], w[W_REQ], w[W_BUDGET], w[W_EMITTED] = pos, int(r["req"]), 1, i
            w[W_TEMPERATURE] = _f32_bits(temperature if temperature > 0 else 0.0)
            w[W_SEED_LO], w[W_SEED_HI] = _i32(seed), _i32(seed >> 32)
            _step_min_new(w, r)
            words += w
        stream = _sp()
        args = struct.pack(
            _STEP_IN,
            *words,
            input_ids.data_ptr(),
            mamba_map.data_ptr(),
            0,
            1,
            2,
            *(int(r["req"]) for r in reqs),
        )
        _check(self.bl.Qwen35A3bSglBmStepInLaunch(B, _p(self.rec), args, stream), "bs=3 step-in")
        self.graph.replay()
        st = self.status
        args = struct.pack(
            _STEP_OUT,
            self.rec.data_ptr(),
            self.out_token.data_ptr(),
            self.out_logprob.data_ptr(),
            self.routed.data_ptr() if r3_host is not None else 0,
            st.data_ptr(),
            next_ids.data_ptr(),
            logprobs.data_ptr() if logprobs is not None else 0,
            out_cache_loc.data_ptr() if r3_host is not None else 0,
            r3_host.data_ptr() if r3_host is not None else 0,
            b.err_host.data_ptr(),
            1 if use_orig else 0,
            st.numel(),
        )
        _check(self.bl.Qwen35A3bSglBmStepOutLaunch(B, args, stream), "bs=3 step-out")
        for i, r in enumerate(reqs):
            if r.get("track"):
                _check(
                    b.bl.Qwen35A3bSglTrackCopyLaunch(
                        _p(b.conv_layers),
                        CLL(b.conv_slot_bytes),
                        _p(b.temporal_layers),
                        CLL(b.temporal_slot_bytes),
                        b.gdn_layers,
                        _p(mamba_map),
                        int(r["req"]),
                        _p(track_idx),
                        i,
                        stream,
                    ),
                    "track copy",
                )
