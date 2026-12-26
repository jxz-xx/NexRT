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

"""MTP M=4 rounds of the BF16 checkpoint at TP=2 on SGLang's own tensors.

One round is SGLang's speculative-decoding (spec v2, top-k 1, 3 steps, 4 draft tokens) decode round
with NexRT kernels, in one CUDA graph, in place in SGLang's pools:

  draft    two 1-row MTP steps (the 1-row kernels of sgl_engine on the draft layer and its KV
           pool): pair (hidden, token) at KV row L + i, RoPE position L + 1 + i (as SGLang's draft
           decode; a teacher-forced comparison accepted 12/744 fewer drafts at L + i), hidden = the previous
           draft step's final-normed output (the round's input hidden for i = 0), token d_{i+1}
           -> d_{i+2} (greedy); d2, d3 land in the round record's verify rows.
  verify   the target's 40 layers on the four rows [v, d1, d2, d3] at positions L .. L + 3
           (kernels/*/qwen3_5_35b_a3b_sgl_m4_*: GDN states of the four positions in a ring, the
           slot untouched), the four-row lm_head, the verify sampler (acceptance A, predict,
           log-probabilities, the track row), the commit (the slot's GDN states after row A - 1;
           the track slot on track rounds).
  extend   the draft layer on the four rows (predict[j], target hidden j) at L + j, the last
           accepted row's final norm (the next round's input hidden) and draft argmax (the next
           round's d1), then the next round's request words (rounds chain on the device).

The round record (kernels/common/sgl_m4_round.cuh) names the request and carries the results; the
draft-step record and the extension record are 1-row step records (common/sgl_step.cuh). The RoPE
position of an extension pair is its KV row (L + j), as SGLang's draft extension uses it.
"""

from __future__ import annotations

import ctypes
import struct
from dataclasses import dataclass

import torch
import torch.distributed as dist

from nexrt.models.qwen3_5_35b_a3b.bf16_blocks import (
    ATTN_SPLITS,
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
from nexrt.models.qwen3_5_35b_a3b.config import EPS, HID, N_LAYERS, VOCAB
from nexrt.models.qwen3_5_35b_a3b.sgl_engine import (
    EMBED_ROWS,
    STEP_WORDS,
    W_BUDGET,
    W_DONE,
    W_EMITTED,
    W_POS,
    W_REQ,
    W_ROPE_SHIFT,
    W_SEED_HI,
    W_SEED_LO,
    W_TEMPERATURE,
    W_TOKEN,
    SglDecodeEngine,
    SglLayer,
    _f32_bits,
    _i32,
    _samp_words,
)

M = 4
# Round record word indices (kernels/common/sgl_m4_round.cuh).
R_REQ, R_SLOT, R_BASE, R_STATUS, R_VERIFY, R_ACCEPT = 0, 1, 2, 3, 4, 8
R_TRACK_SLOT, R_TRACK_STEP, R_FORCE, R_PREDICT = 9, 10, 11, 12
R_TEMPERATURE, R_SEED_LO, R_SEED_HI, R_TRACK_INTERVAL = 16, 17, 18, 19
R_LOGPROB, R_ORIG_LOGPROB, R_NEXT_D1, R_NEXT_D1_LOGPROB, R_EXTENDED = 20, 24, 28, 29, 30
R_WORDS = 64
# Argument images of the border kernels (kernels/util/qwen3_5_35b_a3b_sgl_mtp_bridge_ctypes.cu).
_ROUND_IN = "<6Qq7i40i4x"
_ROUND_OUT = "<14Qq3i4x"
GDN_RING_FLOATS = 4 * 16 * 128 * 128


def _sampling(r, words):
    """(extended, the 1-row sampler's sampling block) of a request dict: extended iff the 1-row
    sampler takes its extended path (a filter at T > 0, top-N or token-id log-probabilities)."""
    temperature = float(r.get("temperature", 0.0))
    top_k, top_p, min_p = int(r.get("top_k", 0)), float(r.get("top_p", 1.0)), float(r.get("min_p", 0.0))
    top_n, tids = int(r.get("top_n", 0)), list(r.get("token_ids", ()))
    filt = (0 < top_k < VOCAB) or (0.0 < top_p < 1.0) or min_p > 0.0
    extended = (temperature > 0 and filt) or top_n > 0 or len(tids) > 0
    return extended, _samp_words(words, top_k, top_p, min_p, top_n, tids, r.get("front_cap", 0))


def _i64(v):
    """An unsigned 64-bit value as the signed int64 of the same bits."""
    v = int(v) & 0xFFFFFFFFFFFFFFFF
    return v - (1 << 64) if v >= 1 << 63 else v


@dataclass
class SglMtpDraft:
    """The MTP block's SGLang tensors of one rank (views, never copies)."""

    fc: torch.Tensor  # bf16 [2048, 4096] (replicated)
    norm_e: torch.Tensor  # bf16 [2048] pre_fc_norm_embedding
    norm_h: torch.Tensor  # bf16 [2048] pre_fc_norm_hidden
    final_norm: torch.Tensor  # bf16 [2048] the block's norm
    layer: SglLayer  # the decoder layer (full attention + MoE) with the draft KV pool


class SglMtpEngine:
    """MTP M=4 round graph on SGLang's tensors (see the module docstring), sharing the 1-row
    engine's kernels, cross-rank wires and scratch."""

    def __init__(self, base: SglDecodeEngine, draft: SglMtpDraft, track_interval=256):
        self.base, self.draft = base, draft
        self.rank, self.world, self.dev = base.rank, base.world, base.dev
        self.track_interval = int(track_interval)
        dev, bf, f32, i32 = self.dev, torch.bfloat16, torch.float32, torch.int32
        m = base.model

        # --- kernels ---
        self.gl = _lib("linear_attn", "qwen3_5_35b_a3b_sgl_m4_gdn_ctypes", hopper=True)
        self.gl.Qwen35A3bSglM4GdnFrontLaunch.argtypes = [VP] * 16 + [CF, CI, VP]
        self.gl.Qwen35A3bSglM4GdnCoreLaunch.argtypes = [VP] * 7 + [CI, VP]
        self.gl.Qwen35A3bSglM4GdnOProjLaunch.argtypes = [VP] * 7 + [CI, CI, VP, CI, VP]
        self.gl.Qwen35A3bSglM4GdnCommitLaunch.argtypes = [VP] * 5 + [CI, CI, VP]
        self.gl.Qwen35A3bSglM4OProjInboxBytes.restype = CLL
        self.al = _lib("full_attn", "qwen3_5_35b_a3b_sgl_m4_attn_ctypes", hopper=True, link_cuda=True)
        self.al.Qwen35A3bSglM4AttnQkvLaunch.argtypes = [VP] * 9 + [CLL, CF, CI, VP]
        self.al.Qwen35A3bSglM4NormRopeLaunch.argtypes = [VP] * 9 + [CLL, CI, VP]
        self.al.Qwen35A3bSglM4AttnLaunch.argtypes = [VP] * 5 + [CLL] + [VP] * 5 + [CI, VP]
        self.al.Qwen35A3bSglM4AttnOProjLaunch.argtypes = [VP] * 6 + [CI, CI, VP, CI, VP]
        self.ml = _lib("moe", "qwen3_5_35b_a3b_sgl_m4_moe_ctypes", hopper=True)
        self.ml.Qwen35A3bSglM4RouterLaunch.argtypes = [VP] * 9 + [CI, CF, CI, VP]
        self.ml.Qwen35A3bSglM4MoeL1Launch.argtypes = [VP] * 5 + [CI, VP]
        self.ml.Qwen35A3bSglM4MoePlanBytes.restype = CI
        self.ml.Qwen35A3bSglM4MoeL2Launch.argtypes = [VP] * 7 + [CI, CI, VP, CI, VP]
        self.ml.Qwen35A3bSglM4MoeInboxBytes.restype = CLL
        self.hl = _lib("head", "qwen3_5_35b_a3b_sgl_m4_head_ctypes", hopper=True)
        self.hl.Qwen35A3bSglM4HeadLaunch.argtypes = [VP] * 5 + [CF, CI, VP]
        self.vl = _lib("head", "qwen3_5_35b_a3b_sgl_m4_verify_ctypes")
        self.vl.Qwen35A3bSglM4VerifyLaunch.argtypes = [VP] * 6 + [CI, CI, VP]
        self.vl.Qwen35A3bSglM4ExtAcceptLaunch.argtypes = [VP, VP, CI, VP]
        self.vl.Qwen35A3bSglM4VerifyInboxBytes.restype = CLL
        self.vl.Qwen35A3bSglM4VerifyPartFloats.restype = CI
        self.el = _lib("embed", "qwen3_5_35b_a3b_sgl_m4_embed_ctypes", hopper=True)
        self.el.Qwen35A3bSglM4EmbedLaunch.argtypes = [VP, VP, CI, VP, VP, VP, VP, CI, CI, CI, VP]
        self.el.Qwen35A3bSglMtpFcLaunch.argtypes = [VP, VP, CLL, VP, VP, VP, VP, CF, CI, VP]
        self.el.Qwen35A3bSglM4RowSelectLaunch.argtypes = [VP, VP, VP, CI, VP]
        self.el.Qwen35A3bSglM4RoundAdvanceLaunch.argtypes = [VP] * 4 + [CI, VP]
        self.el.Qwen35A3bSglM4EmbedInboxBytes.restype = CLL
        for f in (
            self.gl.Qwen35A3bSglM4GdnFrontLaunch,
            self.gl.Qwen35A3bSglM4GdnCoreLaunch,
            self.gl.Qwen35A3bSglM4GdnOProjLaunch,
            self.gl.Qwen35A3bSglM4GdnCommitLaunch,
            self.al.Qwen35A3bSglM4AttnQkvLaunch,
            self.al.Qwen35A3bSglM4NormRopeLaunch,
            self.al.Qwen35A3bSglM4AttnLaunch,
            self.al.Qwen35A3bSglM4AttnOProjLaunch,
            self.ml.Qwen35A3bSglM4RouterLaunch,
            self.ml.Qwen35A3bSglM4MoeL1Launch,
            self.ml.Qwen35A3bSglM4MoeL2Launch,
            self.hl.Qwen35A3bSglM4HeadLaunch,
            self.vl.Qwen35A3bSglM4VerifyLaunch,
            self.vl.Qwen35A3bSglM4ExtAcceptLaunch,
            self.el.Qwen35A3bSglM4EmbedLaunch,
            self.el.Qwen35A3bSglMtpFcLaunch,
            self.el.Qwen35A3bSglM4RowSelectLaunch,
            self.el.Qwen35A3bSglM4RoundAdvanceLaunch,
        ):
            f.restype = CI
        self.al.Qwen35A3bSglM4AttnSplits.restype = CI
        self.splits = self.al.Qwen35A3bSglM4AttnSplits()

        # --- records ---
        self.round = torch.zeros(R_WORDS, dtype=i32, device=dev)
        self.draft_rec = torch.zeros(STEP_WORDS, dtype=i32, device=dev)
        self.ext_rec = torch.zeros(STEP_WORDS, dtype=i32, device=dev)
        self.draft_samp = torch.tensor(
            _samp_words(base.samp.numel(), 0, 1.0, 0.0, 0, (), 0), dtype=i32, device=dev
        )
        self.status = torch.zeros(8, dtype=i32, device=dev)

        # --- target verify buffers ---
        self.x4 = torch.empty(M, HID, dtype=bf, device=dev)
        self.xn4 = torch.empty(M, HID, dtype=bf, device=dev)  # target hidden (final-normed)
        self.logits4 = torch.empty(M, HEAD_ROWS, dtype=f32, device=dev)
        self.gdn_layers = [L for L in sorted(m.layers) if m.layers[L].linear]
        self.attn_layers = [L for L in sorted(m.layers) if not m.layers[L].linear]
        self.qkv4 = {L: torch.empty(M, 4096, dtype=bf, device=dev) for L in self.gdn_layers}
        self.z4 = {L: torch.empty(M, 2048, dtype=bf, device=dev) for L in self.gdn_layers}
        self.conv_in4 = {L: torch.empty(M, 4096, dtype=bf, device=dev) for L in self.gdn_layers}
        self.ring = {L: torch.empty(GDN_RING_FLOATS, dtype=f32, device=dev) for L in self.gdn_layers}
        self.beta4 = torch.empty(M, 16, dtype=f32, device=dev)
        self.g4 = torch.empty(M, 16, dtype=f32, device=dev)
        self.rec4 = torch.empty(M, 2048, dtype=bf, device=dev)
        self.q_raw4 = torch.empty(M, 2048, dtype=bf, device=dev)
        self.gate4 = torch.empty(M, 2048, dtype=bf, device=dev)
        self.q_out4 = torch.empty(32, 256, dtype=bf, device=dev)
        self.ctx4 = torch.empty(32, 256, dtype=bf, device=dev)
        self.ws_m4 = torch.empty(self.splits * 32, dtype=f32, device=dev)
        self.ws_l4 = torch.empty(self.splits * 32, dtype=f32, device=dev)
        self.ws_acc4 = torch.empty(self.splits * 32 * 256, dtype=bf, device=dev)
        self.grid_ctr4 = torch.zeros(len(self.attn_layers) + 1, dtype=i32, device=dev)
        self.mlogits4 = torch.zeros(M, 264, dtype=bf, device=dev)
        self.mxn4 = torch.empty(M, HID, dtype=bf, device=dev)
        self.h4 = torch.zeros(M, 9, 256, dtype=f32, device=dev)
        self.mplan = torch.zeros(self.ml.Qwen35A3bSglM4MoePlanBytes(), dtype=torch.uint8, device=dev)
        self.marrive = torch.zeros(1, dtype=i32, device=dev)
        self.routed4 = torch.zeros(M, N_LAYERS, 8, dtype=i32, device=dev)  # R3 of the verify rows
        self.vpart = torch.zeros(self.vl.Qwen35A3bSglM4VerifyPartFloats(), dtype=f32, device=dev)
        # extended rounds: the verify rows' records, sampling block and the 1-row sampler's outputs
        self.vrows = torch.zeros(M, STEP_WORDS, dtype=i32, device=dev)
        self.vsamp = self.draft_samp.clone()
        self.vtok = torch.zeros(M, dtype=i32, device=dev)
        self.vlp = torch.zeros(M, dtype=f32, device=dev)
        self.vout_ext = torch.zeros(M, base.out_ext_words, dtype=i32, device=dev)
        self.varrive = torch.zeros(1, dtype=i32, device=dev)
        self.vctr = torch.zeros(1, dtype=i32, device=dev)
        self.commit_ptrs = None

        # --- draft buffers ---
        self.e4 = torch.empty(M, HID, dtype=bf, device=dev)
        self.xd4 = torch.empty(M, HID, dtype=bf, device=dev)  # fc output; row 0 = the 1-row residual
        self.xe4 = torch.empty(M, HID, dtype=bf, device=dev)  # the extension's residual rows
        self.x_sel = torch.empty(HID, dtype=bf, device=dev)
        self.draft_hidden = torch.zeros(HID, dtype=bf, device=dev)  # final-normed draft output
        self.dinv = torch.zeros(1, dtype=f32, device=dev)
        self.dlogits = torch.empty(HEAD_ROWS, dtype=f32, device=dev)
        self.d_lp = torch.zeros(8, dtype=f32, device=dev)
        self.d_routed = torch.zeros(1, N_LAYERS, 8, dtype=i32, device=dev)
        s = {}
        s["q_raw"] = torch.empty(2048, dtype=bf, device=dev)
        s["gate"] = torch.empty(2048, dtype=bf, device=dev)
        s["q_out"] = torch.empty(8, 256, dtype=bf, device=dev)
        s["ctx"] = torch.empty(8, 256, dtype=bf, device=dev)
        s["ws_m"] = torch.empty(ATTN_SPLITS * 8, dtype=f32, device=dev)
        s["ws_l"] = torch.empty(ATTN_SPLITS * 8, dtype=f32, device=dev)
        s["ws_acc"] = torch.empty(ATTN_SPLITS * 8 * 256, dtype=bf, device=dev)
        s["grid_ctr"] = torch.zeros(1, dtype=i32, device=dev)
        s["router"] = torch.empty(264, dtype=bf, device=dev)
        s["rms"] = torch.ones(1, dtype=f32, device=dev)
        s["h"] = torch.empty(9, 256, dtype=f32, device=dev)
        self.dscr = s

        # --- cross-rank wires ---
        self.ll_oproj = LlInbox(self.gl.Qwen35A3bSglM4OProjInboxBytes(), dev)
        self.ll_moe = LlInbox(self.ml.Qwen35A3bSglM4MoeInboxBytes(), dev)
        self.ll_embed = LlInbox(self.el.Qwen35A3bSglM4EmbedInboxBytes(), dev)
        self.ll_verify = LlInbox(self.vl.Qwen35A3bSglM4VerifyInboxBytes(), dev)
        self.bl = _lib("util", "qwen3_5_35b_a3b_sgl_mtp_bridge_ctypes")
        self.bl.Qwen35A3bSglMtpRoundInArgsBytes.restype = CI
        self.bl.Qwen35A3bSglMtpRoundOutArgsBytes.restype = CI
        self.bl.Qwen35A3bSglMtpRoundInLaunch.argtypes = [VP] * 8
        self.bl.Qwen35A3bSglMtpRoundInLaunch.restype = CI
        self.bl.Qwen35A3bSglMtpRoundOutLaunch.argtypes = [VP] * 4
        self.bl.Qwen35A3bSglMtpRoundOutLaunch.restype = CI
        if (self.bl.Qwen35A3bSglMtpRoundInArgsBytes() != struct.calcsize(_ROUND_IN)
                or self.bl.Qwen35A3bSglMtpRoundOutArgsBytes() != struct.calcsize(_ROUND_OUT)
                or self.vsamp.numel() != 40 or base.out_ext_words != 160):  # the bridge's kSamp/kOutExt
            raise RuntimeError("the MTP border kernels' argument layout does not match sgl_mtp.py")
        self.err_host = torch.zeros(1, dtype=i32).pin_memory()
        self.graph = None
        self._commit_tables()
        torch.cuda.synchronize()
        dist.barrier()

    def _commit_tables(self):
        m = self.base.model
        ptr = lambda xs: torch.tensor(xs, dtype=torch.int64, device=self.dev)  # noqa: E731
        self.commit_ptrs = (
            ptr([m.layers[L].temporal.data_ptr() for L in self.gdn_layers]),
            ptr([m.layers[L].conv_state.data_ptr() for L in self.gdn_layers]),
            ptr([self.ring[L].data_ptr() for L in self.gdn_layers]),
            ptr([self.conv_in4[L].data_ptr() for L in self.gdn_layers]),
        )

    # ------------------------------------------------------------------ pieces
    def _embed4(self, tokens_ptr, stride, out):
        m = self.base.model
        _check(
            self.el.Qwen35A3bSglM4EmbedLaunch(
                _p(m.embed_shard),
                VP(tokens_ptr),
                stride,
                _p(out),
                _p(self.ll_embed.peers),
                _p(self.ll_embed.ctr),
                _p(self.status[0:1]),
                self.rank,
                EMBED_ROWS,
                1,
                _sp(),
            ),
            "M=4 embed",
        )

    def _fc(self, e, h_ptr, h_stride, out):
        d = self.draft
        _check(
            self.el.Qwen35A3bSglMtpFcLaunch(
                _p(e), VP(h_ptr), CLL(h_stride), _p(d.norm_e), _p(d.norm_h), _p(d.fc), _p(out),
                CF(EPS), 1, _sp(),
            ),
            "MTP fc",
        )

    def _gdn4(self, L, ly):
        b = self.base
        _check(
            self.gl.Qwen35A3bSglM4GdnFrontLaunch(
                _p(self.x4), _p(ly.input_norm), _p(ly.qkv_w), _p(ly.z_w), _p(ly.b_w), _p(ly.a_w),
                _p(ly.a_log), _p(ly.dt_bias), _p(ly.conv_w), _p(ly.conv_state), _p(self.round),
                _p(self.qkv4[L]), _p(self.z4[L]), _p(self.beta4), _p(self.g4),
                _p(self.conv_in4[L]), CF(EPS), 1, _sp(),
            ),
            "M=4 GDN front",
        )
        _check(
            self.gl.Qwen35A3bSglM4GdnCoreLaunch(
                _p(self.qkv4[L]), _p(self.beta4), _p(self.g4), _p(ly.temporal), _p(self.round),
                _p(self.ring[L]), _p(self.rec4), 1, _sp(),
            ),
            "M=4 GDN core",
        )
        _check(
            self.gl.Qwen35A3bSglM4GdnOProjLaunch(
                _p(self.rec4), _p(self.z4[L]), _p(ly.gdn_norm), _p(ly.gdn_o_w),
                _p(self.ll_oproj.peers), _p(self.status[1:2]), _p(self.ll_oproj.ctr), self.rank,
                self.world, _p(self.x4), 1, _sp(),
            ),
            "M=4 GDN o_proj",
        )

    def _attn4(self, ly, x, ctr):
        m = self.base.model
        rt, rts = m.req_to_token, CLL(self.base.rt_stride)
        _check(
            self.al.Qwen35A3bSglM4AttnQkvLaunch(
                _p(x), _p(ly.input_norm), _p(ly.qkv_proj), _p(self.q_raw4), _p(self.gate4),
                _p(ly.k_buffer), _p(ly.v_buffer), _p(self.round), _p(rt), rts, CF(EPS), 1, _sp(),
            ),
            "M=4 QKV",
        )
        _check(
            self.al.Qwen35A3bSglM4NormRopeLaunch(
                _p(self.q_raw4), _p(ly.k_buffer), _p(ly.q_norm), _p(ly.k_norm),
                _p(self.base.cos_tab), _p(self.base.sin_tab), _p(self.q_out4), _p(self.round),
                _p(rt), rts, 1, _sp(),
            ),
            "M=4 norm-rope",
        )
        _check(
            self.al.Qwen35A3bSglM4AttnLaunch(
                _p(self.q_out4), _p(ly.k_buffer), _p(ly.v_buffer), _p(self.round), _p(rt), rts,
                _p(self.ws_m4), _p(self.ws_l4), _p(self.ws_acc4), _p(self.ctx4), _p(ctr), 1,
                _sp(),
            ),
            "M=4 attention",
        )
        _check(
            self.al.Qwen35A3bSglM4AttnOProjLaunch(
                _p(self.ctx4), _p(self.gate4), _p(ly.attn_o_w), _p(self.ll_oproj.peers),
                _p(self.status[1:2]), _p(self.ll_oproj.ctr), self.rank, self.world, _p(x), 1,
                _sp(),
            ),
            "M=4 attention o_proj",
        )

    def _moe4(self, ly, x, routed_ptr):
        _check(
            self.ml.Qwen35A3bSglM4RouterLaunch(
                _p(x), _p(ly.post_norm), _p(ly.router_w), _p(ly.shared_gate_w), _p(self.mlogits4),
                _p(self.mxn4), _p(self.mplan), _p(self.marrive), VP(routed_ptr), N_LAYERS * 8,
                CF(EPS), 1, _sp(),
            ),
            "M=4 router",
        )
        _check(
            self.ml.Qwen35A3bSglM4MoeL1Launch(
                _p(self.mplan), _p(self.mxn4), _p(ly.w13), _p(ly.shared_w13), _p(self.h4), 1,
                _sp(),
            ),
            "M=4 MoE L1",
        )
        _check(
            self.ml.Qwen35A3bSglM4MoeL2Launch(
                _p(self.mplan), _p(self.h4), _p(ly.w2), _p(ly.shared_w2), _p(self.ll_moe.peers),
                _p(self.status[2:3]), _p(self.ll_moe.ctr), self.rank, self.world, _p(x), 1, _sp(),
            ),
            "M=4 MoE L2",
        )

    def _draft_t1(self, rec, hidden_ptr, out_token_ptr, out_lp_ptr, capacity):
        """One 1-row MTP step: pair (hidden, token rec[0]) at position rec[1]; the draft argmax
        lands at out_token[rec emitted] and the record advances (sgl_engine's sampler)."""
        b, d, s = self.base, self.draft, self.dscr
        ly = d.layer
        m = b.model
        rt, rts = m.req_to_token, CLL(b.rt_stride)
        st = self.status
        self._embed4(rec.data_ptr() + 4 * W_TOKEN, 0, self.e4)
        self._fc(self.e4, hidden_ptr, 0, self.xd4)
        x = self.xd4  # row 0
        pf = (ly.router_w.data_ptr(), ly.router_w.numel() * 2)
        _check(
            b.ql.Qwen35A3bSglQkvLaunch(
                _p(x), _p(ly.input_norm), _p(ly.qkv_proj), _p(s["q_raw"]), _p(s["gate"]),
                _p(ly.k_buffer), _p(ly.v_buffer), _p(rec), _p(rt), rts, CF(EPS), _pdl(), _sp(),
            ),
            "draft QKV",
        )
        _check(
            b._norm_rope(
                _p(s["q_raw"]), _p(ly.k_buffer), _p(ly.q_norm), _p(ly.k_norm), _p(b.cos_tab),
                _p(b.sin_tab), _p(s["q_out"]), _p(rec), _p(rt), rts, _sp(),
            ),
            "draft norm-rope",
        )
        _check(
            b._attn(
                _p(s["q_out"]), _p(ly.k_buffer), _p(ly.v_buffer), _p(rec), _p(rt), rts,
                _p(s["ws_m"]), _p(s["ws_l"]), _p(s["ws_acc"]), _p(s["ctx"]), _p(s["grid_ctr"]),
                _sp(),
            ),
            "draft attention",
        )
        _check(
            b.aol.Qwen35A3bBf16AttnOProjLlLaunch(
                _p(s["ctx"]), _p(s["gate"]), _p(ly.attn_o_w), _p(b.ll_attn.peers), _p(st[3:4]),
                _p(b.ll_attn.ctr), self.rank, self.world, _p(x), VP(pf[0]), CLL(pf[1]), _pdl(),
                _sp(),
            ),
            "draft o_proj",
        )
        sw = ly.shared_w13
        _check(
            b.sml.Qwen35A3bSglRouterGateLaunch(
                _p(x), _p(ly.post_norm), _p(ly.router_w), _p(ly.shared_gate_w), _p(s["router"]),
                _p(s["rms"]), CF(EPS), _p(sw), CLL(sw.numel() * 2), _pdl(), _sp(),
            ),
            "draft router",
        )
        _check(
            b.sml.Qwen35A3bSglMoeL1Launch(
                _p(s["router"]), _p(s["rms"]), _p(x), _p(ly.post_norm), _p(ly.w13), _p(sw),
                _p(s["h"]), _p(rec), _p(self.d_routed), CI(0), CI(N_LAYERS * 8), _pdl(), _sp(),
            ),
            "draft MoE L1",
        )
        _check(
            b.ml.Qwen35A3bBf16MoeL2LlLaunch(
                _p(s["router"]), _p(s["h"]), _p(ly.w2), _p(ly.shared_w2), _p(b.ll_moe.peers),
                _p(st[4:5]), _p(b.ll_moe.ctr), self.rank, self.world, _p(x), _pdl(), _sp(),
            ),
            "draft MoE L2",
        )
        self._draft_head(x, rec, out_token_ptr, out_lp_ptr, capacity)

    def _draft_head(self, x, rec, out_token_ptr, out_lp_ptr, capacity):
        b, d = self.base, self.draft
        _check(
            b.hl.Qwen35A3bBf16FinalNormLaunch(
                _p(x), _p(d.final_norm), _p(self.draft_hidden), _p(self.dinv), CF(EPS), _pdl(),
                _sp(),
            ),
            "draft final norm",
        )
        _check(
            b.hl.Qwen35A3bBf16LmHeadGemvLaunch(
                _p(self.draft_hidden), _p(b.model.lm_head_shard), _p(self.dlogits), _pdl(), _sp()
            ),
            "draft lm_head",
        )
        _check(
            b._sample(
                _p(self.dlogits), _p(rec), VP(out_token_ptr), VP(out_lp_ptr), capacity,
                _p(b.part), _p(b.arrive), _p(b.ll_sample.peers), _p(b.ll_sample.ctr), self.rank,
                _p(self.draft_samp), _p(b.ext), _p(b.out_ext), _sp(),
            ),
            "draft argmax",
        )

    # ------------------------------------------------------------------ the round
    def round_launches(self):
        b, m, d = self.base, self.base.model, self.draft
        rp = self.round.data_ptr()
        # draft: two 1-row steps; d2, d3 -> verify rows 2, 3
        self._draft_t1(
            self.draft_rec, self.draft_hidden.data_ptr(), rp + 4 * (R_VERIFY + 2),
            self.d_lp.data_ptr(), 2,
        )
        self._draft_t1(
            self.draft_rec, self.draft_hidden.data_ptr(), rp + 4 * (R_VERIFY + 2),
            self.d_lp.data_ptr(), 2,
        )
        # verify
        self._embed4(rp + 4 * R_VERIFY, 1, self.x4)
        ai = 0
        for L in sorted(m.layers):
            ly = m.layers[L]
            if ly.linear:
                self._gdn4(L, ly)
            else:
                self._attn4(ly, self.x4, self.grid_ctr4[ai : ai + 1])
                ai += 1
            self._moe4(ly, self.x4, self.routed4[:, L].data_ptr())
        _check(
            self.hl.Qwen35A3bSglM4HeadLaunch(
                _p(self.x4), _p(m.final_norm), _p(m.lm_head_shard), _p(self.logits4), _p(self.xn4),
                CF(EPS), 1, _sp(),
            ),
            "M=4 head",
        )
        _check(
            self.vl.Qwen35A3bSglM4VerifyLaunch(
                _p(self.logits4), _p(self.round), _p(self.vpart), _p(self.varrive),
                _p(self.ll_verify.peers), _p(self.vctr), self.rank, 1, _sp(),
            ),
            "M=4 verify",
        )
        # extended rounds: each verify row drawn by the 1-row extended sampler (no-ops otherwise)
        for j in range(M):
            _check(
                b._sample(
                    VP(self.logits4.data_ptr() + j * HEAD_ROWS * 4), _p(self.vrows[j]),
                    _p(self.vtok[j:]), _p(self.vlp[j:]), 1, _p(b.part), _p(b.arrive),
                    _p(b.ll_sample.peers), _p(b.ll_sample.ctr), self.rank, _p(self.vsamp),
                    _p(b.ext), _p(self.vout_ext[j]), _sp(),
                ),
                "verify row sampler",
            )
        _check(
            self.vl.Qwen35A3bSglM4ExtAcceptLaunch(_p(self.round), _p(self.vrows), 1, _sp()),
            "M=4 extended acceptance",
        )
        t, c, r, ci = self.commit_ptrs
        _check(
            self.gl.Qwen35A3bSglM4GdnCommitLaunch(
                _p(t), _p(c), _p(r), _p(ci), _p(self.round), len(self.gdn_layers), 1, _sp()
            ),
            "M=4 GDN commit",
        )
        # extend: (predict[j], target hidden j) at L + j, then the last accepted row's head
        self._embed4(rp + 4 * R_PREDICT, 1, self.e4)
        self._fc(self.e4, self.xn4.data_ptr(), HID, self.xe4)
        self._attn4(d.layer, self.xe4, self.grid_ctr4[ai : ai + 1])
        self._moe4(d.layer, self.xe4, 0)
        _check(
            self.el.Qwen35A3bSglM4RowSelectLaunch(_p(self.xe4), _p(self.round), _p(self.x_sel), 1, _sp()),
            "row select",
        )
        self._draft_head(self.x_sel, self.ext_rec, rp + 4 * R_NEXT_D1, rp + 4 * R_NEXT_D1_LOGPROB, 1)
        _check(
            self.el.Qwen35A3bSglM4RoundAdvanceLaunch(
                _p(self.round), _p(self.draft_rec), _p(self.ext_rec), _p(self.vrows), 1, _sp()
            ),
            "round advance",
        )

    def step_batch(self, reqs, *, seq_lens, verified_id, topk_index, hidden, mamba_map,
                   track_slots, out, use_orig=False, r3_host=None, force_accept=-1):
        """One MTP round of each request of an SGLang spec-v2 decode batch, in batch order, on the
        current stream, without waiting for the device.

        reqs[i]: dict(req (req_pool_idx), temperature, seed, and optionally top_k, top_p, min_p, top_n,
        token_ids: the verify rows then use the 1-row extended sampler, in the graph). Inputs
        (SGLang's round inputs, device):
        seq_lens int64 [bs] (committed lengths L), verified_id int32/int64 [bs], topk_index int64
        [bs, 1], hidden bf16 [bs, 2048], mamba_map (req_index_to_mamba_index_mapping), track_slots
        int64 [bs] (each request's mamba track slot of the round) or None. out: dict of SGLang's
        round outputs: predict int32 [bs * 4], accept_lens int32 [bs], new_seq_lens int64 [bs],
        verified_id int32/int64 [bs], topk_index int64 [bs, 1], topk_p fp32 [bs, 1], hidden bf16
        [bs, 2048], logprobs fp32 [bs, 4] (or None), ext int32 [bs * 4, out_ext_words] (or None:
        the verify rows' top / token-id log-probability rows, 1-row sampler layout). R3 rows go into
        r3_host (pinned [slots, 40, 8]) at the committed positions' KV slots. A failed round of an
        earlier call raises here (status 16: a filtered draw of verify row 0 declined)."""
        if self.graph is None:
            raise RuntimeError("capture() the round graph first")
        err = int(self.err_host[0])
        if err:
            raise RuntimeError(f"NexRT MTP round failed (error bits {err:#x})")
        stream = _sp()
        v64 = 1 if verified_id.dtype == torch.int64 else 0
        o64 = 1 if out["verified_id"].dtype == torch.int64 else 0
        m = self.base.model
        for i, r in enumerate(reqs):
            temperature = float(r.get("temperature", 0.0))
            extended, sw = _sampling(r, self.vsamp.numel())
            args = struct.pack(
                _ROUND_IN, verified_id.data_ptr(), topk_index.data_ptr(), hidden.data_ptr(),
                seq_lens.data_ptr(), mamba_map.data_ptr(),
                track_slots.data_ptr() if track_slots is not None else 0,
                _i64(int(r.get("seed", 0))), i, int(r["req"]), v64,
                _f32_bits(temperature if temperature > 0 else 0.0), int(force_accept),
                self.track_interval, int(extended), *sw,
            )
            _check(
                self.bl.Qwen35A3bSglMtpRoundInLaunch(
                    _p(self.round), _p(self.draft_rec), _p(self.ext_rec), _p(self.draft_hidden),
                    _p(self.vsamp), _p(self.vrows), args, stream,
                ),
                "MTP round-in",
            )
            self.graph.replay()
            lp = out.get("logprobs")
            ext = out.get("ext")
            args = struct.pack(
                _ROUND_OUT, out["predict"].data_ptr(), out["accept_lens"].data_ptr(),
                out["new_seq_lens"].data_ptr(), out["verified_id"].data_ptr(),
                out["topk_index"].data_ptr(), out["topk_p"].data_ptr(), out["hidden"].data_ptr(),
                lp.data_ptr() if lp is not None else 0, self.routed4.data_ptr(),
                r3_host.data_ptr() if r3_host is not None else 0, m.req_to_token.data_ptr(),
                self.err_host.data_ptr(), self.vout_ext.data_ptr(),
                ext.data_ptr() if ext is not None else 0, self.base.rt_stride, i, o64,
                1 if use_orig else 0,
            )
            _check(
                self.bl.Qwen35A3bSglMtpRoundOutLaunch(_p(self.round), _p(self.draft_hidden), args,
                                                      stream),
                "MTP round-out",
            )

    def capture(self, warmup=1):
        """Capture the round graph, after `warmup` eager rounds on the current records (a warm-up
        round is a real round: it writes the pools of the request the records name). warmup=0
        captures directly (the kernels' one-time setup then runs during the capture, which is
        therefore relaxed)."""
        for _ in range(warmup):
            self.round_launches()
        torch.cuda.synchronize()
        dist.barrier()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, capture_error_mode="global" if warmup else "relaxed"):
            self.round_launches()
        torch.cuda.synchronize()
        dist.barrier()
        self.graph = g
        return g

    # ------------------------------------------------------------------ host-side records (tests)
    def set_request(self, *, req, slot, base, v, d1, temperature=0.0, seed=0, force_accept=-1,
                    track_slot=-1, sampling=None):
        """Write the round, draft-step and extension records of a request whose L = base tokens are
        cached, whose last token v (at position base) is not, and whose draft predicted d1; the draft
        hidden (draft_hidden) must hold the draft's final-normed output for that pair. sampling:
        dict(top_k, top_p, min_p, top_n, token_ids, front_cap) as in step_batch, or None."""
        extended, sw = _sampling(dict(sampling or {}, temperature=temperature), self.vsamp.numel())
        r = [0] * R_WORDS
        r[R_REQ], r[R_SLOT], r[R_BASE] = int(req), int(slot), int(base)
        r[R_VERIFY], r[R_VERIFY + 1] = int(v), int(d1)
        r[R_TRACK_SLOT], r[R_TRACK_STEP], r[R_FORCE] = int(track_slot), -1, int(force_accept)
        r[R_TEMPERATURE] = _f32_bits(temperature if temperature > 0 else 0.0)
        r[R_SEED_LO], r[R_SEED_HI] = _i32(seed), _i32(int(seed) >> 32)
        r[R_TRACK_INTERVAL] = self.track_interval
        r[R_EXTENDED] = int(extended)
        self.round.copy_(torch.tensor(r, dtype=torch.int32))
        if extended:
            self.vsamp.copy_(torch.tensor(sw, dtype=torch.int32))
        rows = [[0] * STEP_WORDS for _ in range(M)]  # common/sgl_m4_round.cuh m4_row_record_word
        for j, w in enumerate(rows):
            w[W_POS], w[W_REQ], w[W_DONE], w[W_BUDGET] = int(base) + j, int(req), int(not extended), 1
            w[W_TEMPERATURE] = r[R_TEMPERATURE]
            w[W_SEED_LO], w[W_SEED_HI] = r[R_SEED_LO], r[R_SEED_HI]
        self.vrows.copy_(torch.tensor(rows, dtype=torch.int32))
        w = [0] * STEP_WORDS
        w[W_TOKEN], w[W_POS], w[W_REQ], w[W_BUDGET] = int(d1), int(base), int(req), 2
        w[W_ROPE_SHIFT] = 1
        self.draft_rec.copy_(torch.tensor(w, dtype=torch.int32))
        e = [0] * STEP_WORDS
        e[W_POS], e[W_REQ], e[W_BUDGET] = int(base), int(req), 1
        self.ext_rec.copy_(torch.tensor(e, dtype=torch.int32))

    def context_step(self, *, token, hidden, pos, req):
        """One 1-row MTP step on a target hidden state (building the draft context of a prompt:
        pair (target hidden of position pos, token at pos + 1)), eagerly. Returns nothing; the draft
        KV row of pos is written, draft_hidden / the extension record hold its output."""
        e = [0] * STEP_WORDS
        e[W_TOKEN], e[W_POS], e[W_REQ], e[W_BUDGET] = int(token), int(pos), int(req), 1
        self.ext_rec.copy_(torch.tensor(e, dtype=torch.int32))
        self._draft_t1(self.ext_rec, hidden.data_ptr(), self.round.data_ptr() + 4 * R_NEXT_D1,
                       self.round.data_ptr() + 4 * R_NEXT_D1_LOGPROB, 1)
