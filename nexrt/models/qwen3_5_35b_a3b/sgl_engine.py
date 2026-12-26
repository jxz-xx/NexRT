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

"""1-batch decode of the BF16 checkpoint at TP=2 on SGLang's own tensors.

The engine owns no weights and no decode state. It reads SGLang's parameters as stored (a weight
update in SGLang is seen by the next replay) and decodes in place in SGLang's pools: the KV row of
position p of a request is k_buffer[req_to_token[req, p]] (any page size), its GDN conv and
recurrent states are slot `mamba_slot` of SGLang's mamba pool. What it writes is exactly what
SGLang's own decode would write for the same tokens, so SGLang can prefill, hand a request to this
engine for a burst of tokens, and continue (or re-prefill a later turn on top of the radix cache)
with no conversion.

One captured step graph serves every request and position: the step record (an int32[32] device
block, kernels/common/sgl_step.cuh) names the request (req_pool_idx, mamba slot) and carries the
feedback loop (token, position, budget, done). A burst writes the record, replays the graph and
reads each emitted token from a host mirror of the record, one replay queued ahead. Once the record
is done (a stop id or the budget), the remaining replays write nothing persistent.

step_batch() instead runs one step of each request of an SGLang decode batch per SGLang scheduler
iteration (SGLang's overlap scheduler, mamba extra_buffer): border kernels
(kernels/util/qwen3_5_35b_a3b_sgl_bridge_ctypes.cu) read the step's inputs from SGLang's device
tensors and write its outputs into them, so the host never waits for the device.

Step pipeline:
  embed (vocabulary-parallel shard, LL push from the owner) -> [GDN or attention mixer + MoE] x 40
  -> final norm -> lm_head shard -> full-vocabulary sampler (greedy / Gumbel-max, log-probability,
  record update) -> host mirror.
Kernels: kernels/*/qwen3_5_35b_a3b_sgl_*_ctypes.cu (the SGLang-tensor forms) together with the
BF16 kernels whose inputs are already SGLang's tensors as stored (o_proj, final norm, lm_head GEMV);
the MoE is the template-component MoE at M = 1 (kernels/moe/qwen3_5_35b_a3b_tc_moe_ctypes.cu):
TcRouter -> TcL1SmemItem -> TcL2 with shared-memory staging, per row bitwise the 1-row MoE kernels
it replaced.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.distributed as dist

from nexrt.models.qwen3_5_35b_a3b.bf16_blocks import (
    ATTN_SPLITS,
    CACHE_LEN,
    CF,
    CI,
    CLL,
    GDN_DIM,
    GDN_HEADS,
    GDN_QKV_ROWS,
    GDN_Z_ROWS,
    HEAD_ROWS,
    LOCAL,
    NHL,
    VP,
    LlInbox,
    _check,
    _lib,
    _opt,
    _p,
    _pdl,
    _sp,
    rope_tables,
)
from nexrt.models.qwen3_5_35b_a3b.config import BS1_PDL, EPS, HEAD_DIM, HID, N_LAYERS, VOCAB, bs1_launch
from nexrt.models.qwen3_5_35b_a3b.ctl_mirror import CtlMirror

TP = 2
STEP_WORDS = 32
# Step-record word indices (kernels/common/sgl_step.cuh).
W_TOKEN, W_POS, W_REQ, W_MAMBA, W_DONE, W_BUDGET, W_EMITTED, W_STATUS = range(8)
W_TEMPERATURE, W_SEED_LO, W_SEED_HI, W_NUM_STOP, W_STOP_IDS = 8, 9, 10, 11, 12
MAX_STOP_IDS = 15
# SGLang's min_new_tokens: tokens still owed (low 16 bits) and the masked stop-id slots (bit 16 + j)
W_MIN_NEW, MIN_NEW_MAX, MIN_NEW_MASK_SHIFT = 27, 0xFFFF, 16
W_LAST_LOGPROB = 28
W_LAST_ORIG_LOGPROB = 29  # log softmax(logits)[token], before the temperature
W_NEED_HOST = 30  # the sampler left this step's filtered draw to the host (host_draw)
W_ROPE_SHIFT = 31  # added to the RoPE position (1 for MTP draft steps, sgl_mtp.py)
# The sampling block (kernels/head/qwen3_5_35b_a3b_sgl_sampler_ctypes.cu): top-k / top-p / min-p,
# top-N and token-id log-probabilities; all off asks for the plain sampler.
S_TOP_K, S_TOP_P, S_MIN_P, S_TOP_N, S_NUM_TID, S_FRONT_CAP, S_TIDS = 0, 1, 2, 3, 4, 5, 8
TOP_MAX = 32  # top log-probabilities per token
TID_MAX = 32  # token-id log-probabilities per token
O_TOP_ID, O_TOP_LP, O_TOP_OLP = 0, TOP_MAX, 2 * TOP_MAX
O_TID_LP, O_TID_OLP = 3 * TOP_MAX, 3 * TOP_MAX + TID_MAX
TOP_K = 8  # routed experts per token
EMBED_ROWS = VOCAB // TP  # 124160 vocabulary rows per rank (embed_tokens and lm_head)
CONV_TAPS = 3


@dataclass
class SglLayer:
    """One decoder layer's SGLang tensors (views of SGLang's parameters and pools, never copies)."""

    linear: bool
    input_norm: torch.Tensor  # bf16 [2048]
    post_norm: torch.Tensor  # bf16 [2048]
    # MoE
    router_w: torch.Tensor  # bf16 [256, 2048]   mlp.gate
    shared_gate_w: torch.Tensor  # bf16 [1, 2048]  mlp.shared_expert_gate
    w13: torch.Tensor  # bf16 [256, 512, 2048] experts w13 (gate rows, then up rows)
    w2: torch.Tensor  # bf16 [256, 2048, 256]
    shared_w13: torch.Tensor  # bf16 [512, 2048] shared_expert.gate_up_proj
    shared_w2: torch.Tensor  # bf16 [2048, 256] shared_expert.down_proj
    # GDN mixer
    qkv_w: Optional[torch.Tensor] = None  # bf16 [4096, 2048] in_proj_qkv
    z_w: Optional[torch.Tensor] = None  # bf16 [2048, 2048] in_proj_z
    b_w: Optional[torch.Tensor] = None  # bf16 [16, 2048]
    a_w: Optional[torch.Tensor] = None  # bf16 [16, 2048]
    a_log: Optional[torch.Tensor] = None  # fp32 [16]
    dt_bias: Optional[torch.Tensor] = None  # bf16 [16]
    conv_w: Optional[torch.Tensor] = None  # bf16 [4096, 1, 4] (or [4096, 4])
    gdn_norm: Optional[torch.Tensor] = None  # bf16 [128]
    gdn_o_w: Optional[torch.Tensor] = None  # bf16 [2048, 2048] out_proj
    conv_state: Optional[torch.Tensor] = None  # bf16 [slots, 4096, 3] (SGLang mamba conv pool)
    temporal: Optional[torch.Tensor] = None  # fp32 [slots, 16, 128, 128] (SGLang temporal pool)
    # full attention
    qkv_proj: Optional[torch.Tensor] = None  # bf16 [4608, 2048] (8 x [q | gate], k, v)
    q_norm: Optional[torch.Tensor] = None  # bf16 [256]
    k_norm: Optional[torch.Tensor] = None  # bf16 [256]
    attn_o_w: Optional[torch.Tensor] = None  # bf16 [2048, 2048]
    k_buffer: Optional[torch.Tensor] = None  # bf16 [rows, 1, 256] (SGLang KV pool)
    v_buffer: Optional[torch.Tensor] = None


@dataclass
class SglModel:
    """SGLang's tensors of one TP=2 rank, as the engine reads them."""

    embed_shard: torch.Tensor  # bf16 [124160, 2048]
    final_norm: torch.Tensor  # bf16 [2048]
    lm_head_shard: torch.Tensor  # bf16 [124160, 2048]
    layers: dict  # layer index -> SglLayer
    req_to_token: torch.Tensor  # int32 [reqs, stride]

    def check(self):
        """Reject a tensor the kernels cannot address as stored (shape, dtype, contiguity)."""
        bf, f32 = torch.bfloat16, torch.float32

        def need(t, shape, dtype, what):
            if t is None:
                raise ValueError(f"{what}: missing")
            if t.dtype != dtype or not t.is_cuda:
                raise ValueError(f"{what}: dtype {t.dtype} on {t.device}, need {dtype} on CUDA")
            if tuple(t.shape) != tuple(shape):
                raise ValueError(f"{what}: shape {tuple(t.shape)}, need {tuple(shape)}")
            if not t.is_contiguous():
                raise ValueError(f"{what}: not contiguous")
            if t.data_ptr() % 16:
                raise ValueError(f"{what}: not 16-byte aligned")

        need(self.embed_shard, (EMBED_ROWS, HID), bf, "embed_tokens shard")
        need(self.final_norm, (HID,), bf, "final norm")
        need(self.lm_head_shard, (HEAD_ROWS, HID), bf, "lm_head shard")
        rt = self.req_to_token
        if rt.dtype != torch.int32 or rt.dim() != 2 or rt.stride(1) != 1:
            raise ValueError("req_to_token: need a row-major int32 [reqs, stride] tensor")
        for L, ly in sorted(self.layers.items()):
            p = f"layer {L}"
            need(ly.input_norm, (HID,), bf, f"{p} input_layernorm")
            need(ly.post_norm, (HID,), bf, f"{p} post_attention_layernorm")
            need(ly.router_w, (256, HID), bf, f"{p} mlp.gate")
            need(ly.shared_gate_w, (1, HID), bf, f"{p} mlp.shared_expert_gate")
            need(ly.w13, (256, 512, HID), bf, f"{p} experts w13")
            need(ly.w2, (256, HID, 256), bf, f"{p} experts w2")
            need(ly.shared_w13, (512, HID), bf, f"{p} shared_expert.gate_up_proj")
            need(ly.shared_w2, (HID, 256), bf, f"{p} shared_expert.down_proj")
            if ly.linear:
                need(ly.qkv_w, (GDN_QKV_ROWS, HID), bf, f"{p} in_proj_qkv")
                need(ly.z_w, (GDN_Z_ROWS, HID), bf, f"{p} in_proj_z")
                need(ly.b_w, (GDN_HEADS, HID), bf, f"{p} in_proj_b")
                need(ly.a_w, (GDN_HEADS, HID), bf, f"{p} in_proj_a")
                need(ly.a_log, (GDN_HEADS,), f32, f"{p} A_log")
                need(ly.dt_bias, (GDN_HEADS,), bf, f"{p} dt_bias")
                need(ly.conv_w.reshape(GDN_QKV_ROWS, 4), (GDN_QKV_ROWS, 4), bf, f"{p} conv1d")
                need(ly.gdn_norm, (GDN_DIM,), bf, f"{p} linear_attn.norm")
                need(ly.gdn_o_w, (HID, GDN_HEADS * GDN_DIM), bf, f"{p} out_proj")
                cs, tp = ly.conv_state, ly.temporal
                need(cs, (cs.shape[0], GDN_QKV_ROWS, CONV_TAPS), bf, f"{p} conv state pool")
                need(tp, (tp.shape[0], GDN_HEADS, GDN_DIM, GDN_DIM), f32, f"{p} temporal pool")
            else:
                need(ly.qkv_proj, (NHL * HEAD_DIM * 2 + 2 * HEAD_DIM, HID), bf, f"{p} qkv_proj")
                need(ly.q_norm, (HEAD_DIM,), bf, f"{p} q_norm")
                need(ly.k_norm, (HEAD_DIM,), bf, f"{p} k_norm")
                need(ly.attn_o_w, (HID, LOCAL), bf, f"{p} o_proj")
                kb, vb = ly.k_buffer, ly.v_buffer
                need(kb, (kb.shape[0], 1, HEAD_DIM), bf, f"{p} k_buffer")
                need(vb, (kb.shape[0], 1, HEAD_DIM), bf, f"{p} v_buffer")

    def fingerprint(self):
        """Every address the captured graph bakes in; a change requires a new capture."""
        out = [
            self.embed_shard.data_ptr(),
            self.final_norm.data_ptr(),
            self.lm_head_shard.data_ptr(),
            self.req_to_token.data_ptr(),
            self.req_to_token.stride(0),
        ]
        for L, ly in sorted(self.layers.items()):
            for name in SglLayer.__dataclass_fields__:
                t = getattr(ly, name)
                if isinstance(t, torch.Tensor):
                    out.append(t.data_ptr())
        return tuple(out)


def _f32_bits(v):
    return struct.unpack("<i", struct.pack("<f", float(v)))[0]


def _splitmix64(z):
    """splitmix64 of uint64 numpy values (wrapping arithmetic, as the sampler kernel)."""
    z = z + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def host_draw(
    logits, *, temperature, seed, pos, top_k=0, top_p=1.0, min_p=0.0, top_n=0, token_ids=()
):
    """The sampler's rule on the host, from the full-vocabulary fp32 logits (any 1-D tensor or
    array). z = logits / T in fp32 and the Gumbel keys z - log(-log(u)) with u from (seed, pos + 1,
    token id) as in the kernel; the tokens in z order (descending, ties to the lower id); token j is
    kept iff its rank < top_k, the probability mass ahead of it <= top_p and p_j >= min_p * p_max
    (SGLang's sort-based rule); the kept token with the best key (ties to the lower id) wins.
    Returns dict(token, logprob, orig_logprob, top=[(id, lp, orig lp)] for the first top_n tokens,
    tid=[(lp, orig lp)] for token_ids)."""
    with np.errstate(over="ignore"):
        lg = np.asarray(torch.as_tensor(logits).float().cpu(), dtype=np.float32)
        ids = np.arange(lg.size)
        greedy = not temperature > 0.0
        z = lg if greedy else lg / np.float32(temperature)
        if greedy:
            key = z
        else:
            base = _splitmix64(
                np.uint64(seed & 0xFFFFFFFFFFFFFFFF) ^ _splitmix64(np.uint64(pos + 1))
            )
            h = _splitmix64(base + ids.astype(np.uint64))
            u = ((h >> np.uint64(41)).astype(np.float32) + np.float32(0.5)) * np.float32(
                1.0 / 8388608.0
            )
            key = z - np.log(-np.log(u))
    order = np.lexsort((ids, -z))  # z descending, ties to the lower id
    zd = z.astype(np.float64)
    m = zd.max()
    pr = np.exp(zd - m)
    total = pr.sum()
    kept = np.ones(lg.size, dtype=bool)
    if not greedy:
        if 0 < top_k < lg.size:
            kept[top_k:] = False
        if 0.0 < top_p < 1.0:
            ps = pr[order]
            kept &= (np.cumsum(ps) - ps) <= top_p * total
        if min_p > 0.0:
            kept &= pr[order] >= min_p
    cand = order[kept]
    win = int(cand[np.lexsort((cand, -key[cand]))[0]])
    lse = m + math.log(total)
    ld = lg.astype(np.float64)
    lse1 = ld.max() + math.log(np.exp(ld - ld.max()).sum())
    top = [(int(i), float(zd[i] - lse), float(ld[i] - lse1)) for i in order[:top_n]]
    tid = [(float(zd[i] - lse), float(ld[i] - lse1)) for i in token_ids]
    return dict(
        token=win,
        logprob=float(zd[win] - lse),
        orig_logprob=float(ld[win] - lse1),
        top=top,
        tid=tid,
    )


def _i32(v):
    v = int(v) & 0xFFFFFFFF
    return v - (1 << 32) if v >= 1 << 31 else v


def _min_new_word(min_new, min_new_ids, stop_ids):
    """The step record's W_MIN_NEW word: `min_new` tokens still owed, during which the ids
    `min_new_ids` (SGLang's min_new_tokens penalizer set; each must be one of `stop_ids`) get -inf
    logits for the draw and both log-probabilities."""
    n = max(0, int(min_new))
    if n == 0:
        return 0
    if n > MIN_NEW_MAX:
        raise ValueError(f"min_new above {MIN_NEW_MAX}")
    slot = {int(t): j for j, t in enumerate(stop_ids)}
    if any(int(t) not in slot for t in min_new_ids):
        raise ValueError("min_new_ids must be among the stop ids")
    return _i32(n | sum(1 << (MIN_NEW_MASK_SHIFT + slot[t]) for t in {int(t) for t in min_new_ids}))


def _step_min_new(w, r):
    """A one-step record's min_new_tokens words (step_batch): r["min_new"] > 0 masks the ids
    r["min_new_ids"] (in the stop-id slots) for this step."""
    if not r.get("min_new", 0):
        return
    ids = [int(t) for t in r.get("min_new_ids") or ()]
    if len(ids) > MAX_STOP_IDS:
        raise ValueError(f"at most {MAX_STOP_IDS} min_new ids")
    w[W_NUM_STOP] = len(ids)
    for j, t in enumerate(ids):
        w[W_STOP_IDS + j] = t
    w[W_MIN_NEW] = _min_new_word(1, ids, ids)


def _samp_words(words, top_k, top_p, min_p, top_n, token_ids, front_cap):
    """The sampler's sampling block (all off but top_p = 1 asks for the plain path)."""
    w = [0] * words
    w[S_TOP_K] = int(top_k) if 0 < int(top_k) < VOCAB else 0
    w[S_TOP_P] = _f32_bits(top_p if 0.0 < top_p < 1.0 else 1.0)
    w[S_MIN_P] = _f32_bits(max(float(min_p), 0.0))
    w[S_TOP_N], w[S_NUM_TID], w[S_FRONT_CAP] = int(top_n), len(token_ids), int(front_cap)
    for q, t in enumerate(token_ids):
        w[S_TIDS + q] = int(t)
    return w


# Argument images of the bridge kernels (kernels/util/qwen3_5_35b_a3b_sgl_bridge_ctypes.cu):
# StepInArgs = record words, sampling block, input_ids, mamba map, index, req, save_row;
# StepOutArgs = 11 pointers, n, use_orig, status words.
_STEP_IN = "<32i40iQQ3i4x"
_STEP_OUT = "<11Q3i4x"


class SglDecodeEngine:
    """The 1-batch step graph on SGLang's tensors (see the module docstring)."""

    def __init__(
        self, model: SglModel, rank, world, dev, max_burst=4096, bs2=False, bs3=False, bs4=False
    ):
        if world != TP:
            raise ValueError(f"the SGLang-pool decode runs TP={TP}, got world size {world}")
        model.check()
        if sorted(model.layers) != list(range(N_LAYERS)):
            raise ValueError("the SGLang-pool decode needs all 40 decoder layers")
        self.model, self.rank, self.world, self.dev = model, rank, world, dev
        self.max_burst = int(max_burst)
        self.rt_stride = int(model.req_to_token.stride(0))
        bf, f32, i32 = torch.bfloat16, torch.float32, torch.int32

        # --- kernels ---
        self.embl = _lib("embed", "qwen3_5_35b_a3b_sgl_embed_ctypes")
        self.embl.Qwen35A3bSglEmbedLaunch.argtypes = [VP] * 6 + [CI, CI, VP]
        self.embl.Qwen35A3bSglEmbedLaunch.restype = CI
        self.embl.Qwen35A3bSglEmbedInboxBytes.restype = CLL
        self.fl = _lib("linear_attn", "qwen3_5_35b_a3b_sgl_linear_front_ctypes")
        self.fl.Qwen35A3bSglLinearFrontLaunch.argtypes = [VP] * 15 + [CI, VP]
        self.fl.Qwen35A3bSglLinearFrontLaunch.restype = CI
        rl = _lib("linear_attn", "qwen3_5_35b_a3b_sgl_linear_recurrent_ctypes")
        self._recurrent = bs1_launch(rl, "Qwen35A3bSglLinearRecurrentLaunch")
        self._recurrent.argtypes = [VP] * 7
        self._recurrent.restype = CI
        self.lol = _lib("linear_attn", "qwen3_5_35b_a3b_bf16_linear_o_proj_ctypes")
        self.lol.Qwen35A3bBf16LinearOProjLlLaunch.argtypes = [VP] * 7 + [
            CI,
            CI,
            VP,
            VP,
            CLL,
            CI,
            VP,
        ]
        self.lol.Qwen35A3bBf16LinearOProjLlLaunch.restype = CI
        self.lol.Qwen35A3bBf16OProjLlInboxBytes.restype = CLL
        self.ql = _lib("full_attn", "qwen3_5_35b_a3b_sgl_qkv_ctypes")
        self.ql.Qwen35A3bSglQkvLaunch.argtypes = [VP] * 9 + [CLL, CF, CI, VP]
        self.ql.Qwen35A3bSglQkvLaunch.restype = CI
        nrl = _lib("full_attn", "qwen3_5_35b_a3b_sgl_norm_rope_ctypes")
        self._norm_rope = bs1_launch(nrl, "Qwen35A3bSglNormRopeQkLaunch")
        self._norm_rope.argtypes = [VP] * 9 + [CLL, VP]
        self._norm_rope.restype = CI
        al = _lib(
            "full_attn", "qwen3_5_35b_a3b_sgl_attn_gather_ctypes", hopper=True, link_cuda=True
        )
        self._attn = bs1_launch(al, "Qwen35A3bSglAttnGatherLaunch")
        self._attn.argtypes = [VP] * 5 + [CLL] + [VP] * 6
        self._attn.restype = CI
        self.aol = _lib("full_attn", "qwen3_5_35b_a3b_bf16_attn_o_proj_ctypes")
        self.aol.Qwen35A3bBf16AttnOProjLlLaunch.argtypes = [VP] * 6 + [CI, CI, VP, VP, CLL, CI, VP]
        self.aol.Qwen35A3bBf16AttnOProjLlLaunch.restype = CI
        self.aol.Qwen35A3bBf16AttnOProjLlInboxBytes.restype = CLL
        self.sml = _lib("moe", "qwen3_5_35b_a3b_sgl_moe_ctypes")  # the MTP draft's router / L1
        self.sml.Qwen35A3bSglRouterGateLaunch.argtypes = [VP] * 6 + [CF, VP, CLL, CI, VP]
        self.sml.Qwen35A3bSglRouterGateLaunch.restype = CI
        self.sml.Qwen35A3bSglMoeL1Launch.argtypes = [VP] * 9 + [CI, CI, CI, VP]
        self.sml.Qwen35A3bSglMoeL1Launch.restype = CI
        self.tml = _lib("moe", "qwen3_5_35b_a3b_tc_moe_ctypes", hopper=True)  # the step's MoE
        self.tml.Qwen35A3bTcRouterLaunch.argtypes = [CI] + [VP] * 6 + [CF, VP, CLL, CI, VP]
        self.tml.Qwen35A3bTcMoeL1Launch.argtypes = [CI, CI] + [VP] * 6 + [CI, VP, CI, CI, VP]
        self.tml.Qwen35A3bTcMoeL2Launch.argtypes = [CI, CI] + [VP] * 7 + [CI, CI, VP, CI, VP]
        self.tml.Qwen35A3bTcMoeInboxBytes.argtypes = [CI, CI]
        self.tml.Qwen35A3bTcMoeInboxBytes.restype = CLL
        for f in (
            self.tml.Qwen35A3bTcRouterLaunch,
            self.tml.Qwen35A3bTcMoeL1Launch,
            self.tml.Qwen35A3bTcMoeL2Launch,
        ):
            f.restype = CI
        self.ml = _lib("moe", "qwen3_5_35b_a3b_bf16_moe_ctypes")  # the MTP draft layer's L2
        self.ml.Qwen35A3bBf16MoeL2LlLaunch.argtypes = [VP] * 7 + [CI, CI, VP, CI, VP]
        self.ml.Qwen35A3bBf16MoeL2LlLaunch.restype = CI
        self.ml.Qwen35A3bBf16MoeL2LlInboxBytes.restype = CLL
        self.hl = _lib("head", "qwen3_5_35b_a3b_bf16_lmhead_ctypes")
        self.hl.Qwen35A3bBf16FinalNormLaunch.argtypes = [VP] * 4 + [CF, CI, VP]
        self.hl.Qwen35A3bBf16FinalNormLaunch.restype = CI
        self.hl.Qwen35A3bBf16LmHeadGemvLaunch.argtypes = [VP] * 3 + [CI, VP]
        self.hl.Qwen35A3bBf16LmHeadGemvLaunch.restype = CI
        sl = _lib("head", "qwen3_5_35b_a3b_sgl_sampler_ctypes")
        self._sample = bs1_launch(sl, "Qwen35A3bSglSampleLaunch")
        self._sample.argtypes = [VP] * 4 + [CI] + [VP] * 4 + [CI] + [VP] * 4
        self._sample.restype = CI
        sl.Qwen35A3bSglSampleInboxBytes.restype = CLL
        for f in ("PartWords", "SampWords", "ExtWords", "ExtLogitsOffset", "OutExtWords"):
            getattr(sl, "Qwen35A3bSglSample" + f).restype = CI

        # --- the step record and its host side ---
        self.step = torch.zeros(STEP_WORDS, dtype=i32, device=dev)
        self.step_host = torch.zeros(STEP_WORDS, dtype=i32).pin_memory()
        self.x = torch.empty(HID, dtype=bf, device=dev)  # the replicated residual stream

        # --- per-layer scratch (activations only) ---
        self.scr = {}
        for L, ly in model.layers.items():
            s = {}
            if ly.linear:
                s["qkv_out"] = torch.empty(GDN_QKV_ROWS, dtype=bf, device=dev)
                s["z_out"] = torch.empty(GDN_Z_ROWS, dtype=bf, device=dev)
                s["beta"] = torch.empty(GDN_HEADS, dtype=f32, device=dev)
                s["g"] = torch.empty(GDN_HEADS, dtype=f32, device=dev)
                s["rec_out"] = torch.empty(GDN_HEADS, GDN_DIM, dtype=bf, device=dev)
            else:
                s["q_raw"] = torch.empty(LOCAL, dtype=bf, device=dev)
                s["gate"] = torch.empty(LOCAL, dtype=bf, device=dev)
                s["q_out"] = torch.empty(NHL, HEAD_DIM, dtype=bf, device=dev)
                s["ctx"] = torch.empty(NHL, HEAD_DIM, dtype=bf, device=dev)
                s["ws_m"] = torch.empty(ATTN_SPLITS * NHL, dtype=f32, device=dev)
                s["ws_l"] = torch.empty(ATTN_SPLITS * NHL, dtype=f32, device=dev)
                s["ws_acc"] = torch.empty(ATTN_SPLITS * NHL * HEAD_DIM, dtype=bf, device=dev)
                s["grid_ctr"] = torch.zeros(1, dtype=i32, device=dev)
            s["router"] = torch.empty(264, dtype=bf, device=dev)
            s["rms"] = torch.ones(1, dtype=f32, device=dev)
            s["xn"] = torch.empty(HID, dtype=bf, device=dev)
            s["h"] = torch.empty(9, 256, dtype=f32, device=dev)
            self.scr[L] = s
        self.cos_tab, self.sin_tab = rope_tables(dev)  # one table, shared by every attention layer
        self.status = torch.zeros(8, dtype=i32, device=dev)  # sticky reduce errors, by kind

        # --- cross-rank wires (symmetric memory) ---
        self.ll_gdn = LlInbox(self.lol.Qwen35A3bBf16OProjLlInboxBytes(), dev)
        self.ll_attn = LlInbox(self.aol.Qwen35A3bBf16AttnOProjLlInboxBytes(), dev)
        self.ll_moe = LlInbox(self.ml.Qwen35A3bBf16MoeL2LlInboxBytes(), dev)  # the MTP draft's
        self.ll_tmoe = LlInbox(self.tml.Qwen35A3bTcMoeInboxBytes(1, world), dev)
        self.ll_embed = LlInbox(self.embl.Qwen35A3bSglEmbedInboxBytes(), dev)
        self.ll_sample = LlInbox(sl.Qwen35A3bSglSampleInboxBytes(), dev)

        # --- head ---
        self.xn = torch.empty(HID, dtype=bf, device=dev)
        self.logits = torch.empty(HEAD_ROWS, dtype=f32, device=dev)
        self.inv_rms = torch.zeros(1, dtype=f32, device=dev)
        self.part = torch.zeros(sl.Qwen35A3bSglSamplePartWords(), dtype=f32, device=dev)
        self.arrive = torch.zeros(1, dtype=i32, device=dev)
        # The sampling block (host-written per burst), the extended sampler's scratch (its tail
        # holds the fallback copy of the logits shard) and its per-step outputs.
        self.samp = torch.zeros(sl.Qwen35A3bSglSampleSampWords(), dtype=i32, device=dev)
        self.samp_host = torch.zeros_like(self.samp, device="cpu").pin_memory()
        self.ext = torch.zeros(sl.Qwen35A3bSglSampleExtWords(), dtype=i32, device=dev)
        self.ext_logits = self.ext[sl.Qwen35A3bSglSampleExtLogitsOffset() :].view(f32)
        self.out_ext_words = sl.Qwen35A3bSglSampleOutExtWords()
        self.out_ext = torch.zeros(self.max_burst, self.out_ext_words, dtype=i32, device=dev)
        self._write_samp()
        self.out_token = torch.zeros(self.max_burst, dtype=i32, device=dev)
        self.out_logprob = torch.zeros(self.max_burst, dtype=f32, device=dev)
        # Routed experts of each step's input token, per layer, descending score (R3 capture):
        # row n = the burst's n-th step; filled by the MoE L1 kernels.
        self.routed = torch.zeros(self.max_burst, N_LAYERS, TOP_K, dtype=i32, device=dev)
        self.orig_logprobs = []  # the last burst's log softmax(logits)[token] (temperature 1)
        self.consumed = 0  # tokens the last burst wrote into the KV rows and the GDN state
        self.top_logprobs, self.token_ids_logprobs = [], []  # per token of the last burst
        self.host_drawn = 0  # 1: the last burst's last token was drawn on the host (host_draw)

        self.mirror = CtlMirror(self.step, dev, pdl=BS1_PDL)  # the last node of step_launches()
        self.gen = None  # the mirror generation of the last replay (set once the device is quiet)
        self.graph = None
        self.graph_fingerprint = None
        self._init_bridge()
        self.last_graph = None  # the graph of the last step_batch (see there)
        # bs2: also the bs=2 step graph (sgl_b2.py); step_batch sends a batch of two plain-sampling
        # requests there.
        self.b2 = None
        if bs2:
            from nexrt.models.qwen3_5_35b_a3b.sgl_b2 import SglB2Engine

            self.b2 = SglB2Engine(self, out_capacity=2 * self.max_burst)  # pair bursts
        # bs3: also the bs=3 step graph (sgl_b3.py); step_batch sends a batch of three plain-sampling
        # requests there.
        self.b3 = None
        if bs3:
            from nexrt.models.qwen3_5_35b_a3b.sgl_b3 import SglB3Engine

            self.b3 = SglB3Engine(self)
        # bs4: also the bs=4 step graph (sgl_b4.py); step_batch sends a batch of four plain-sampling
        # requests there.
        self.b4 = None
        if bs4:
            from nexrt.models.qwen3_5_35b_a3b.sgl_b4 import SglB4Engine

            self.b4 = SglB4Engine(self)
        torch.cuda.synchronize()
        dist.barrier()

    # ------------------------------------------------------------------ the step
    def step_launches(self):
        """Launch one decode step (eager, or under stream capture)."""
        m, st, x = self.model, self.status, self.x
        rt, rts = m.req_to_token, CLL(self.rt_stride)
        _check(
            self.embl.Qwen35A3bSglEmbedLaunch(
                _p(m.embed_shard),
                _p(self.step),
                _p(x),
                _p(self.ll_embed.peers),
                _p(self.ll_embed.ctr),
                _p(st[0:1]),
                self.rank,
                EMBED_ROWS,
                _sp(),
            ),
            "SGLang embed",
        )
        layers = sorted(m.layers)
        for i, L in enumerate(layers):
            ly, s = m.layers[L], self.scr[L]
            # The mixer's o_proj L2-warms the same layer's router rows under its peer wait.
            pf = (ly.router_w.data_ptr(), ly.router_w.numel() * 2)
            if ly.linear:
                _check(
                    self.fl.Qwen35A3bSglLinearFrontLaunch(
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
                        _p(self.step),
                        _p(s["qkv_out"]),
                        _p(s["z_out"]),
                        _p(s["beta"]),
                        _p(s["g"]),
                        _pdl(),
                        _sp(),
                    ),
                    "SGLang GDN front",
                )
                _check(
                    self._recurrent(
                        _p(s["qkv_out"]),
                        _p(s["beta"]),
                        _p(s["g"]),
                        _p(ly.temporal),
                        _p(self.step),
                        _p(s["rec_out"]),
                        _sp(),
                    ),
                    "SGLang GDN recurrent",
                )
                _check(
                    self.lol.Qwen35A3bBf16LinearOProjLlLaunch(
                        _p(s["rec_out"]),
                        _p(s["z_out"]),
                        _p(ly.gdn_norm),
                        _p(ly.gdn_o_w),
                        _p(self.ll_gdn.peers),
                        _p(st[1:2]),
                        _p(self.ll_gdn.ctr),
                        self.rank,
                        self.world,
                        _p(x),
                        _opt(pf[0]),
                        CLL(pf[1]),
                        _pdl(),
                        _sp(),
                    ),
                    "GDN o_proj",
                )
            else:
                _check(
                    self.ql.Qwen35A3bSglQkvLaunch(
                        _p(x),
                        _p(ly.input_norm),
                        _p(ly.qkv_proj),
                        _p(s["q_raw"]),
                        _p(s["gate"]),
                        _p(ly.k_buffer),
                        _p(ly.v_buffer),
                        _p(self.step),
                        _p(rt),
                        rts,
                        CF(EPS),
                        _pdl(),
                        _sp(),
                    ),
                    "SGLang QKV",
                )
                _check(
                    self._norm_rope(
                        _p(s["q_raw"]),
                        _p(ly.k_buffer),
                        _p(ly.q_norm),
                        _p(ly.k_norm),
                        _p(self.cos_tab),
                        _p(self.sin_tab),
                        _p(s["q_out"]),
                        _p(self.step),
                        _p(rt),
                        rts,
                        _sp(),
                    ),
                    "SGLang q/k norm-rope",
                )
                _check(
                    self._attn(
                        _p(s["q_out"]),
                        _p(ly.k_buffer),
                        _p(ly.v_buffer),
                        _p(self.step),
                        _p(rt),
                        rts,
                        _p(s["ws_m"]),
                        _p(s["ws_l"]),
                        _p(s["ws_acc"]),
                        _p(s["ctx"]),
                        _p(s["grid_ctr"]),
                        _sp(),
                    ),
                    "SGLang attention",
                )
                _check(
                    self.aol.Qwen35A3bBf16AttnOProjLlLaunch(
                        _p(s["ctx"]),
                        _p(s["gate"]),
                        _p(ly.attn_o_w),
                        _p(self.ll_attn.peers),
                        _p(st[2:3]),
                        _p(self.ll_attn.ctr),
                        self.rank,
                        self.world,
                        _p(x),
                        _opt(pf[0]),
                        CLL(pf[1]),
                        _pdl(),
                        _sp(),
                    ),
                    "attention o_proj",
                )
            sw = ly.shared_w13
            _check(
                self.tml.Qwen35A3bTcRouterLaunch(
                    1,
                    _p(x),
                    _p(ly.post_norm),
                    _p(ly.router_w),
                    _p(ly.shared_gate_w),
                    _p(s["router"]),
                    _p(s["xn"]),
                    CF(EPS),
                    _p(sw),
                    CLL(sw.numel() * 2),
                    _pdl(),
                    _sp(),
                ),
                "SGLang router gate",
            )
            _check(
                self.tml.Qwen35A3bTcMoeL1Launch(
                    1,
                    self.world,
                    _p(s["router"]),
                    _p(s["xn"]),
                    _p(ly.w13),
                    _p(sw),
                    _p(s["h"]),
                    _p(self.routed[0, L]),
                    CI(N_LAYERS * TOP_K),
                    _p(self.step),
                    CI(self.max_burst),
                    _pdl(),
                    _sp(),
                ),
                "SGLang MoE L1",
            )
            _check(
                self.tml.Qwen35A3bTcMoeL2Launch(
                    1,
                    self.world,
                    _p(s["router"]),
                    _p(s["h"]),
                    _p(ly.w2),
                    _p(ly.shared_w2),
                    _p(self.ll_tmoe.peers),
                    _p(st[3:4]),
                    _p(self.ll_tmoe.ctr),
                    self.rank,
                    self.world,
                    _p(x),
                    _pdl(),
                    _sp(),
                ),
                "MoE L2",
            )
        _check(
            self.hl.Qwen35A3bBf16FinalNormLaunch(
                _p(x), _p(m.final_norm), _p(self.xn), _p(self.inv_rms), CF(EPS), _pdl(), _sp()
            ),
            "final norm",
        )
        _check(
            self.hl.Qwen35A3bBf16LmHeadGemvLaunch(
                _p(self.xn), _p(m.lm_head_shard), _p(self.logits), _pdl(), _sp()
            ),
            "lm_head",
        )
        _check(
            self._sample(
                _p(self.logits),
                _p(self.step),
                _p(self.out_token),
                _p(self.out_logprob),
                self.max_burst,
                _p(self.part),
                _p(self.arrive),
                _p(self.ll_sample.peers),
                _p(self.ll_sample.ctr),
                self.rank,
                _p(self.samp),
                _p(self.ext),
                _p(self.out_ext),
                _sp(),
            ),
            "SGLang sampler",
        )
        self.mirror.launch()

    def _write_record(self, words):
        self.step_host.copy_(torch.tensor(words, dtype=torch.int32))
        self.step.copy_(self.step_host, non_blocking=True)

    def _write_samp(self, top_k=0, top_p=1.0, min_p=0.0, top_n=0, token_ids=(), front_cap=0):
        w = _samp_words(self.samp.numel(), top_k, top_p, min_p, top_n, token_ids, front_cap)
        self.samp_host.copy_(torch.tensor(w, dtype=torch.int32))
        self.samp.copy_(self.samp_host, non_blocking=True)

    def _idle_record(self):
        """A done record: a replay of it reads (request 0, slot 0, position 0) and writes nothing
        persistent -- the warm-up and capture state."""
        w = [0] * STEP_WORDS
        w[W_DONE] = 1
        return w

    def capture(self, warmup=2):
        """Warm up (eager, on a done record: nothing persistent is written) and capture the step
        graph. Returns the graph; burst() replays it."""
        self._write_record(self._idle_record())
        for _ in range(warmup):
            self.step_launches()
        torch.cuda.synchronize()
        dist.barrier()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self.step_launches()
        torch.cuda.synchronize()
        dist.barrier()
        self.graph, self.graph_fingerprint = g, self.model.fingerprint()
        self._track_layers()
        self.gen = self.mirror.last_gen()
        if self.b2 is not None:
            self.b2.capture()
        if self.b3 is not None:
            self.b3.capture()
        if self.b4 is not None:
            self.b4.capture()
        return g

    def status_max(self):
        """The largest sticky error flag across kernels and ranks (0 = every exchange completed)."""
        s = self.status.max().reshape(1).clone()
        dist.all_reduce(s, op=dist.ReduceOp.MAX)
        return int(s.item())

    # ------------------------------------------------------------------ a burst
    def burst(
        self,
        *,
        token,
        pos,
        req,
        mamba_slot,
        budget,
        temperature=0.0,
        seed=0,
        stop_ids=(),
        on_token=None,
        top_k=0,
        top_p=1.0,
        min_p=0.0,
        top_n=0,
        token_ids=(),
        front_cap=0,
        should_yield=None,
        min_new=0,
        min_new_ids=(),
    ):
        """Decode one request for up to `budget` tokens, in place in SGLang's pools.

        token: the request's last sampled token (not yet in the KV cache); pos: its position (the
        number of tokens already cached); req / mamba_slot: the request's req_pool_idx and mamba
        pool slot. SGLang must have allocated the KV rows req_to_token[req, pos .. pos + budget - 1]
        before the call. Stops after a token in stop_ids or after `budget` tokens; the state then
        covers every emitted token but the last (the decode convention). Returns (tokens,
        logprobs). Both ranks call it with the same arguments and return the same lists.

        on_token(token, logprob) sees each token as soon as the host mirror publishes it, while
        the device already runs the next step; a true return ends the burst at that token (a host
        stop, e.g. a stop string). The one replay already queued then consumes that token too: the
        state covers every returned token, one more than the decode convention (`consumed`).

        should_yield(n), asked after the n-th token when on_token did not end the burst, ends it
        early without a stop: a true return issues no further replay, the replay already queued
        delivers its token as a normal one (on_token sees it), and the burst ends there in the decode
        convention. Both ranks must return the same answer for the same n (the caller shares it).

        Afterwards `consumed` is the number of tokens the burst wrote into the KV rows
        req_to_token[req, pos ..] and the GDN state (len(tokens), or len(tokens) + 1 after a host
        stop), orig_logprobs holds the tokens' log softmax(logits) before the temperature, and
        routed[n] (int32 [40 layers, 8], descending score) the routed experts of the token step n
        consumed (position pos + n), for n < consumed.

        Sampling filters (SGLang's rule, see host_draw): top_k (<= 0: off), top_p (1: off), min_p
        (0: off); the returned log-probabilities stay those of softmax(logits / T) before the
        filters. top_n (<= 32) fills top_logprobs[i] = [(id, logprob, orig logprob)] per token and
        token_ids (<= 32 ids) fills token_ids_logprobs[i] = [(logprob, orig logprob)]. A step whose
        filtered draw the sampler declines (a front past its capacity; front_cap lowers it for
        tests) ends the burst; the host draws that token from the step's logits by the same rule.

        min_new / min_new_ids: SGLang's min_new_tokens. The first `min_new` tokens of the burst are
        drawn with the ids `min_new_ids` (a subset of stop_ids: the penalizer's eos / stop /
        additional-stop ids) at -inf, as are their log-probabilities' normalizations."""
        if self.graph is None:
            raise RuntimeError("capture() the step graph first")
        if not 1 <= budget <= self.max_burst:
            raise ValueError(f"budget {budget} outside [1, {self.max_burst}]")
        if pos + budget > self.rt_stride or pos + budget > CACHE_LEN:
            raise ValueError(f"positions up to {pos + budget} exceed the request's table")
        if len(stop_ids) > MAX_STOP_IDS:
            raise ValueError(f"at most {MAX_STOP_IDS} stop ids")
        if not 0 <= top_n <= TOP_MAX or len(token_ids) > TID_MAX:
            raise ValueError(f"at most {TOP_MAX} top log-probabilities and {TID_MAX} token ids")
        if any(not 0 <= int(t) < VOCAB for t in token_ids):
            raise ValueError("token ids outside the vocabulary")
        w = [0] * STEP_WORDS
        w[W_TOKEN], w[W_POS], w[W_REQ], w[W_MAMBA] = int(token), int(pos), int(req), int(mamba_slot)
        w[W_BUDGET] = int(budget)
        w[W_TEMPERATURE] = _f32_bits(temperature if temperature > 0 else 0.0)
        w[W_SEED_LO], w[W_SEED_HI] = _i32(seed), _i32(int(seed) >> 32)
        w[W_NUM_STOP] = len(stop_ids)
        for j, t in enumerate(stop_ids):
            w[W_STOP_IDS + j] = int(t)
        w[W_MIN_NEW] = _min_new_word(min_new, min_new_ids, stop_ids)
        self._write_record(w)
        self._write_samp(top_k, top_p, min_p, top_n, token_ids, front_cap)

        graph, mirror = self.graph, self.mirror
        toks, lps, olps = [], [], []
        host_stop = yielded = False
        graph.replay()
        issued = queued = 1
        while True:
            ahead = issued < budget and not yielded
            if ahead:
                graph.replay()  # the next step queued behind the one the host reads
                issued += 1
                queued += 1
            self.gen += 1
            words = mirror.wait(self.gen)
            queued -= 1
            if words[W_STATUS]:
                self._drain(queued)
                raise RuntimeError(f"decode step failed: status {words[W_STATUS]}")
            if words[W_EMITTED] > len(toks):
                toks.append(words[W_TOKEN])
                lps.append(struct.unpack("<f", struct.pack("<i", words[W_LAST_LOGPROB]))[0])
                olps.append(struct.unpack("<f", struct.pack("<i", words[W_LAST_ORIG_LOGPROB]))[0])
                if on_token is not None and on_token(toks[-1], lps[-1]):
                    host_stop = True
                    break  # host stop: the replay still queued (if any) consumes this token
                if should_yield is not None and not yielded and should_yield(len(toks)):
                    yielded = True  # no further replay; the queued one ends the burst
            if words[W_DONE]:
                break
            if not ahead and queued == 0:
                if yielded:
                    break
                raise RuntimeError("burst ended without a done record")
        last = self._drain(queued) or words
        declined = bool(last[W_NEED_HOST])  # that step consumed its token, emitted nothing
        self.consumed = last[W_EMITTED] + (1 if declined else 0)
        k = len(toks)
        if top_n or token_ids:
            e = self.out_ext[:k].cpu().numpy()
            nq = len(token_ids)
            ti = e[:, O_TOP_ID : O_TOP_ID + top_n].tolist()
            tl = e[:, O_TOP_LP : O_TOP_LP + top_n].view(np.float32).tolist()
            to = e[:, O_TOP_OLP : O_TOP_OLP + top_n].view(np.float32).tolist()
            ql = e[:, O_TID_LP : O_TID_LP + nq].view(np.float32).tolist()
            qo = e[:, O_TID_OLP : O_TID_OLP + nq].view(np.float32).tolist()
            self.top_logprobs = [list(zip(ti[i], tl[i], to[i])) for i in range(k)]
            self.token_ids_logprobs = [list(zip(ql[i], qo[i])) for i in range(k)]
        else:
            self.top_logprobs, self.token_ids_logprobs = [[] for _ in toks], [[] for _ in toks]
        self.host_drawn = 0
        if declined and not host_stop:
            # Draw the declined step's token here from the logits it left (both ranks gather the
            # same full vocabulary); like a device-drawn last token it is not consumed.
            full = [torch.empty_like(self.ext_logits) for _ in range(self.world)]
            dist.all_gather(full, self.ext_logits)
            d = host_draw(
                torch.cat(full),
                temperature=temperature,
                seed=seed,
                pos=pos + k,
                top_k=top_k,
                top_p=top_p,
                min_p=min_p,
                top_n=top_n,
                token_ids=token_ids,
            )
            toks.append(d["token"])
            lps.append(d["logprob"])
            olps.append(d["orig_logprob"])
            self.top_logprobs.append(d["top"])
            self.token_ids_logprobs.append(d["tid"])
            self.host_drawn = 1
            if on_token is not None:
                on_token(toks[-1], lps[-1])
        self.orig_logprobs = olps
        return toks, lps

    # ------------------------------------------------------------------ one step per SGLang iteration
    def _init_bridge(self):
        """The border kernels of step_batch (kernels/util/qwen3_5_35b_a3b_sgl_bridge_ctypes.cu)."""
        bl = _lib("util", "qwen3_5_35b_a3b_sgl_bridge_ctypes")
        for f in ("SampWords", "ResWords", "StepInArgsBytes", "StepOutArgsBytes"):
            getattr(bl, "Qwen35A3bSglBridge" + f).restype = CI
        bl.Qwen35A3bSglStepInLaunch.argtypes = [VP] * 5
        bl.Qwen35A3bSglStepInLaunch.restype = CI
        bl.Qwen35A3bSglStepOutLaunch.argtypes = [VP] * 2
        bl.Qwen35A3bSglStepOutLaunch.restype = CI
        bl.Qwen35A3bSglTrackCopyLaunch.argtypes = [VP, CLL, VP, CLL, CI, VP, CI, VP, CI, VP]
        bl.Qwen35A3bSglTrackCopyLaunch.restype = CI
        if (
            bl.Qwen35A3bSglBridgeSampWords() != self.samp.numel()
            or bl.Qwen35A3bSglBridgeStepInArgsBytes() != struct.calcsize(_STEP_IN)
            or bl.Qwen35A3bSglBridgeStepOutArgsBytes() != struct.calcsize(_STEP_OUT)
        ):
            raise RuntimeError("the bridge kernels' argument layout does not match sgl_engine.py")
        self.bl = bl
        self.res = torch.zeros(
            self.max_burst, bl.Qwen35A3bSglBridgeResWords(), dtype=torch.int32, device=self.dev
        )
        # Pinned (UVA: device-writable) error word of step_batch; read by the host, never waited on.
        self.err_host = torch.zeros(1, dtype=torch.int32).pin_memory()
        self._track_layers()

    def _track_layers(self):
        gdn = [ly for _, ly in sorted(self.model.layers.items()) if ly.linear]
        self.conv_layers = torch.tensor(
            [ly.conv_state.data_ptr() for ly in gdn], dtype=torch.int64, device=self.dev
        )
        self.temporal_layers = torch.tensor(
            [ly.temporal.data_ptr() for ly in gdn], dtype=torch.int64, device=self.dev
        )
        cs, tp = gdn[0].conv_state, gdn[0].temporal
        self.conv_slot_bytes = cs.stride(0) * cs.element_size()
        self.temporal_slot_bytes = tp.stride(0) * tp.element_size()
        self.gdn_layers = len(gdn)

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
        """One decode step of each request of an SGLang decode batch, in batch order, on the current
        stream, without waiting for the device (SGLang's overlap scheduler).

        reqs[i]: dict(pos (tokens already cached = the input token's position), req (req_pool_idx),
        temperature, seed, top_k, top_p, min_p, top_n, token_ids, track (bool), and optionally
        min_new (> 0: this step draws with min_new_ids at -inf, SGLang's min_new_tokens) and
        min_new_ids). input_ids: SGLang's
        int64 [bs] input tokens (resolved on the device); mamba_map: SGLang's int32
        req_index_to_mamba_index_mapping; the KV row of request i's position is req_to_token[req,
        pos] (written by SGLang's allocation). Outputs: next_ids int64 [bs] (the sampled tokens),
        logprobs float [bs] (optional; the original variant with use_orig), out_ext rows i (top /
        token-id log-probabilities), R3 rows into r3_host [slots, 40, 8] at out_cache_loc[i], and for
        reqs[i]["track"] the states of every GDN layer copied to the track slot track_idx[i].

        With bs2, a batch of two plain-sampling requests runs the bs=2 step graph instead
        (sgl_b2.SglB2Engine.step_batch, the same arguments); with bs3, a batch of three runs the bs=3
        step graph (sgl_b3.SglB3Engine.step_batch), with bs4 a batch of four the bs=4 step graph
        (sgl_b4.SglB4Engine.step_batch).

        last_graph names the graph the call used ("bs1": the 1-row graph per request, "bs2", "bs3",
        "bs4").

        A failure of an earlier step_batch (a sampler / reduce error, or a filtered draw the sampler
        declined -- no host fallback here) raises here: the device reports it through a pinned word
        the host reads without waiting, so it surfaces one or two steps late."""
        if self.graph is None:
            raise RuntimeError("capture() the step graph first")
        n = len(reqs)
        if not 1 <= n <= self.max_burst:
            raise ValueError(f"{n} requests outside [1, {self.max_burst}]")
        err = int(self.err_host[0])
        if err:
            raise RuntimeError(f"NexRT decode step failed (error bits {err:#x})")
        wide = {2: self.b2, 3: self.b3, 4: self.b4}.get(n)
        if wide is not None:
            from nexrt.models.qwen3_5_35b_a3b.sgl_b2 import plain_sampling

            if all(plain_sampling(r) for r in reqs):
                self.last_graph = f"bs{n}"
                wide.step_batch(
                    reqs,
                    input_ids=input_ids,
                    mamba_map=mamba_map,
                    next_ids=next_ids,
                    logprobs=logprobs,
                    use_orig=use_orig,
                    out_cache_loc=out_cache_loc,
                    r3_host=r3_host,
                    track_idx=track_idx,
                )
                return
        self.last_graph = "bs1"  # the 1-row graph, once per request
        stream = _sp()
        res = _p(self.res)
        for i, r in enumerate(reqs):
            pos, top_n, tids = int(r["pos"]), int(r.get("top_n", 0)), r.get("token_ids") or ()
            if pos + 1 > self.rt_stride or pos + 1 > CACHE_LEN:
                raise ValueError(f"position {pos} exceeds the request's table")
            if not 0 <= top_n <= TOP_MAX or len(tids) > TID_MAX:
                raise ValueError(f"at most {TOP_MAX} top log-probabilities and {TID_MAX} token ids")
            temperature = float(r.get("temperature", 0.0))
            seed = int(r.get("seed", 0))
            w = [0] * STEP_WORDS
            w[W_POS], w[W_REQ], w[W_BUDGET], w[W_EMITTED] = pos, int(r["req"]), 1, i
            w[W_TEMPERATURE] = _f32_bits(temperature if temperature > 0 else 0.0)
            w[W_SEED_LO], w[W_SEED_HI] = _i32(seed), _i32(seed >> 32)
            _step_min_new(w, r)
            sw = _samp_words(
                self.samp.numel(),
                r.get("top_k", 0),
                r.get("top_p", 1.0),
                r.get("min_p", 0.0),
                top_n,
                tids,
                r.get("front_cap", 0),
            )
            args = struct.pack(
                _STEP_IN,
                *w,
                *sw,
                input_ids.data_ptr(),
                mamba_map.data_ptr(),
                i,
                int(r["req"]),
                i - 1,
            )
            _check(
                self.bl.Qwen35A3bSglStepInLaunch(_p(self.step), _p(self.samp), res, args, stream),
                "step-in",
            )
            self.graph.replay()
            self.gen += 1  # the host mirror's generation advances once per replay
        st = self.status
        args = struct.pack(
            _STEP_OUT,
            self.step.data_ptr(),
            self.res.data_ptr(),
            self.out_token.data_ptr(),
            self.out_logprob.data_ptr(),
            self.routed.data_ptr() if r3_host is not None else 0,
            st.data_ptr(),
            next_ids.data_ptr(),
            logprobs.data_ptr() if logprobs is not None else 0,
            out_cache_loc.data_ptr() if r3_host is not None else 0,
            r3_host.data_ptr() if r3_host is not None else 0,
            self.err_host.data_ptr(),
            n,
            1 if use_orig else 0,
            st.numel(),
        )
        _check(self.bl.Qwen35A3bSglStepOutLaunch(args, stream), "step-out")
        for i, r in enumerate(reqs):
            if r.get("track"):
                _check(
                    self.bl.Qwen35A3bSglTrackCopyLaunch(
                        _p(self.conv_layers),
                        CLL(self.conv_slot_bytes),
                        _p(self.temporal_layers),
                        CLL(self.temporal_slot_bytes),
                        self.gdn_layers,
                        _p(mamba_map),
                        int(r["req"]),
                        _p(track_idx),
                        i,
                        stream,
                    ),
                    "track copy",
                )

    def _drain(self, queued):
        """Wait for the replays still queued (no-ops on a done record), keeping the mirror
        generation count exact. Returns the record words after the last one (None if none)."""
        words = None
        for _ in range(queued):
            self.gen += 1
            words = self.mirror.wait(self.gen)
        if words is not None and words[W_STATUS]:
            raise RuntimeError(f"decode step failed: status {words[W_STATUS]}")
        return words
