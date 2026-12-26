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

"""1-batch decode blocks for the BF16 checkpoint (Qwen3.5-35B-A3B) at TP=2.

Weights are this rank's checkpoint slices as stored (weights.load_*_bf16); the RMS norms are
applied to the activations inside the kernels (xn = bf16(x * rms * (1 + w)) before every
projection), so a weight update is a copy into the same tensors. Every block takes the raw
residual stream x and adds its reduced output to it in place (the residual add is fused into the
cross-rank reduce). Kernels: kernels/*/qwen3_5_35b_a3b_*_ctypes.cu.
"""

import ctypes
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

from nexrt.models.qwen3_5_35b_a3b import config as nexrt_config
from nexrt.models.qwen3_5_35b_a3b.config import EPS, HEAD_DIM, HID, VOCAB, bs1_launch
from nexrt.models.qwen3_5_35b_a3b.kernel_build import build_kernel
from nexrt.models.qwen3_5_35b_a3b.sampling import resolve_sampling_config, sampling_defaults, sampling_words
from nexrt.models.qwen3_5_35b_a3b.weights import (
    TP,
    load_attention_bf16,
    load_final_norm,
    load_layer_norms,
    load_linear_attention_bf16,
    load_lm_head,
    load_moe_bf16,
)

KERNELS = Path(__file__).resolve().parent / "kernels"
VP, CI, CF, CLL, CU = (
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_float,
    ctypes.c_longlong,
    ctypes.c_ulonglong,
)

# GDN mixer, one TP=2 rank: 8 q/k heads and 16 value heads of 128.
GDN_QKV_ROWS, GDN_Z_ROWS, GDN_HEADS, GDN_DIM = 4096, 2048, 16, 128
# Full attention, one TP=2 rank: 8 query heads over its own KV head.
NHL = 8
LOCAL = NHL * HEAD_DIM  # 2048: attention output width, o_proj input
# Pre-allocated KV positions per full-attention layer: 256K context + 1K decode headroom (must match
# KV_CAPACITY in kernels/full_attn/qwen3_5_35b_a3b_attn_fd2_wgmma_ctypes.cu).
CACHE_LEN = 256 * 1024 + 1024
ATTN_SPLITS = 132  # one attention split CTA per SM (the kernel owns whole 64-key tiles)
ROPE_THETA, ROTARY_DIM = 10000000.0, 64
# lm_head: vocabulary-parallel, ROWS rows per rank.
HEAD_ROWS = VOCAB // TP


def _lib(component, name, **kw):
    return ctypes.CDLL(str(build_kernel(KERNELS / component, name, **kw)))


def _p(t):
    return ctypes.c_void_p(t.data_ptr())


def _sp():
    return ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)


def _pdl():
    return CI(1 if nexrt_config.BS1_PDL else 0)


def _opt(ptr):
    return ctypes.c_void_p(ptr) if ptr else None


def _check(rc, what):
    if rc != 0:
        raise RuntimeError(f"{what} launch failed: rc={rc}")


def rope_tables(dev):
    """cos/sin tables [CACHE_LEN, 32] fp32 for partial RoPE (neox), indexed by position."""
    inv = 1.0 / (ROPE_THETA ** (torch.arange(0, ROTARY_DIM, 2, device=dev).float() / ROTARY_DIM))
    ang = torch.arange(CACHE_LEN, device=dev).float()[:, None] * inv[None, :]
    return torch.cos(ang).contiguous(), torch.sin(ang).contiguous()


def _symm(numel, dtype, dev):
    """A symmetric-memory buffer, its peers' pointers and its multicast address (0 if none)."""
    buf = symm_mem.empty(numel, dtype=dtype, device=dev)
    handle = symm_mem.rendezvous(buf, dist.group.WORLD.group_name)
    peers = torch.tensor(list(handle.buffer_ptrs), dtype=torch.int64, device=dev)
    return buf, peers, int(getattr(handle, "multicast_ptr", 0) or 0)


class LlInbox:
    """LL peer inboxes (unicast symmetric memory) and their per-CTA epochs. Blocks of one kind run
    one after another, so they share one set; the epochs advance per launch (no host resets)."""

    def __init__(self, nbytes, dev):
        self.box, self.peers, _ = _symm(nbytes // 4, torch.int32, dev)
        self.box.zero_()
        self.ctr = torch.zeros(128, dtype=torch.int32, device=dev)


class GdnBf16:
    """GDN mixer: front (in_proj qkvz/b/a + conv + gates) -> recurrence -> gated-norm out_proj with
    the LL reduce and the residual add."""

    def __init__(self, layer, rank, world, dev, share_from=None):
        self.rank, self.world, self.dev = rank, world, dev
        self.fl = _lib("linear_attn", "qwen3_5_35b_a3b_bf16_linear_front_ctypes")
        self.fl.Qwen35A3bBf16LinearFrontLaunch.argtypes = [VP] * 12 + [CI, VP]
        self.fl.Qwen35A3bBf16LinearFrontLaunch.restype = CI
        self.rl = _lib("linear_attn", "qwen3_5_35b_a3b_linear_recurrent_core_ctypes")
        self._recurrent = bs1_launch(self.rl, "Qwen35A3bLinearRecurrentLaunch")
        self._recurrent.argtypes = [VP] * 6
        self.ol = _lib("linear_attn", "qwen3_5_35b_a3b_bf16_linear_o_proj_ctypes")
        self.ol.Qwen35A3bBf16LinearOProjLlLaunch.argtypes = [VP] * 7 + [CI, CI, VP, VP, CLL, CI, VP]
        self.ol.Qwen35A3bBf16LinearOProjLlLaunch.restype = CI
        self.ol.Qwen35A3bBf16OProjLlInboxBytes.restype = CLL
        self.wait_pf = (0, 0)  # (ptr, bytes) the o_proj L2-warms under its peer wait (engine-wired)

        iln, _ = load_layer_norms(layer, dev)
        self.gamma = (1.0 + iln.float()).contiguous()
        self.w = load_linear_attention_bf16(layer, rank, dev)

        bf, f32 = torch.bfloat16, torch.float32
        self.qkv_out = torch.empty(GDN_QKV_ROWS, dtype=bf, device=dev)
        self.z_out = torch.empty(GDN_Z_ROWS, dtype=bf, device=dev)
        self.beta_out = torch.empty(GDN_HEADS, dtype=f32, device=dev)
        self.g_out = torch.empty(GDN_HEADS, dtype=f32, device=dev)
        self.recurrent_out = torch.empty(GDN_HEADS, GDN_DIM, dtype=bf, device=dev)
        # Decode state: the last three conv inputs (column 3 is scratch) and the recurrent state,
        # stored [heads, V, K] (the transpose of the Hugging Face [heads, K, V] layout).
        self.conv_state4 = torch.zeros(GDN_QKV_ROWS, 4, dtype=bf, device=dev)
        self.state_t = torch.zeros(GDN_HEADS, GDN_DIM, GDN_DIM, dtype=f32, device=dev)
        self.status = torch.zeros(1, dtype=torch.int32, device=dev)
        self.ll = (
            share_from.ll if share_from else LlInbox(self.ol.Qwen35A3bBf16OProjLlInboxBytes(), dev)
        )

    def forward(self, x, resid):
        w = self.w
        _check(
            self.fl.Qwen35A3bBf16LinearFrontLaunch(
                _p(x),
                _p(self.gamma),
                _p(w["qkvz_w"]),
                _p(w["b_w"]),
                _p(w["a_w"]),
                _p(w["a_log_dt"]),
                _p(w["conv_w"]),
                _p(self.conv_state4),
                _p(self.qkv_out),
                _p(self.z_out),
                _p(self.beta_out),
                _p(self.g_out),
                _pdl(),
                _sp(),
            ),
            "BF16 GDN front",
        )
        self._recurrent(
            _p(self.qkv_out),
            _p(self.beta_out),
            _p(self.g_out),
            _p(self.state_t),
            _p(self.recurrent_out),
            _sp(),
        )
        pf_ptr, pf_bytes = self.wait_pf
        _check(
            self.ol.Qwen35A3bBf16LinearOProjLlLaunch(
                _p(self.recurrent_out),
                _p(self.z_out),
                _p(w["norm_w"]),
                _p(w["o_w"]),
                _p(self.ll.peers),
                _p(self.status),
                _p(self.ll.ctr),
                self.rank,
                self.world,
                _p(resid),
                _opt(pf_ptr),
                CLL(pf_bytes),
                _pdl(),
                _sp(),
            ),
            "BF16 GDN o_proj",
        )
        return resid


class FullAttnBf16:
    """Full-attention mixer: QKV (+ input norm) -> q/k norm + RoPE -> split attention core ->
    gated o_proj with the LL reduce and the residual add."""

    def __init__(self, layer, rank, world, dev, share_from=None):
        self.rank, self.world, self.dev = rank, world, dev
        self.ql = _lib("full_attn", "qwen3_5_35b_a3b_bf16_qkv_ctypes")
        self.ql.Qwen35A3bBf16QkvLaunch.argtypes = [VP] * 8 + [CF, CI, VP]
        self.ql.Qwen35A3bBf16QkvLaunch.restype = CI
        self.nrl = _lib("full_attn", "qwen3_5_35b_a3b_norm_rope_ctypes")
        self._norm_rope = bs1_launch(self.nrl, "Qwen35A3bNormRopeQkDynLaunch")
        self._norm_rope.argtypes = [VP] * 9
        self._norm_rope.restype = CI
        # The attention core uses Hopper wgmma and TMA descriptors: explicit sm_90a gencode, -lcuda.
        self.wgml = _lib(
            "full_attn", "qwen3_5_35b_a3b_attn_fd2_wgmma_ctypes", hopper=True, link_cuda=True
        )
        self._attn = bs1_launch(self.wgml, "Qwen35A3bAttnWgmmaDynLaunch")
        self._attn.argtypes = [VP] * 10
        self._attn.restype = CI
        self.ol = _lib("full_attn", "qwen3_5_35b_a3b_bf16_attn_o_proj_ctypes")
        self.ol.Qwen35A3bBf16AttnOProjLlLaunch.argtypes = [VP] * 6 + [CI, CI, VP, VP, CLL, CI, VP]
        self.ol.Qwen35A3bBf16AttnOProjLlLaunch.restype = CI
        self.ol.Qwen35A3bBf16AttnOProjLlInboxBytes.restype = CLL
        self.wait_pf = (0, 0)

        iln, _ = load_layer_norms(layer, dev)
        self.gamma = (1.0 + iln.float()).contiguous()
        self.w = load_attention_bf16(layer, rank, dev)

        bf, f32 = torch.bfloat16, torch.float32
        self.q_raw = torch.empty(LOCAL, dtype=bf, device=dev)
        self.gate = torch.empty(LOCAL, dtype=bf, device=dev)
        self.k_cache = torch.zeros(CACHE_LEN, HEAD_DIM, dtype=bf, device=dev)
        self.v_cache = torch.zeros(CACHE_LEN, HEAD_DIM, dtype=bf, device=dev)
        self.q_out = torch.empty(NHL, HEAD_DIM, dtype=bf, device=dev)
        self.ctx = torch.empty(NHL, HEAD_DIM, dtype=bf, device=dev)
        self.ws_m = torch.empty(ATTN_SPLITS * NHL, dtype=f32, device=dev)
        self.ws_l = torch.empty(ATTN_SPLITS * NHL, dtype=f32, device=dev)
        self.ws_acc = torch.empty(ATTN_SPLITS * NHL * HEAD_DIM, dtype=bf, device=dev)
        self.wgmma_grid_counter = torch.zeros(1, dtype=torch.int32, device=dev)
        self.cos_tab, self.sin_tab = rope_tables(dev)
        self.slot = torch.zeros(2, dtype=torch.int32, device=dev)  # the engine shares its slot
        self.status = torch.zeros(1, dtype=torch.int32, device=dev)
        self.ll = (
            share_from.ll
            if share_from
            else LlInbox(self.ol.Qwen35A3bBf16AttnOProjLlInboxBytes(), dev)
        )

    def forward_dyn(self, x, resid):
        w = self.w
        _check(
            self.ql.Qwen35A3bBf16QkvLaunch(
                _p(x),
                _p(self.gamma),
                _p(w["qkv_w"]),
                _p(self.q_raw),
                _p(self.gate),
                _p(self.k_cache),
                _p(self.v_cache),
                _p(self.slot),
                CF(EPS),
                _pdl(),
                _sp(),
            ),
            "BF16 QKV",
        )
        _check(
            self._norm_rope(
                _p(self.q_raw),
                _p(self.k_cache),
                _p(w["qn"]),
                _p(w["kn"]),
                _p(self.cos_tab),
                _p(self.sin_tab),
                _p(self.q_out),
                _p(self.slot),
                _sp(),
            ),
            "q/k norm-rope",
        )
        _check(
            self._attn(
                _p(self.q_out),
                _p(self.k_cache),
                _p(self.v_cache),
                _p(self.slot),
                _p(self.ws_m),
                _p(self.ws_l),
                _p(self.ws_acc),
                _p(self.ctx),
                _p(self.wgmma_grid_counter),
                _sp(),
            ),
            "attention core",
        )
        pf_ptr, pf_bytes = self.wait_pf
        _check(
            self.ol.Qwen35A3bBf16AttnOProjLlLaunch(
                _p(self.ctx),
                _p(self.gate),
                _p(w["o_w"]),
                _p(self.ll.peers),
                _p(self.status),
                _p(self.ll.ctr),
                self.rank,
                self.world,
                _p(resid),
                _opt(pf_ptr),
                CLL(pf_bytes),
                _pdl(),
                _sp(),
            ),
            "BF16 attention o_proj",
        )
        return resid


class MoeBf16:
    """MoE: router gate (+ post-attention norm) -> L1 gate|up SwiGLU -> L2 down with the LL reduce
    and the residual add; the router top-8 runs inside the L1 and L2."""

    def __init__(self, layer, rank, world, dev, share_from=None):
        self.rank, self.world, self.dev = rank, world, dev
        self.lib = _lib("moe", "qwen3_5_35b_a3b_bf16_moe_ctypes")
        self.lib.Qwen35A3bBf16RouterGateLaunch.argtypes = [VP] * 5 + [CF, VP, CLL, CI, VP]
        self.lib.Qwen35A3bBf16MoeL1Launch.argtypes = [VP] * 7 + [CI, VP]
        self.lib.Qwen35A3bBf16MoeL2LlLaunch.argtypes = [VP] * 7 + [CI, CI, VP, CI, VP]
        for name in ("RouterGate", "MoeL1", "MoeL2Ll"):
            getattr(self.lib, f"Qwen35A3bBf16{name}Launch").restype = CI
        self.lib.Qwen35A3bBf16MoeL2LlInboxBytes.restype = CLL

        _, pln = load_layer_norms(layer, dev)
        self.gamma = (1.0 + pln.float()).contiguous()
        self.k = load_moe_bf16(layer, rank, dev)

        self.logits = torch.empty(264, dtype=torch.bfloat16, device=dev)  # 256 routed + shared
        self.rms = torch.ones(1, dtype=torch.float32, device=dev)
        self.h = torch.empty(9, 256, dtype=torch.float32, device=dev)
        self.status = torch.zeros(1, dtype=torch.int32, device=dev)
        self.ll = (
            share_from.ll if share_from else LlInbox(self.lib.Qwen35A3bBf16MoeL2LlInboxBytes(), dev)
        )

    def forward(self, x, resid):
        k = self.k
        sw = k["shared_w13"]
        _check(
            self.lib.Qwen35A3bBf16RouterGateLaunch(
                _p(x),
                _p(self.gamma),
                _p(k["gate_w"]),
                _p(self.logits),
                _p(self.rms),
                CF(EPS),
                _p(sw),
                CLL(sw.numel() * sw.element_size()),
                _pdl(),
                _sp(),
            ),
            "BF16 router gate",
        )
        _check(
            self.lib.Qwen35A3bBf16MoeL1Launch(
                _p(self.logits),
                _p(self.rms),
                _p(x),
                _p(self.gamma),
                _p(k["w13"]),
                _p(sw),
                _p(self.h),
                _pdl(),
                _sp(),
            ),
            "BF16 MoE L1",
        )
        _check(
            self.lib.Qwen35A3bBf16MoeL2LlLaunch(
                _p(self.logits),
                _p(self.h),
                _p(k["w2"]),
                _p(k["shared_w2"]),
                _p(self.ll.peers),
                _p(self.status),
                _p(self.ll.ctr),
                self.rank,
                self.world,
                _p(resid),
                _pdl(),
                _sp(),
            ),
            "BF16 MoE L2",
        )
        return resid


class HeadBf16:
    """The 1-batch head on the raw BF16 lm_head shard [124160, 2048]: final norm -> every logit of
    the shard (bf16-rounded, fp32 storage) -> per-rank top-k candidates -> the cross-rank candidate
    reduce (a symmetric-memory multicast barrier) -> the sampler, which writes the next token into
    slot[0] and advances slot[1]."""

    def __init__(self, rank, dev):
        self.rank, self.dev = rank, dev
        self.bl = _lib("head", "qwen3_5_35b_a3b_bf16_lmhead_ctypes")
        self.bl.Qwen35A3bBf16FinalNormLaunch.argtypes = [VP] * 4 + [CF, CI, VP]
        self.bl.Qwen35A3bBf16LmHeadGemvLaunch.argtypes = [VP] * 3 + [CI, VP]
        self.bl.Qwen35A3bBf16FinalNormLaunch.restype = CI
        self.bl.Qwen35A3bBf16LmHeadGemvLaunch.restype = CI
        t = _lib("head", "qwen3_5_35b_a3b_lmhead_topk_ctypes")
        self._producer = bs1_launch(t, "Qwen35A3bLmHeadTopkProducerLaunch")
        self._producer.argtypes = [VP] * 5 + [CU, VP, CI, VP, VP]
        self._reducer = bs1_launch(t, "Qwen35A3bLmHeadTopkReducerLaunch")
        self._reducer.argtypes = [VP] * 10
        for n in ("Qwen35A3bLmHeadTopkNC", "Qwen35A3bLmHeadTopkM", "Qwen35A3bLmHeadTopkK"):
            getattr(t, n).restype = CI
        s = _lib("head", "qwen3_5_35b_a3b_lmhead_sampler_ctypes")
        self._sampler_slot = bs1_launch(s, "Qwen35A3bLmHeadSamplerSlotLaunch")
        self._sampler_slot.argtypes = [VP] * 6
        self.NC, self.M, self.KK = (
            t.Qwen35A3bLmHeadTopkNC(),
            t.Qwen35A3bLmHeadTopkM(),
            t.Qwen35A3bLmHeadTopkK(),
        )
        self.n_cand = self.NC * self.KK  # candidates per rank
        self.out_n = TP * self.M * self.KK  # reducer output (contains the global top-k)

        self.W_raw = load_lm_head(
            dev, rows=slice(rank * HEAD_ROWS, (rank + 1) * HEAD_ROWS)
        ).contiguous()
        self.norm_w = load_final_norm(dev)

        # fixed buffers (allocated once; stable addresses for graph capture)
        self.xn = torch.empty(HID, dtype=torch.bfloat16, device=dev)
        self.logits = torch.empty(HEAD_ROWS, dtype=torch.float32, device=dev)
        self.inv_rms = torch.zeros(1, dtype=torch.float32, device=dev)
        self.sampling_defaults = sampling_defaults()
        self.sampling_buffer = torch.tensor(
            sampling_words(42, *self.sampling_defaults), dtype=torch.int64, device=dev
        )
        self.cand_val, self.peer_val, _ = _symm(2 * self.n_cand, torch.float32, dev)
        self.cand_id, self.peer_id, _ = _symm(2 * self.n_cand, torch.int32, dev)
        self.bar, _, self.bar_mc = _symm(1, torch.int32, dev)
        self.bar.zero_()
        if self.bar_mc == 0:
            raise RuntimeError("multicast barrier unavailable (NVLS required)")
        self.cur_gen = torch.zeros(1, dtype=torch.int32, device=dev)
        self.done_ctr = torch.zeros(1, dtype=torch.int32, device=dev)
        self.status = torch.zeros(1, dtype=torch.int32, device=dev)
        self.out_val = torch.zeros(self.out_n, dtype=torch.float32, device=dev)
        self.out_id = torch.zeros(self.out_n, dtype=torch.int32, device=dev)
        torch.cuda.synchronize()
        dist.barrier()  # all ranks' symmetric counters zeroed before any multicast arrival

    def set_sampling_config(self, temperature=None, top_p=None, top_k=None, seed=None):
        """Update the next request's parameters without changing graph addresses
        (temperature=0 selects greedy argmax)."""
        values = resolve_sampling_config(self.sampling_defaults, temperature, top_p, top_k)
        words = sampling_words(0 if seed is None else seed, *values)
        start = 1 if seed is None else 0
        self.sampling_buffer[start:3].copy_(torch.tensor(words[start:3], dtype=torch.int64))

    def argmax_token(self):
        """The greedy token of the last step (host read; the reducer output is unsorted)."""
        return int(self.out_id[int(self.out_val.argmax().item())].item())

    def forward_slot(self, h_raw, slot):
        """Select one token and advance slot = [token, S] exactly once (graph-capturable)."""
        _check(
            self.bl.Qwen35A3bBf16FinalNormLaunch(
                _p(h_raw), _p(self.norm_w), _p(self.xn), _p(self.inv_rms), CF(EPS), _pdl(), _sp()
            ),
            "BF16 final norm",
        )
        _check(
            self.bl.Qwen35A3bBf16LmHeadGemvLaunch(
                _p(self.xn), _p(self.W_raw), _p(self.logits), _pdl(), _sp()
            ),
            "BF16 lm_head",
        )
        self._producer(
            _p(self.logits),
            _p(self.cand_val),
            _p(self.cand_id),
            _p(self.bar),
            _p(self.cur_gen),
            CU(self.bar_mc),
            _p(self.done_ctr),
            self.rank,
            _p(self.sampling_buffer),
            _sp(),
        )
        self._reducer(
            _p(self.peer_val),
            _p(self.peer_id),
            _p(self.bar),
            _p(self.out_val),
            _p(self.out_id),
            _p(self.status),
            _p(self.cur_gen),
            _p(self.inv_rms),
            _p(self.sampling_buffer),
            _sp(),
        )
        self._sampler_slot(
            _p(self.out_val),
            _p(self.out_id),
            _p(self.sampling_buffer),
            _p(slot),
            _p(self.status),
            _sp(),
        )
